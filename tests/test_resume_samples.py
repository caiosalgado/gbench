# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""--resume-samples: the reply journal, who may claim it, and what a resumed run replays.

Every model reply of the stub endpoint carries a nonce, since the attempts of one sample are the
same request on the wire: the nonce shows which sample and attempt a reply came back to.
"""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

from gbench import cli, pool
from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig, ModelFormat, ModelRegistry
from gbench.runners import evals as E
from gbench.runners.eval_suites import SUITES, base
from gbench.utils import sample_journal as J
from gbench.utils.log_manager import LogManager, lock_run_dir

REPO = Path(__file__).resolve().parent.parent
SAMPLES = 12


# --------------------------------------------------------------------------- #
# The stub endpoint and the suites
# --------------------------------------------------------------------------- #
class Stub:
    """An OpenAI-compatible endpoint. `reply(request, n)` returns the message content (or a whole
    choice) of the n-th generation, None for an HTTP 500; `hold` blocks generations past it."""

    def __init__(self, reply=None, fingerprint=None, refuse=(), hold=None):
        self.reply = reply or (lambda request, n: f"yes nonce={n}")
        self.fingerprint, self.refuse, self.hold = fingerprint, refuse, hold
        self.requests, self.lock, self.released = [], threading.Lock(), threading.Event()
        self.active = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def _send(self, status, body):
                data = json.dumps(body).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass                             # the client was killed

            def do_GET(self):
                self._send(200, {"data": [{"id": "org/m"}]})

            def do_POST(self):
                with outer.lock:
                    outer.active += 1
                try:
                    self._answer()
                finally:
                    with outer.lock:
                        outer.active -= 1

            def _answer(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self.path.endswith("/chat/completions"):
                    return self._send(404, {})
                for field in outer.refuse:
                    if field in body:
                        return self._send(400, {"error": f"unknown field {field}"})
                with outer.lock:
                    outer.requests.append(body)
                    n = len(outer.requests)
                if outer.hold is not None and n > outer.hold:
                    outer.released.wait(30)
                choice = outer.reply(body, n)
                if choice is None:
                    return self._send(500, {"error": "boom"})
                if isinstance(choice, str):
                    choice = {"message": {"content": choice}, "finish_reason": "stop"}
                answer = {"choices": [choice], "usage": {"completion_tokens": 3}}
                if outer.fingerprint:
                    answer["system_fingerprint"] = outer.fingerprint
                self._send(200, answer)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def release(self):
        """Let the held requests go (their client is gone) and wait until none is in flight."""
        self.released.set()
        quiet = time.monotonic()
        while time.monotonic() - quiet < 0.2:
            if self.active:
                quiet = time.monotonic()
            time.sleep(0.01)
        self.hold = None
        self.released.clear()

    def close(self):
        self.released.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stub():
    made = []

    def make(**kw):
        made.append(Stub(**kw))
        return made[-1]
    yield make
    for s in made:
        s.close()


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setattr(base, "_TOKEN_IDS_REFUSED", {})
    monkeypatch.setattr(base, "_THINKING_TOGGLE_REFUSED", {})
    for name in ("GBENCH_SHARD", "GBENCH_REUSE_ROOT", "GBENCH_SMOKE", "GBENCH_RESULTS_DIR"):
        monkeypatch.delenv(name, raising=False)


def _samples(n=SAMPLES):
    return [([{"role": "user", "content": f"question {i}"}], "yes", {"id": i}) for i in range(n)]


def _suite(samples=None, eval_fn=None, **engine):
    """A single-turn suite over `samples`, scored by `eval_fn` (default: the reply says yes)."""
    def run(model_name, base_url, concurrency=1, **kw):
        return base.run_eval_suite(
            eval_name="gsm8k", model_name=model_name, base_url=base_url, concurrency=concurrency,
            samples=samples if samples is not None else _samples(),
            **({} if "async_eval_fn" in engine
               else {"eval_fn": eval_fn or (lambda pred, gold: pred.startswith(gold))}),
            attempt_count=kw.get("attempt_count"), temperature=kw.get("temperature"), **engine)
    return run


def _config(tmp_path, url, *, results="results", **kw):
    config = BenchmarkConfig()
    config.evals = ["gsm8k"]
    config.eval_concurrency = 1
    config.resume_samples = True
    config.remote_endpoint = url
    config.eval_max_output_tokens = 256
    config.results_dir = tmp_path / results
    for k, v in kw.items():
        setattr(config, k, v)
    config.initialize()
    return config


def _run(tmp_path, url, suite, **kw):
    """One gbench run of `suite`; its lock is released, as when its process ends."""
    config = _config(tmp_path, url, **kw)
    model = ModelConfig(short_name="m", hf_model_id="org/m", total_params_b=1.0, is_moe=False)
    try:
        with mock.patch.dict(SUITES, {"gsm8k": suite}):
            [result] = E.EvalsBenchmarkRunner(config).run(model, ModelFormat.HF)
    finally:
        config.log_manager.release_run_lock()
    return result


def _journals(tmp_path):
    return sorted(tmp_path.rglob(".journal_*"))


def _interrupted(tmp_path, stub, after=5, samples=None, replayed=0, **kw):
    """The journal of a run whose scorer raises once it received exactly `after` new replies,
    besides the `replayed` ones: the endpoint holds every later request until then."""
    seen = []

    def scorer(pred, gold):
        seen.append(pred)
        if len(seen) == replayed + after:
            raise RuntimeError("scorer died")
        return True
    stub.hold = len(stub.requests) + after
    result = _run(tmp_path, stub.url, _suite(samples, scorer), **kw)
    assert result["failed"] and "scorer died" in result["error"]
    stub.release()
    [path] = _journals(tmp_path)
    assert len(_records(path)) == replayed + after
    return path


def _records(path):
    out = {}
    for line in Path(path).read_bytes().splitlines():
        record = json.loads(line)
        if "at" in record:
            out[tuple(record["at"])] = record
    return out


def _by_position(result):
    return {(0, t["global_idx"], t["attempt_idx"]): t["response_text"]
            for t in result["sample_traces"]}


def _untimed(result):
    """A result without what two runs of one configuration never share."""
    out = json.loads(json.dumps(result))
    for key in ("duration_s", "decode_tok_s", "finished_at", "resume"):
        out.pop(key, None)
    for trace in out["sample_traces"]:
        trace.pop("decode_tok_s")
    return out


# --------------------------------------------------------------------------- #
# Recovery
# --------------------------------------------------------------------------- #
def test_a_scorer_crash_costs_no_saved_reply_and_every_sample_is_rescored(tmp_path, stub):
    s = stub()
    saved = _records(_interrupted(tmp_path, s))
    before = len(s.requests)
    result = _run(tmp_path, s.url, _suite(eval_fn=lambda pred, gold: False))
    assert len(s.requests) - before == SAMPLES - 5
    got = _by_position(result)
    assert all(got[at] == r["reply"]["text"] for at, r in saved.items())
    assert result["accuracy"] == 0.0                      # today's scorer, not the first run's
    assert result["resume"]["replies_replayed"] == 5
    assert result["resume"]["samples_requested"] == SAMPLES - 5
    assert result["resume"]["sessions"] == 2
    assert result["resume"]["model_identity"] == "unverified"
    assert _journals(tmp_path) == []                      # the result is saved


@pytest.mark.parametrize("model_args", [
    ["--models", "org/m"],
    ["--models", "org/m", "--remote-endpoint", "http://127.0.0.1:1/v1", "--tokenizer", "org/m"],
    ["--models", "m", "--served-model-id", "org/m"],
])
def test_cli_rescores_a_saved_reply_without_a_server(tmp_path, stub, model_args, monkeypatch):
    monkeypatch.setattr(cli, "registry", ModelRegistry())
    monkeypatch.setattr(cli, "DEFAULT_CONFIG", BenchmarkConfig())
    s = stub()
    samples = _samples(1)
    journal = _interrupted(tmp_path, s, after=1, samples=samples)
    original = journal.read_bytes()
    out = tmp_path / "results"
    argv = ["--rescore-only", *model_args, "--evals", "gsm8k",
            "--max-output-tokens", "256", "--results-dir", str(out)]
    with mock.patch.dict(SUITES, {"gsm8k": _suite(samples)}), \
            mock.patch("urllib.request.urlopen", side_effect=OSError("offline")) as http:
        assert cli.main(argv) == 0
    http.assert_not_called()
    [result] = out.rglob("eval_gsm8k_m_remote-endpoint.json")
    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["served_model_id"] == "org/m"
    assert data["correct_answers"] == 1
    assert data["resume"]["replies_replayed"] == 1
    assert data["resume"]["samples_requested"] == 0
    assert journal.read_bytes() == original
    metadata = json.loads((result.parent / "metadata.json").read_text(encoding="utf-8"))
    env = metadata["conditions"][0]["scaffold"]["pinned"]["serving_environment"]
    assert not env["gbench_started_server"] and env["endpoint"] is None
    assert env["num_gpus"] is None


def test_cli_rescore_dry_run_plans_no_server(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "registry", ModelRegistry())
    monkeypatch.setattr(cli, "DEFAULT_CONFIG", BenchmarkConfig())
    assert cli.main(["--rescore-only", "--models", "m", "--evals", "gsm8k",
                     "--dry-run", "--results-dir", str(tmp_path)]) == 0
    plan = capsys.readouterr().out
    assert "without a model server" in plan and "vllm serve" not in plan


@pytest.mark.parametrize("extra", [
    ["--remote-endpoint", "http://127.0.0.1:1/v1", "--tokenizer", "org/m"],
    ["--models", "m", "--golden"], ["--models", "m", "--preflight"],
    ["--models", "m", "--smoke"], ["--models", "m", "--input-lengths", "128"],
])
def test_cli_rescore_refuses_live_modes_and_model_discovery(extra, capsys):
    with mock.patch("urllib.request.urlopen") as http, pytest.raises(SystemExit) as stop:
        cli.main(["--rescore-only", "--evals", "gsm8k", *extra])
    assert stop.value.code == 2 and "--rescore-only" in capsys.readouterr().err
    http.assert_not_called()


def test_attempts_and_duplicate_samples_each_get_their_own_reply_once(tmp_path, stub):
    # duplicate ids and duplicate prompts, three attempts of each: many identical requests
    samples = [([{"role": "user", "content": f"q{i // 2}"}], "yes", {"id": i // 2})
               for i in range(6)]
    s = stub()
    first = _records(_interrupted(tmp_path, s, 4, samples, attempt_count=3))
    second = _records(_interrupted(tmp_path, s, 3, samples, replayed=4, attempt_count=3))
    assert first.items() <= second.items()
    before = len(s.requests)
    result = _run(tmp_path, s.url, _suite(samples), attempt_count=3)
    got = _by_position(result)
    assert all(got[at] == r["reply"]["text"] for at, r in second.items())
    assert len(set(got.values())) == 18 and len(s.requests) - before == 18 - 7
    assert result["resume"]["sessions"] == 3


@pytest.mark.parametrize("batch", [False, True])
def test_a_resumed_run_equals_an_uninterrupted_one(tmp_path, stub, batch):
    def reply(request, _n):
        i = int(request["messages"][-1]["content"].split()[-1])
        text = ["yes", "no", "yes, " + "and so on " * 5][i % 3]
        return {"message": {"content": text}, "finish_reason": "length" if i % 4 == 0 else "stop"}

    async def judge(traces):
        for t in traces:
            t["is_correct"] = t["response_text"].startswith("yes")
            t["status"] = "OK"
    suite = _suite(async_eval_fn=judge) if batch else _suite()
    whole = _run(tmp_path, stub(reply=reply).url, suite, results="whole")
    s = stub(reply=reply)
    _interrupted(tmp_path, s)
    resumed = _run(tmp_path, s.url, suite)
    assert resumed["resume"]["replies_replayed"] == 5 and "resume" not in whole
    whole, resumed = _untimed(whole), _untimed(resumed)
    # the stubs differ only in their port, which the scaffold pins
    assert whole.pop("scaffold_id") != resumed.pop("scaffold_id")
    assert whole == resumed


def test_bad_outcomes_are_replayed_and_failed_requests_are_asked_again(tmp_path, stub):
    down = [True]

    def reply(request, _n):
        i = int(request["messages"][-1]["content"].split()[-1])
        if i == 3 and down[0]:
            return None
        return [{"message": {"content": "no"}, "finish_reason": "stop"},
                {"message": {"content": ""}, "finish_reason": "stop"},
                {"message": {"content": "cut off"}, "finish_reason": "length"}, "yes"][i % 4]

    async def crash(_traces):
        raise RuntimeError("judge died")
    s = stub(reply=reply)
    with mock.patch.object(base.asyncio, "sleep", mock.AsyncMock()):
        assert _run(tmp_path, s.url, _suite(_samples(4), async_eval_fn=crash))["failed"]
    [path] = _journals(tmp_path)
    saved = _records(path)
    # an empty reply with generated tokens is text the server's parser lost: a harness error
    assert sorted(at[1] for at in saved) == [0, 2]
    down[0], before = False, len(s.requests)
    result = _run(tmp_path, s.url, _suite(_samples(4)))
    asked = [r["messages"][-1]["content"] for r in s.requests[before:]]
    assert sorted(asked) == ["question 1", "question 3"]
    assert result["sample_traces"][2]["status"] == "TRUNCATED"


def test_a_second_engine_call_never_replays_the_first_calls_reply(tmp_path, stub):
    """arc_agi asks a failed try again with the very same request, in a call of its own."""
    crash = [True]

    def suite(model_name, base_url, **kw):
        one = _suite(_samples(1))
        first = one(model_name, base_url)
        second = one(model_name, base_url)
        if crash[0]:
            raise RuntimeError("scorer died")
        return {**second, "both": [r["sample_traces"][0]["response_text"]
                                   for r in (first, second)]}
    s = stub()
    assert _run(tmp_path, s.url, suite)["failed"]
    crash[0] = False
    result = _run(tmp_path, s.url, suite)
    assert result["both"] == ["yes nonce=1", "yes nonce=2"] and len(s.requests) == 2


def test_a_refused_field_is_still_recorded_when_every_reply_is_replayed(tmp_path, stub):
    async def crash(_traces):
        raise RuntimeError("judge died")
    s = stub(refuse=("chat_template_kwargs", "return_token_ids"))
    _run(tmp_path, s.url, _suite(async_eval_fn=crash))
    before = len(s.requests)
    base._TOKEN_IDS_REFUSED.clear()
    base._THINKING_TOGGLE_REFUSED.clear()                 # a new process
    result = _run(tmp_path, s.url, _suite())
    assert len(s.requests) == before
    assert result["thinking_toggle_refused"]["accepted"] is False
    assert result["server_parser_token_ids"]["available"] is False


@pytest.mark.parametrize("second,identity", [("fp-a", "same_system_fingerprint"),
                                             ("fp-b", "mixed")])
def test_the_result_says_whether_one_backend_answered(tmp_path, stub, second, identity):
    s = stub(fingerprint="fp-a")
    _interrupted(tmp_path, s)
    s.fingerprint = second
    result = _run(tmp_path, s.url, _suite())
    assert result["resume"]["model_identity"] == identity
    assert ("system_fingerprint" in str(result.get("leaderboard_comparable_reason"))
            ) is (identity == "mixed")


# --------------------------------------------------------------------------- #
# Identity
# --------------------------------------------------------------------------- #
_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
_REQUEST = dict(model_name="m", messages=[{"role": "user", "content": [_IMAGE]}],
                extra_payload={"top_p": 0.9, "tools": [{"a": 1, "b": 2}]},
                max_output_tokens=64, temperature=0.5, thinking=False)


@pytest.mark.parametrize("change", [
    {"model_name": "other"},
    {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAB"}}]}]},
    {"extra_payload": {"top_p": 0.8, "tools": [{"a": 1, "b": 2}]}},
    {"extra_payload": {"top_p": 0.9, "tools": [{"b": 2, "a": 1}]}},        # the order is prompt
    {"extra_payload": {"top_p": 0.9, "tools": [{"a": 1, "b": 2}], "seed": 1}},
    {"max_output_tokens": 65}, {"max_output_tokens": None}, {"temperature": None},
    {"thinking": True}])
def test_any_change_of_the_request_changes_its_identity(change):
    same = base.request_sha256(base.chat_payload(**_REQUEST))
    assert same == base.request_sha256(base.chat_payload(**json.loads(json.dumps(_REQUEST))))
    assert same != base.request_sha256(base.chat_payload(**{**_REQUEST, **change}))


def test_what_is_hashed_is_what_is_sent(tmp_path, stub):
    s = stub()
    path = _interrupted(tmp_path, s, 1, _samples(1))
    [record] = _records(path).values()
    sent = dict(s.requests[0])
    assert sent.pop("return_token_ids") is True
    assert record["request"] == base.request_sha256(sent)


def test_a_changed_prompt_under_the_same_id_is_asked_again(tmp_path, stub):
    s = stub()
    edited = min(at[1] for at in _records(_interrupted(tmp_path, s)))
    changed = _samples()
    changed[edited] = ([{"role": "user", "content": "edited"}], "yes", {"id": edited})
    before = len(s.requests)
    _run(tmp_path, s.url, _suite(changed))
    asked = [r["messages"][-1]["content"] for r in s.requests[before:]]
    assert "edited" in asked and len(asked) == SAMPLES - 5 + 1


@pytest.mark.parametrize("change", [{"temperature": 0.7}, {"eval_max_output_tokens": 128},
                                    {"eval_thinking": True}, {"eval_concurrency": 2}])
def test_a_journal_of_another_configuration_is_left_alone(tmp_path, stub, change, caplog):
    s = stub()
    path = _interrupted(tmp_path, s)
    before = len(s.requests)
    result = _run(tmp_path, s.url, _suite(), **change)
    assert "resume" not in result and len(s.requests) - before == SAMPLES
    assert path.exists() and "written under another" in caplog.text


def test_another_endpoint_replays_nothing(tmp_path, stub):
    _interrupted(tmp_path, stub())
    other = stub()
    assert "resume" not in _run(tmp_path, other.url, _suite())
    assert len(other.requests) == SAMPLES


# --------------------------------------------------------------------------- #
# Ownership
# --------------------------------------------------------------------------- #
_CHILD = """
import sys
sys.path[:0] = [{repo!r}, {tests!r}]
import test_resume_samples as T
from pathlib import Path
T._run(Path(sys.argv[1]), sys.argv[2], T._suite(), **eval(sys.argv[3]))
"""


def _child(tmp_path, url, **kw):
    code = _CHILD.format(repo=str(REPO), tests=str(REPO / "tests"))
    return subprocess.Popen([sys.executable, "-c", code, str(tmp_path), url, repr(kw)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _until(condition, seconds=60):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def _saved(tmp_path):
    return sum(p.read_bytes().count(b'"at"') for p in _journals(tmp_path))


@pytest.mark.parametrize("graceful", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.name == "nt", reason="Windows has no SIGTERM to deliver"))])
def test_a_live_run_keeps_its_journal_and_a_killed_one_gives_it_up(tmp_path, stub, graceful):
    s = stub(hold=4)
    child = _child(tmp_path, s.url)
    try:
        _until(lambda: _saved(tmp_path) == 4 and len(s.requests) == 5)
        [path] = _journals(tmp_path)
        lock, why = lock_run_dir(path.parent)
        assert lock is None and why.startswith("in use by")
        journal = J.SampleJournal(LogManager(tmp_path / "results"), "eval_gsm8k_m_hf.json",
                                  json.loads(path.read_bytes().splitlines()[0])["identity"])
        journal.claim([tmp_path])
        assert path.exists() and journal._saved == {}
        journal._log_manager.release_run_lock()
    finally:
        (child.terminate if graceful else child.kill)()
        child.wait(30)
        s.release()
    before = len(s.requests)
    result = _run(tmp_path, s.url, _suite())
    assert result["resume"]["replies_replayed"] == 4
    assert len(s.requests) - before == SAMPLES - 4


def test_racing_runs_never_share_a_reply(tmp_path, stub):
    s = stub()
    _interrupted(tmp_path, s)
    before = len(s.requests)
    children = [_child(tmp_path, s.url) for _ in range(3)]
    assert [c.wait(90) for c in children] == [0, 0, 0]
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in tmp_path.rglob("eval_gsm8k_m_hf.json")]
    assert [r["resume"]["replies_replayed"] for r in results if r.get("resume")] == [5]
    assert len(s.requests) - before == 3 * SAMPLES - 5


def test_an_interrupted_run_directory_is_resumed_in_place(tmp_path, stub):
    s = stub()
    path = _interrupted(tmp_path, s)
    before = len(s.requests)
    result = _run(tmp_path, s.url, _suite(), results=path.parent.relative_to(tmp_path))
    assert result["resume"]["replies_replayed"] == 5
    assert len(s.requests) - before == SAMPLES - 5
    assert _journals(tmp_path) == [] and (path.parent / "eval_gsm8k_m_hf.json").exists()


def test_a_worker_abandoned_at_the_suite_timeout_writes_only_its_own_journal(tmp_path, stub):
    s = stub(hold=4)
    config = _config(tmp_path, s.url, suite_timeout=1)
    model = ModelConfig(short_name="m", hf_model_id="org/m", total_params_b=1.0, is_moe=False)
    config.evals = ["gsm8k", "boolq"]
    after = _suite(_samples(2))

    def next_suite(**kw):
        s.hold = None
        s.released.set()                                # the abandoned worker goes on beside it
        return after(**kw)
    with mock.patch.dict(SUITES, {"gsm8k": _suite(), "boolq": next_suite}):
        timed_out, done = E.EvalsBenchmarkRunner(config).run(model, ModelFormat.HF)
    assert timed_out["status"] == "timeout" and done["status"] == "success"
    _until(lambda: len(s.requests) == SAMPLES + 2 and not J._OPEN)
    [path] = _journals(tmp_path)
    assert path.name.startswith(".journal_eval_gsm8k_") and len(_records(path)) == SAMPLES
    config.log_manager.release_run_lock()
    result = _run(tmp_path, s.url, _suite(), suite_timeout=1, evals=["gsm8k"])
    assert "resume" not in result                       # another suite list, another scaffold


def test_without_a_run_lock_nothing_is_journaled(tmp_path, stub, monkeypatch, caplog):
    monkeypatch.setattr("gbench.utils.log_manager.lock_run_dir",
                        lambda d: (None, "cannot lock: no locks here"))
    s = stub()
    result = _run(tmp_path, s.url, _suite(eval_fn=lambda p, g: 1 / 0))
    assert result["failed"] and _journals(tmp_path) == []
    assert "without a journal" in caplog.text


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
def _journal(tmp_path, results="results", identity=None):
    return J.SampleJournal(LogManager(tmp_path / results), "eval_x_m_hf.json",
                           identity or {"suite": "x"})


def _ended(journal):
    journal.close()
    journal._log_manager.release_run_lock()


def _reply(text):
    return base.Reply(text, None, "stop")._asdict()


def _reopened(tmp_path):
    journal = _journal(tmp_path)
    journal.claim([tmp_path / "results"])
    return journal


def test_a_torn_tail_and_a_corrupt_record_cost_only_themselves(tmp_path, caplog):
    first = _journal(tmp_path)
    for i in range(3):
        first.append((0, i, 0), f"h{i}", _reply(str(i)), {})
    _ended(first)
    lines = first.path.read_bytes().splitlines(keepends=True)
    lines[2] = b'{"at": [0, 1, 0], "requ\n'
    first.path.write_bytes(b"".join(lines) + b'{"at": [0, 3, 0], "request": "h3"')
    second = _reopened(tmp_path)
    assert "1 corrupt record" in caplog.text
    second.append((0, 4, 0), "h4", _reply("4"), {})     # on a line of its own
    _ended(second)
    third = _reopened(tmp_path)
    assert sorted(third._saved) == [(0, 0, 0), (0, 2, 0), (0, 4, 0)]
    assert third.take((0, 0, 0), "other") is None
    assert third.take((0, 0, 0), "h0")["reply"]["text"] == "0"
    assert third.take((0, 0, 0), "h0") is None          # once
    _ended(third)


@pytest.mark.parametrize("damage", [
    lambda header: {**header, "schema": 99}, lambda header: {"schema": J.SCHEMA},
    lambda header: ["not", "a", "header"]])
def test_an_unknown_journal_is_left_alone(tmp_path, damage, caplog):
    first = _journal(tmp_path)
    first.append((0, 0, 0), "h", _reply("a"), {})
    _ended(first)
    header, record = first.path.read_bytes().splitlines()
    first.path.write_bytes(json.dumps(damage(json.loads(header))).encode() + b"\n" + record + b"\n")
    second = _reopened(tmp_path)
    assert second._saved == {} and first.path.exists() and "not replaying" in caplog.text
    _ended(second)


@pytest.mark.parametrize("short", [False, True])
def test_a_write_error_ends_the_journal_not_the_evaluation(tmp_path, stub, caplog, short):
    real = J.SampleJournal._write
    writes = []

    def full(self, line):
        writes.append(line)
        if len(writes) < 3:
            return real(self, line)
        if short:                                       # the disk took part of the line
            self._file.write(line.encode()[:10])
        raise OSError(28, "No space left on device")
    s = stub()
    with mock.patch.object(J.SampleJournal, "_write", full):
        result = _run(tmp_path, s.url, _suite())
    assert result["status"] == "success" and result["total_questions"] == SAMPLES
    assert len(writes) == 3 and caplog.text.count("cannot write") == 1


def test_a_reply_redaction_would_change_never_reaches_the_disk(tmp_path, stub, monkeypatch):
    secret = "sk-planted-credential-0123456789"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    s = stub(reply=lambda request, n: f"the key is {secret}" if n == 2 else f"yes {n}")

    async def crash(_traces):
        raise RuntimeError("judge died")
    with mock.patch.object(E.EvalsBenchmarkRunner, "_redact_results_dir"):     # no sweep after it
        _run(tmp_path, s.url, _suite(async_eval_fn=crash))
    [path] = _journals(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert secret not in text and "REDACTED" not in text
    assert "question" not in text and s.url not in text          # no prompt, no endpoint
    assert len(s.requests) == SAMPLES and len(_records(path)) == SAMPLES - 1


# --------------------------------------------------------------------------- #
# The rest of gbench
# --------------------------------------------------------------------------- #
def test_off_by_default_nothing_is_written_or_replayed(tmp_path, stub):
    assert cli.create_parser().parse_args([]).resume_samples is False
    s = stub()
    _interrupted(tmp_path, s)
    before = len(s.requests)
    with mock.patch.object(J, "SampleJournal", side_effect=AssertionError("opened")):
        result = _run(tmp_path, s.url, _suite(), resume_samples=False)
    assert "resume" not in result and len(s.requests) - before == SAMPLES
    assert len(_journals(tmp_path)) == 1


def test_a_finished_result_is_reused_before_any_reply_is_replayed(tmp_path, stub):
    s = stub()
    _run(tmp_path, s.url, _suite())
    before = len(s.requests)
    result = _run(tmp_path, s.url, _suite(), skip_existing=True)
    assert result["reused_from"] and len(s.requests) == before and _journals(tmp_path) == []


def test_a_tool_loop_is_not_journaled(tmp_path, stub):
    async def tool(_name, _args):
        return "ok"
    s = stub()
    result = _run(tmp_path, s.url, _suite(eval_fn=lambda p, g: 1 / 0, tool_executor=tool))
    assert result["failed"] and _journals(tmp_path) == []


def test_a_smoke_run_refuses_the_flag(capsys):
    argv = ["gbench", "--smoke", "--resume-samples", "--evals", "gsm8k", "--evals-only",
            "--models", "org/m", "--tokenizer", "org/m",
            "--remote-endpoint", "http://127.0.0.1:1/v1"]
    with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 2 and "--resume-samples cannot be combined" in capsys.readouterr().err


def test_a_resumed_shard_merges_with_the_others(tmp_path, stub, monkeypatch):
    from gbench.merge import merge_runs
    s = stub()
    monkeypatch.setenv("GBENCH_SHARD", "1/2")
    _interrupted(tmp_path, s, 3)
    one = _run(tmp_path, s.url, _suite())
    monkeypatch.setenv("GBENCH_SHARD", "2/2")
    two = _run(tmp_path, s.url, _suite(), results="node2")
    assert one["resume"]["replies_replayed"] == 3 and "resume" not in two
    dirs = [next(p.parent for p in (tmp_path / d).rglob("eval_*.shard-*.json")
                 if json.loads(p.read_text(encoding="utf-8"))["status"] == "success")
            for d in ("results", "node2")]
    (dirs[1] / ".journal_eval_gsm8k_m_hf.shard-2of2.left.jsonl").write_text("not a result\n")
    for d in dirs:
        (d / "metadata.json").write_text("{}")
    merged = merge_runs(dirs, tmp_path / "merged")
    [union] = [json.loads(p.read_text(encoding="utf-8"))
               for p in Path(tmp_path / "merged").rglob("eval_*.json")]
    assert merged is not None and len(union["sample_traces"]) == SAMPLES
    assert len({t["response_text"] for t in union["sample_traces"]}) == SAMPLES


def test_a_pool_resumes_and_does_not_learn_a_resumed_duration(tmp_path, stub, monkeypatch):
    s = stub()
    _interrupted(tmp_path, s, results="results/pool-1/gsm8k")
    monkeypatch.setenv("GBENCH_REUSE_ROOT", str(tmp_path / "results"))
    result = _run(tmp_path, s.url, _suite(), results="results/pool-2/gsm8k")
    assert result["resume"]["replies_replayed"] == 5
    path = tmp_path / "r.json"
    path.write_text(json.dumps(result))
    assert pool._clean_result(path) is False
    path.write_text(json.dumps({k: v for k, v in result.items() if k != "resume"}))
    assert pool._clean_result(path) is True


@pytest.mark.parametrize("mode", ["--resume-samples", "--rescore-only"])
def test_the_pool_tells_its_suites_where_to_look(tmp_path, monkeypatch, mode):
    seen = {}

    def run_pool(plan, base_argv, root, opts, **kw):
        seen["env"] = kw["child_env"]("gsm8k", {})
        seen["argv"] = base_argv("gsm8k") if callable(base_argv) else base_argv
        seen["metrics_url"] = kw["gate"].url
        raise SystemExit(0)
    monkeypatch.setattr(pool, "run_pool", run_pool)
    argv = ["--models", "org/m", "--evals", "gsm8k", "--evals-only", "--parallel-suites", "2",
            "--remote-endpoint", "http://127.0.0.1:1/v1", "--tokenizer", "org/m",
            "--results-dir", str(tmp_path), mode]
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert seen["env"] == {"GBENCH_REUSE_ROOT": str(tmp_path.absolute())}
    assert mode in seen["argv"]
    assert (seen["metrics_url"] is None) == (mode == "--rescore-only")


def test_the_web_results_views_do_not_list_a_journal():
    pytest.importorskip("fastapi")
    from gbench.web import gcs_sync
    assert gcs_sync._is_hidden_name(".journal_eval_gsm8k_m_hf.0123456789ab.jsonl")


def test_an_unserializable_request_fails_as_it_does_without_a_journal():
    journal = mock.MagicMock()
    request = {**_REQUEST, "extra_payload": {"tools": {1, 2}}}
    with mock.patch.object(base, "_send_single_request",
                           mock.AsyncMock(return_value=base.Reply(None, None, error="x"))) as send:
        reply = asyncio.run(base._replay_or_send(journal, (0, 0, 0), request, session=None))
    assert reply.error == "x" and send.await_count == 1 and not journal.append.called
