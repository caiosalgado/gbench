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

"""base.run_eval_suite and its request path: reply health, retries and accounting.

* A reply that ran to the cap made of one repeated character (a run of spaces) is `looping`,
  not `truncated`.
* A reply stopped at the suite's official max_tokens keeps `truncated` (never `non_convergent`).
* A follow-up request of a suite's protocol that got no reply is counted as base's harness error,
  not as a suite exclusion.
* An endpoint that refuses `return_token_ids` gets requests without it for the rest of the run.
* A context-length 400 in vLLM's exact-count and character-count wordings is retried with a
  lower max_tokens, and the reply records the budget it answered (Reply.max_tokens_sent).
* A transient HTTP error is tried again after a bounded wait (`Retry-After` or a growing
  backoff); a permanent one is sent once.
* pass^k counts only the samples with every attempt scored.
* redact_tree records a file under the stat taken before the scan that found it clean.
* gbench_cache_dir is absolute; TAU2_TEMPERATURE and the GBENCH_CULER_* spellings move the
  run-shaping snapshot as their canonical names do; an empty presharded shard names its full set.

Nothing here touches the network (one test serves itself on localhost), docker or Gemini.
"""

import asyncio
import http.server
import json
import os
import threading
import time
from unittest import mock

import pytest

from gbench.runners.eval_suites import base


@pytest.fixture(autouse=True)
def _fresh_token_ids_state():
    base._TOKEN_IDS_REFUSED.clear()
    yield
    base._TOKEN_IDS_REFUSED.clear()


def _reply(text, finish="stop", tokens=5, error=None):
    return base.Reply(text=text, tool_calls=None, finish_reason=finish, reasoning=None,
                      error=error, completion_tokens=tokens, stop_reason=None)


def _run(answer_of, samples, **kw):
    async def _fake_send(**k):
        msgs = k["messages"]
        last = next(m["content"] for m in reversed(msgs) if m.get("role") == "user")
        return answer_of(last, k)

    with mock.patch.object(base, "_send_single_request", _fake_send):
        return base.run_eval_suite(eval_name="unit_base_health", model_name="m",
                                   base_url="http://x", concurrency=4, samples=samples,
                                   max_output_tokens=kw.pop("max_output_tokens", 64), **kw)


def _samples(n):
    return [([{"role": "user", "content": f"q{i}"}], "A", {}) for i in range(n)]


def test_requests_start_in_the_order_of_the_samples():
    """Prompts with the same long beginning follow each other in a suite's samples. Sent in that
    order, they find it in the server's prefix cache."""
    asked = []

    def answer(question, _request):
        asked.append(question)
        return _reply("A")

    # A run counts each prompt's tokens in a thread, and a slow count lets others pass.
    async def count_at_once(messages, max_tokens, *_args, **_kwargs):
        return base.clamp_to_context(messages, max_tokens)

    with mock.patch.object(base, "clamp_to_context_async", count_at_once):
        _run(answer, _samples(50), eval_fn=lambda *_a: True)
    assert asked == [f"q{i}" for i in range(50)]


# --------------------------------------------------------------------------- #
# reply health
# --------------------------------------------------------------------------- #
def test_a_reply_of_spaces_at_the_cap_is_looping_and_names_its_run():
    spaces = "Here is the page " + " " * 50000 + "end"
    assert base.classify_reply(_reply(spaces, finish="length")) == "looping"
    assert base.classify_reply(_reply(" ".join(str(i) for i in range(5000)),
                                      finish="length")) == "truncated"
    rec = base.degenerate_char_run(spaces)
    assert rec["repeated"] == "whitespace" and rec["repeat_count"] >= 50000
    assert base.degenerate_char_run("x = 1\n" * 300) is None
    res = _run(lambda q, k: _reply(spaces, finish="length", tokens=64), _samples(1))
    t = res["sample_traces"][0]
    assert t["health"] == "looping" and res["looping_responses"] == 1
    assert t["repetition_onset"]["kind"] == "character_run"


def test_official_cap_replies_are_never_relabelled_non_convergent():
    """A cruxeval-like run: 100-token official caps against a ~20-token healthy median."""
    traces = [{"sample_idx": i, "health": "ok", "completion_tokens": 20} for i in range(10)]
    traces += [{"sample_idx": 10 + i, "health": "truncated", "completion_tokens": 100}
               for i in range(5)]
    caps = {10 + i: 100 for i in range(5)}
    assert base.reclassify_non_convergent([dict(t) for t in traces], caps) == 0
    assert base.reclassify_non_convergent([dict(t) for t in traces]) == 5


def test_the_looping_warning_does_not_blame_a_cap_that_was_never_sent(caplog):
    spaces = "x " + " " * 5000
    sampling = base.OfficialSampling(reference="unit", send_temperature=False,
                                     send_max_tokens=False)
    with caplog.at_level("WARNING"):
        _run(lambda q, k: _reply(spaces, finish="length"), _samples(1),
             official_sampling=sampling, max_output_tokens=None)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "ran to the end of the context window" in text
    assert "Raising --max-output-tokens" not in text


# --------------------------------------------------------------------------- #
# a follow-up request that got no reply
# --------------------------------------------------------------------------- #
def test_a_follow_up_request_with_no_reply_is_base_accounted():
    async def scorer(traces):
        for t in traces:
            t["is_correct"], t["status"] = True, "OK"
            if t["sample_idx"] == 1:
                t["harness_error"] = base.endpoint_harness_error("FAILED",
                                                                 "last-chance request: 500")
                t["scoring_excluded"] = True
    res = _run(lambda q, k: _reply("A"), _samples(2), async_eval_fn=scorer)
    assert res["request_harness_errors"] == {"endpoint_failure": 1}
    assert "follow-up request(s) of the suite's protocol" in res["status_reason"]
    assert "scoring_excluded 1 (left out of the score by the suite)" not in res["status_reason"]
    assert res["status"] == "completed_with_errors" and res["accuracy"] == 100.0


# --------------------------------------------------------------------------- #
# the request path: return_token_ids refusal and context-length retries
# --------------------------------------------------------------------------- #
class _Resp:
    def __init__(self, status, body, headers=None):
        self.status, self._body, self.headers = status, body, headers or {}

    async def json(self):
        return self._body

    async def text(self):
        return self._body if isinstance(self._body, str) else json.dumps(self._body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Session:
    """Answers each post with the next scripted (status, body[, headers])."""

    def __init__(self, script):
        self.script = list(script)
        self.sent = []

    def post(self, url, json=None, **kw):
        self.sent.append(dict(json))
        return _Resp(*self.script.pop(0))


def _ok_body(text="done", finish="stop"):
    return {"choices": [{"message": {"role": "assistant", "content": text},
                         "finish_reason": finish}],
            "usage": {"completion_tokens": 3}}


def _send(session, max_tokens=4096):
    async def go():
        return await base._send_single_request(
            session=session, api_url="http://stub/v1/chat/completions", model_name="m",
            messages=[{"role": "user", "content": "q"}], extra_payload={},
            semaphore=asyncio.Semaphore(1), pbar=None, max_output_tokens=max_tokens,
            temperature=0.0)
    return asyncio.run(go())


def test_an_endpoint_that_refuses_return_token_ids_gets_requests_without_it():
    session = _Session([
        (400, "Unrecognized request argument supplied: return_token_ids"), (200, _ok_body())])
    reply = _send(session)
    assert reply.text == "done"
    assert "return_token_ids" in session.sent[0] and "return_token_ids" not in session.sent[1]
    rec = base.server_parser_token_ids_record()
    assert rec["available"] is False and "refused return_token_ids" in rec["reason"]
    later = _Session([(200, _ok_body())])
    _send(later)
    assert "return_token_ids" not in later.sent[0]          # the rest of the run


def test_an_exact_prompt_count_gets_an_exact_clamp_and_the_reply_records_it():
    err = ("This model's maximum context length is 8192 tokens. However, you requested 4096 "
           "output tokens and your prompt contains 5000 input tokens, for a total of 9096 tokens.")
    session = _Session([(400, err), (200, _ok_body(finish="length"))])
    reply = _send(session, max_tokens=4096)
    assert session.sent[1]["max_tokens"] == 8192 - 5000 - 16
    assert reply.max_tokens_sent == 8192 - 5000 - 16


def test_a_character_count_rejection_is_retried_with_less_room():
    err = ("This model's maximum context length is 8192 tokens. However, you requested 4096 "
           "output tokens and your prompt contains 30000 characters (more than 16384 characters, "
           "which is the upper bound for 4096 input tokens).")
    session = _Session([(400, err), (200, _ok_body())])
    reply = _send(session, max_tokens=4096)
    assert session.sent[1]["max_tokens"] < 4096 and reply.text == "done"
    # a prompt whose lower bound fills the window is over context, not retried
    err_big = err.replace("30000 characters", "40000 characters")
    over = _send(_Session([(400, err_big)]), max_tokens=4096)
    assert over.text is None and over.error.startswith(base.OVER_CONTEXT_ERROR)


def test_a_reply_at_a_lowered_budget_is_not_counted_at_the_official_cap():
    async def fake_send(**k):
        return base.Reply("partial", None, "length", None, None, 10, None, None, None, None, 100)
    samples = [([{"role": "user", "content": "q"}], "A", {"max_tokens": 1000})]
    with mock.patch.object(base, "_send_single_request", fake_send):
        res = base.run_eval_suite(eval_name="unit_base_budget", model_name="m",
                                  base_url="http://x", concurrency=1, samples=samples,
                                  max_output_tokens=64, eval_fn=lambda r, g: False)
    t = res["sample_traces"][0]
    assert t["max_tokens_sent"] == 100
    assert 100 not in (res.get("official_max_tokens_sent") or [])


# --------------------------------------------------------------------------- #
# pass^k over the samples with every attempt scored
# --------------------------------------------------------------------------- #
def test_pass_hat_k_needs_every_attempt_scored():
    async def scorer(traces):
        for t in traces:
            t["status"] = "OK"
            t["is_correct"] = True
            if t["source_sample_idx"] == 0 and t["attempt_idx"] == 1:
                t["judge_grade"] = "JUDGE_OUTAGE"
    res = _run(lambda q, k: _reply("A"), _samples(2), async_eval_fn=scorer, attempt_count=2,
               supports_attempts=True)
    rep = res["attempts"]
    assert rep["pass_hat_k"] == 100.0 and rep["pass_hat_k_samples"] == 1
    assert rep["samples_with_fewer_scored_attempts"] == 1
    assert "left out of pass^k" in rep["fewer_scored_attempts_note"]


# --------------------------------------------------------------------------- #
# redact_tree
# --------------------------------------------------------------------------- #
def test_bytes_appended_after_the_clean_scan_are_scanned_next_sweep(tmp_path, monkeypatch):
    secret = "sk-unit-secret-value-0123456789"
    path = tmp_path / "log.txt"
    path.write_text("clean line\n", encoding="utf-8")
    real = base.redact_file
    state = {"calls": 0}

    def scan_then_append(p, secrets=None):
        out = real(p, secrets)
        state["calls"] += 1
        if state["calls"] == 1:
            with open(p, "a", encoding="utf-8") as f:
                f.write(f"late {secret}\n")
        return out
    monkeypatch.setattr(base, "redact_file", scan_then_append)
    base._TREE_SEEN.clear()
    base.redact_tree(tmp_path, [secret])
    assert secret in path.read_text(encoding="utf-8")            # appended after the scan
    monkeypatch.setattr(base, "redact_file", real)
    base.redact_tree(tmp_path, [secret])
    assert secret not in path.read_text(encoding="utf-8")        # scanned again


# --------------------------------------------------------------------------- #
# small shared rules
# --------------------------------------------------------------------------- #
def test_the_cache_dir_is_absolute(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GBENCH_CACHE_DIR", "cache")
    assert base.gbench_cache_dir() == str(tmp_path / "cache")
    monkeypatch.setenv("GBENCH_CACHE_DIR", "~/gbc")
    assert base.gbench_cache_dir() == os.path.join(os.path.expanduser("~"), "gbc")


def test_legacy_spellings_move_the_snapshot_under_the_canonical_name():
    for suite in ("tau2", "tau3"):
        canon = base.temperature_env_var(suite)
        assert base.run_shaping_env([suite], environ={"TAU2_TEMPERATURE": "0.3"}) == \
            base.run_shaping_env([suite], environ={canon: "0.3"}) == {"decode": {canon: "0.3"}}
    for legacy, canon in (("GBENCH_CULER_WINDOW", "GBENCH_LONGBENCH_V2_CODE_WINDOW"),
                          ("GBENCH_CULER_ALL_DOMAINS", "GBENCH_LONGBENCH_V2_CODE_ALL_DOMAINS"),
                          ("CULER_ALL_DOMAINS", "GBENCH_LONGBENCH_V2_CODE_ALL_DOMAINS")):
        assert base.run_shaping_env(["longbench_v2_code"], environ={legacy: "1"}) == \
            base.run_shaping_env(["longbench_v2_code"], environ={canon: "1"})
    assert "GBENCH_CULER_WINDOW" not in base.RUN_SHAPING_SUITE_ENV["longbench_v2_code"]


def test_an_empty_presharded_shard_names_its_full_set(monkeypatch):
    monkeypatch.setenv("GBENCH_SHARD", "3/4")
    res = base.run_eval_suite(eval_name="unit_base_shard", model_name="m", base_url="http://x",
                              concurrency=1, samples=[], max_output_tokens=64,
                              full_set_items=2)
    assert res["empty_shard"] is True and res["full_set_items"] == 2
    assert "(2 in the full set)" in res["status_reason"]


def test_an_empty_presharded_shard_without_its_size_does_not_claim_zero(monkeypatch):
    monkeypatch.setenv("GBENCH_SHARD", "3/4")
    res = base.run_eval_suite(eval_name="unit_base_shard", model_name="m", base_url="http://x",
                              concurrency=1, samples=[], max_output_tokens=64)
    assert res["empty_shard"] is True and res["full_set_items"] is None
    assert "(0 in the full set)" not in res["status_reason"]


def test_thinking_toggle_refused_falls_back_gracefully():
    import asyncio
    from unittest.mock import MagicMock

    base._THINKING_TOGGLE_REFUSED.clear()
    base._TOKEN_IDS_REFUSED.clear()
    seen_payloads = []

    class _FakeResp:
        def __init__(self, status, body):
            self.status = status
            self._body = body

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def text(self):
            return self._body

        async def json(self):
            import json
            return json.loads(self._body)

    class _FakeSession:
        def post(self, url, json=None):
            seen_payloads.append(dict(json))
            if "chat_template_kwargs" in json:
                return _FakeResp(400, '{"error":"Extra inputs are not permitted: chat_template_kwargs"}')
            return _FakeResp(200, '{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}')

    try:
        reply = asyncio.run(base._send_single_request(
            session=_FakeSession(),
            api_url="http://127.0.0.1:9/v1/chat/completions",
            model_name="strict-openai-model",
            messages=[{"role": "user", "content": "hi"}],
            extra_payload={},
            semaphore=asyncio.Semaphore(1),
            pbar=MagicMock(),
            max_output_tokens=64,
            temperature=0.0,
            thinking=True,
        ))
        assert reply.text == "ok"
        assert len(seen_payloads) == 2
        assert "chat_template_kwargs" in seen_payloads[0]
        assert "chat_template_kwargs" not in seen_payloads[1]
        rec = base.thinking_toggle_refused_record()
        assert rec["requested"] is True and rec["accepted"] is False
    finally:
        base._THINKING_TOGGLE_REFUSED.clear()
        base._TOKEN_IDS_REFUSED.clear()


# --------------------------------------------------------------------------- #
# the request path: transient HTTP errors
# --------------------------------------------------------------------------- #
@pytest.fixture
def waits(monkeypatch):
    """The waits between attempts, recorded instead of slept, with the jitter fixed at 0.5 s."""
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(base.asyncio, "sleep", sleep)
    monkeypatch.setattr(base.random, "random", lambda: 0.5)
    return slept


@pytest.mark.parametrize("status", [408, 425, 429, 500, 502, 503, 504])
def test_a_transient_http_error_is_tried_again_after_a_growing_wait(waits, status):
    session = _Session([(status, "busy"), (status, "busy"), (200, _ok_body())])
    assert _send(session).text == "done"
    assert waits == [1.5, 2.5]


@pytest.mark.parametrize("retry_after, wait", [
    ("1", 1.5), ("7", 7.5), (" 7 ", 7.5),
    ("0", 1.5),                                     # never shorter than the backoff
    ("3600", 30.5), ("9" * 400, 30.5),              # capped
    ("soon", 1.5), ("-5", 1.5), ("", 1.5),          # not valid: the backoff
    ("Wed, 21 Oct 2015 07:28:10 GMT", 10.5),
    ("Wed Oct 21 07:28:10 2015", 10.5),             # the obsolete form, also UTC
    ("Wed, 21 Oct 2015 07:27:00 GMT", 1.5),         # already past
])
def test_retry_after_is_honoured_and_capped(waits, monkeypatch, retry_after, wait):
    monkeypatch.setattr(base.time, "time", lambda: 1445412480.0)    # 21 Oct 2015 07:28:00 UTC
    session = _Session([(429, "slow down", {"Retry-After": retry_after}), (200, _ok_body())])
    assert _send(session).text == "done"
    assert waits == [pytest.approx(wait)]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_a_permanent_http_error_is_sent_once(waits, status):
    session = _Session([(status, "no")])
    reply = _send(session)
    assert reply.text is None and reply.error == f"HTTP {status}: no"
    assert len(session.sent) == 1 and waits == []


def test_a_server_that_never_recovers_ends_after_three_attempts(waits):
    session = _Session([(503, "down", {"Retry-After": "86400"})] * 3)
    reply = _send(session)
    assert reply.text is None and reply.error == "HTTP 503: down"
    assert len(session.sent) == 3
    assert waits == [30.5, 30.5]                    # none after the last attempt


def test_a_waiting_request_keeps_its_slot_and_can_be_cancelled():
    async def go():
        slot = asyncio.Semaphore(1)
        session = _Session([(503, "busy", {"Retry-After": "20"})])
        task = asyncio.create_task(base._send_single_request(
            session=session, api_url="http://stub/v1/chat/completions", model_name="m",
            messages=[{"role": "user", "content": "q"}], extra_payload={}, semaphore=slot,
            pbar=None))
        while not session.sent:
            await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        assert slot.locked() and not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not slot.locked() and len(session.sent) == 1
    asyncio.run(go())


def test_a_one_second_outage_loses_no_sample():
    """Against a real local server that refuses everything for one second, mid-run."""
    lock, answered, outage = threading.Lock(), [], []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            now = time.monotonic()
            with lock:
                if len(answered) >= 16 and not outage:
                    outage.append(now + 1.0)
                busy = bool(outage) and now < outage[0]
                if not busy:
                    answered.append(now)
            body = json.dumps({"error": "busy"} if busy else _ok_body("A")).encode()
            self.send_response(429 if busy else 200)
            if busy:
                self.send_header("Retry-After", "1")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        res = base.run_eval_suite(eval_name="unit_base_outage", model_name="m",
                                  base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                  concurrency=8, samples=_samples(64), max_output_tokens=64,
                                  eval_fn=lambda text, gold: text == gold)
    finally:
        server.shutdown()
        server.server_close()
    assert outage and res["failed_requests"] == 0
    assert res["status"] == "success" and res["accuracy"] == 100.0
