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
"""webarena_verified: which tasks run, the containers around a run, the score,
and the launcher that runs inside the image."""

import contextlib
import gzip
import http.server
import importlib.util
import json
import os
import pathlib
import pickle
import signal
import subprocess
import sys
import threading
import time
import types
import zipfile

import pytest

from gbench.runners.eval_suites import base
from gbench.runners.eval_suites import webarena_verified as wa
from gbench.utils import process_groups

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _launcher():
    spec = importlib.util.spec_from_file_location(
        "webarena_verified_run",
        ROOT / "gbench/docker/webarena_verified_run.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


launcher = _launcher()


def _task(task_id, *sites, kind="retrieve", hard=False):
    return {
        "task_id": task_id,
        "sites": list(sites),
        "intent": f"question {task_id}",
        "task_type": kind,
        "hard": hard,
    }


TASKS = [
    _task(0, "shopping_admin", hard=True),
    _task(1, "shopping_admin", kind="mutate"),
    _task(2, "reddit", kind="mutate"),
    _task(3, "shopping", hard=True),
    _task(4, "shopping", "reddit", kind="mutate"),
    _task(5, "map", "wikipedia", kind="navigate"),
]


def _row(task_id, score, end="answered", error=None):
    verdict = {"answer": "{}", "evaluators_results": [], "score": score}
    return {
        "task_id": task_id,
        "score": score,
        "end": end,
        "n_steps": 3,
        "error": error,
        "verdict": verdict if end == "answered" else None,
        "steps": [],
        "stats": {"n_retry": 0},
    }


class FakeDocker:
    """Answers the docker commands of a run and keeps them."""

    def __init__(self, rows, missing=(), listing=None, code=0):
        self.rows, self.missing, self.code = rows, set(missing), code
        self.calls, self.config = [], None
        self.stopped, self.in_use, self.broken = "-none", None, None
        self.hangs, self.signals, self.daemon_fails = (), 0, False
        self.agent, self.client, self.attached = None, None, 0
        self.at_start = lambda: None
        self.listing = {
            "launcher": wa.LAUNCHER,
            "dataset_sha256": wa.DATASET_SHA256,
            "tasks": TASKS,
            "versions": {},
            **(listing or {}),
        }

    def __call__(self, cmd, input=None, stdout=None, stderr=None, **kwargs):
        self.calls.append(list(cmd))
        code, out, err = 0, "", ""
        if cmd[1] in self.hangs:
            raise subprocess.TimeoutExpired(cmd, 600)
        if cmd[1:3] == ["rm", "-f"] and cmd[4].endswith("-agent"):
            # Otherwise it could still start the container.
            assert (
                not self.client
                or self.client.killed
                or self.client.returncode is not None
            )
            if self.signals:
                self.signals -= 1
                raise KeyboardInterrupt
        if self.daemon_fails:
            code = 1
        elif cmd[1:3] == ["network", "rm"] and self.attached:
            self.attached -= 1
            code, err = 1, "network x has active endpoints"
        elif cmd[1:3] == ["inspect", "-f"]:
            out = str(not cmd[-1].endswith(self.stopped)).lower()
        elif cmd[1:2] == ["ps"]:
            out = "a1b2c3" if cmd[-1] == f"volume={self.in_use}" else ""
        elif cmd[2:3] == ["inspect"]:
            code = int(cmd[-1] in self.missing)
            out = "127.0.0.1\n"
        elif cmd[1:3] == ["run", "-d"]:
            self.at_start()
            code = int(cmd[-1] == self.broken)
        elif "--tasks" in cmd:
            out = json.dumps(self.listing)
        elif self.signals and "webarena_verified_run" in cmd:
            self.signals -= 1
            raise KeyboardInterrupt
        elif "webarena_verified_run" in cmd:
            self.config, code = json.loads(input), self.code
            rows = [
                r for r in self.rows if r["task_id"] in self.config["task_ids"]
            ]
            out = json.dumps({**self.listing, "tasks": rows, "rounds": 1})
            if code:
                stderr.write("Traceback: the site did not come up")
        return subprocess.CompletedProcess(cmd, code, out, err)

    def of(self, *words):
        return [c for c in self.calls if c[1 : 1 + len(words)] == list(words)]

    def popen(self, cmd, stdin, stdout, stderr, text):
        """The `docker run` of the launcher, which launch() waits for. With
        `agent` set, that function answers for the agent's container."""
        docker = self

        class Popen:
            returncode, killed = None, False

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                assert self.returncode is not None or self.killed

            def communicate(self, text, timeout):
                if docker.agent and "--tasks" not in cmd:
                    self.returncode = docker.agent(text)
                    if self.returncode is None:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    return "", None
                done = docker(cmd, input=text, stderr=stderr)
                self.returncode = done.returncode
                return done.stdout, None

            def kill(self):
                self.killed = True

        self.at_start()
        self.client = Popen()
        return self.client


@pytest.fixture
def docker(monkeypatch):
    def install(rows=(), **kwargs):
        fake = FakeDocker(list(rows), **kwargs)
        monkeypatch.setattr(wa.subprocess, "run", fake)
        monkeypatch.setattr(wa.subprocess, "Popen", fake.popen)
        return fake

    monkeypatch.setattr(
        wa.container_guard, "require_metadata_blocked", lambda *a, **k: ""
    )
    monkeypatch.setattr(
        wa.gemini_relay, "network_gateway", lambda *a, **k: "127.0.0.1"
    )
    for name in (
        "GBENCH_SHARD",
        "GBENCH_WEBARENA_SITES",
        "GBENCH_WEBARENA_WIKIPEDIA_DIR",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLLM_API_KEY", "a-real-key")
    return install


def _run(**kwargs):
    return wa.run_webarena_verified("m", "http://127.0.0.1:9/v1", **kwargs)


# ------------------------------------------------------------------------- #
# which tasks run
# ------------------------------------------------------------------------- #
def test_a_site_list_selects_the_tasks_that_need_no_other_site(monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit, shopping")
    assert wa.selected_sites() == ["shopping", "reddit"]
    tasks = wa.select_tasks(TASKS, wa.selected_sites(), None)
    assert [t["task_id"] for t in tasks] == [2, 3, 4]
    assert tasks[-1]["category"] == "reddit+shopping"
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit,forum")
    with pytest.raises(ValueError, match="unknown site.* forum"):
        wa.selected_sites()


def test_the_shards_hold_every_task_once_and_the_limit_spreads_over_the_sites(
    monkeypatch,
):
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    drawn = wa.select_tasks(TASKS, list(wa.SITES), 4)
    assert len({t["category"] for t in drawn}) == 4
    shards = []
    for i in (1, 2):
        monkeypatch.setenv("GBENCH_SHARD", f"{i}/2")
        shards += wa.select_tasks(TASKS, list(wa.SITES), None)
    assert sorted(t["task_id"] for t in shards) == [0, 1, 2, 3, 4, 5]
    drawn = wa.select_tasks(TASKS, list(wa.SITES), 2)
    assert len(drawn) == 2 and all(t in shards[3:] for t in drawn)


@pytest.mark.parametrize(
    "missing, says",
    [
        (wa.IMAGE, "docker build -t"),
        (
            wa.SITES["reddit"].image,
            "docker pull --platform linux/amd64 am1n3e/webarena-verified-reddit@",
        ),
        (
            "webarena_verified_map_tiles",
            "the map's Docker volumes (webarena_verified_map_tiles)",
        ),
        (None, "set GBENCH_WEBARENA_WIKIPEDIA_DIR"),
    ],
)
def test_a_missing_part_is_named_with_the_command_that_adds_it(
    docker, monkeypatch, tmp_path, missing, says
):
    docker(missing=[missing] if missing else [])
    monkeypatch.setenv("GBENCH_WEBARENA_WIKIPEDIA_DIR", str(tmp_path))
    if missing:
        (tmp_path / wa.WIKIPEDIA_FILE).touch()
    ok, reason = wa.check_webarena_verified_prerequisites()
    assert not ok and says in reason
    with pytest.raises(RuntimeError, match="webarena_verified"):
        _run()


def test_all_missing_sites_are_named_at_once(docker):
    docker(missing=[s.image for s in wa.SITES.values()])
    ok, reason = wa.check_webarena_verified_prerequisites()
    assert not ok and "GBENCH_WEBARENA_SITES" in reason
    assert reason.count("docker pull --platform linux/amd64") == 5
    assert reason.count("docker pull --platform linux/arm64") == 1
    assert "set GBENCH_WEBARENA_WIKIPEDIA_DIR" in reason


# ------------------------------------------------------------------------- #
# a run
# ------------------------------------------------------------------------- #
def test_a_run_scores_its_tasks_and_leaves_harness_errors_out(
    docker, monkeypatch
):
    monkeypatch.setenv(
        "GBENCH_WEBARENA_SITES", "shopping,shopping_admin,reddit"
    )
    fake = docker(
        [
            _row(0, 1.0),
            _row(1, 0.0),
            _row(2, 0.0, "step_limit"),
            _row(3, None, "error", "Page.goto: Timeout"),
            _row(4, 1.0),
        ]
    )
    r = _run(concurrency=64)
    assert (r["correct_answers"], r["scored_instances"]) == (2, 4)
    assert r["accuracy"] == 50.0 and r["status"] == "completed_with_errors"
    assert r["harness_error_ids"] == ["3"]
    assert r["category_accuracy"]["shopping_admin"]["accuracy"] == 50.0
    assert r["task_type_accuracy"]["mutate"] == {
        "correct": 1,
        "total": 3,
        "accuracy": 33.33,
    }
    assert r["hard_subset_accuracy"]["total"] == 1
    assert r["episode_ends"] == {"answered": 3, "error": 1, "step_limit": 1}
    assert r["leaderboard_comparable"] is False
    reasons = r["leaderboard_comparable_reason"]
    assert wa.OTHER_AGENTS in reasons and "subset: 5 of 812 tasks" in reasons
    assert "temperature" not in reasons
    assert fake.config["sites"] == {
        "shopping": "http://shopping.test",
        "shopping_admin": "http://shopping-admin.test/admin",
        "reddit": "http://reddit.test",
    }
    assert (fake.config["temperature"], fake.config["max_new_tokens"]) == (
        0.0,
        4096,
    )
    assert fake.config["jobs"] == wa.MAX_BROWSERS


def test_sites_and_agent_share_a_network_without_a_way_out(
    docker, monkeypatch
):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "gitlab,shopping_admin")
    seen = {}

    class Relay(wa.EndpointRelay):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)

        def stop(self):
            seen["stopped"] = True
            super().stop()

    monkeypatch.setattr(wa, "EndpointRelay", Relay)
    monkeypatch.setattr(
        wa.container_guard,
        "require_metadata_blocked",
        lambda suite, image, network, docs: seen.update(
            checked=network, before=len(fake.of("run", "-d"))
        ),
    )
    fake = docker([_row(0, 1.0), _row(1, 1.0)])
    _run()
    ((*_, network),) = fake.of("network", "create")
    assert (seen["checked"], seen["before"]) == (network, 0)
    assert seen["key"] == "a-real-key" and seen["stopped"]
    assert "--internal" in fake.of("network", "create")[0]
    started = fake.of("run", "-d")
    assert [c[-1] for c in started] == [
        wa.SITES["shopping_admin"].image,
        wa.SITES["gitlab"].image,
    ]
    agent = [c for c in fake.of("run", "--rm") if "--tasks" not in c]
    for cmd in started + agent + fake.of("network", "create"):
        assert "org.gbench.suite=webarena_verified" in cmd
    for cmd in started + agent:
        assert cmd[cmd.index("--network") + 1] == network
        assert cmd[cmd.index("--pull") + 1] == "never"
    assert (
        "WA_ENV_CTRL_EXTERNAL_SITE_URL=http://gitlab.test:8023" in started[1]
    )
    aliases = [c[c.index("--network-alias") + 1] for c in started]
    assert aliases == ["shopping-admin.test", "gitlab.test"]
    assert "a-real-key" not in json.dumps([fake.calls, fake.config])
    (removed,) = fake.of("rm")
    assert removed[4:] == [c[c.index("--name") + 1] for c in started]
    assert fake.of("network", "rm") == [["docker", "network", "rm", network]]


def test_a_site_that_does_not_start_leaves_nothing_behind(docker, monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "gitlab,shopping_admin")
    fake = docker()
    fake.broken = wa.SITES["gitlab"].image
    with pytest.raises(RuntimeError, match="starting the site gitlab failed"):
        _run()
    started = fake.of("run", "-d")
    (removed,) = fake.of("rm")
    assert removed[4:] == [c[c.index("--name") + 1] for c in started]
    assert len(started) == 2 and fake.of("network", "rm")


def test_a_network_with_a_way_out_starts_no_site(docker, monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")

    def reachable(*args):
        raise RuntimeError("the metadata server answers")

    monkeypatch.setattr(
        wa.container_guard, "require_metadata_blocked", reachable
    )
    fake = docker()
    with pytest.raises(RuntimeError, match="the metadata server answers"):
        _run()
    assert not fake.of("run", "-d")
    assert len(fake.of("network", "rm")) == 1


def test_a_task_without_a_result_is_a_harness_error(docker, monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "shopping,reddit")
    docker([_row(2, 1.0)])
    r = _run()
    assert (r["accuracy"], r["scoring_excluded"]) == (100.0, 2)
    assert r["status"] == "completed_with_errors"


def test_a_failed_launcher_is_no_zero_and_leaves_no_container(
    docker, monkeypatch
):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    fake = docker(code=1)
    with pytest.raises(RuntimeError, match="the site did not come up"):
        _run()
    site, agent = [c[c.index("--name") + 1] for c in fake.of("run")][-2:]
    assert [c[4:] for c in fake.of("rm")] == [[agent, site], [site]]
    assert fake.of("network", "rm")


@pytest.mark.parametrize("signals", [1, 2])
def test_an_interrupted_run_leaves_no_container(docker, monkeypatch, signals):
    """A second signal interrupts the removal of the agent. The network can't
    go before the agent does."""
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    fake = docker()
    fake.signals = signals
    with pytest.raises(KeyboardInterrupt):
        _run()
    site, agent = [c[c.index("--name") + 1] for c in fake.of("run")][-2:]
    assert [c[4:] for c in fake.of("rm")] == [[agent, site]] * signals + [
        [site]
    ]
    assert fake.calls[-1][1:3] == ["network", "rm"]


@pytest.mark.parametrize("code", [None, -9])
def test_a_stopped_run_ends_and_leaves_no_container(docker, monkeypatch, code):
    """--suite-timeout and SIGTERM leave the suite in its thread and tell it
    to stop. At the exit, the launcher may have been killed by then. The sites
    go with the agent: a SIGKILL may follow before the agent is gone."""
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    fake, sent, thread = docker(), [], threading.get_ident()

    def agent(text):
        sent.append(text)
        assert len(sent) < 5
        if len(sent) == 3:
            process_groups.request_stop(signal.SIGTERM, thread=thread)
            return code

    fake.agent = agent
    try:
        with pytest.raises(RuntimeError, match="was stopped"):
            _run()
    finally:
        process_groups.clear_stop(thread)
    assert json.loads(sent[0])["task_ids"] == [2] and sent[1:] == [None] * 2
    ((*_, site),) = [c[: c.index("--name") + 2] for c in fake.of("run", "-d")]
    agent = site.replace("-reddit", "-agent")
    assert [c[4:] for c in fake.of("rm")] == [[agent, site], [site]]
    assert fake.calls[-1][1:3] == ["network", "rm"]


def test_an_interrupted_metadata_check_leaves_no_network(
    docker, monkeypatch, caplog
):
    """Its container is on the network for a few seconds more."""
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")

    def check(*args):
        fake.attached = 2
        raise KeyboardInterrupt

    monkeypatch.setattr(wa.container_guard, "require_metadata_blocked", check)
    monkeypatch.setattr(wa.time, "sleep", lambda seconds: None)
    fake = docker()
    with pytest.raises(KeyboardInterrupt):
        _run()
    assert len(fake.of("network", "rm")) == 3
    assert "failed" not in caplog.text


@pytest.mark.parametrize("exits", [False, True])
def test_nothing_starts_after_a_stop_or_during_the_exit(
    docker, monkeypatch, exits
):
    """The hooks of the exit would not know of it."""
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    hooks = []
    monkeypatch.setattr(wa.atexit, "register", hooks.append)
    monkeypatch.setattr(wa.atexit, "unregister", hooks.remove)
    fake, thread = docker(), threading.get_ident()
    if exits:
        ended = threading.Thread()
        monkeypatch.setattr(wa.threading, "main_thread", lambda: ended)
    else:
        process_groups.request_stop(signal.SIGTERM, thread=thread)
    try:
        with pytest.raises(RuntimeError, match="was stopped"):
            _run()
    finally:
        process_groups.clear_stop(thread)
    assert not fake.of("run") and not fake.of("rm") and not hooks


def test_no_agent_starts_once_gbench_exits(docker, monkeypatch):
    class Cleanup(wa.Cleanup):
        def __init__(self, action):
            super().__init__(action)
            self()  # the exit calls it before the agent's start

    monkeypatch.setattr(wa, "Cleanup", Cleanup)
    fake = docker()
    with pytest.raises(RuntimeError, match="was stopped"):
        wa.launch("run-agent", "none")
    assert [c[1:] for c in fake.calls] == [["rm", "-f", "-v", "run-agent"]]


@pytest.mark.parametrize("broken", [None, wa.SITES["shopping"].image])
def test_no_other_site_starts_after_a_stop(docker, caplog, broken):
    """A signal to the process group can end the docker client too. That is
    no missing prerequisite."""
    fake, thread = docker(), threading.get_ident()
    fake.broken = broken
    fake.at_start = lambda: process_groups.request_stop(
        signal.SIGTERM, thread=thread
    )
    try:
        with pytest.raises(RuntimeError, match="was stopped"):
            with wa.RunningSites(["shopping", "reddit"], "run"):
                pass
    finally:
        process_groups.clear_stop(thread)
    assert [c[-1] for c in fake.of("run")] == [wa.SITES["shopping"].image]
    assert "INFRA REQUIRED" not in caplog.text
    assert fake.calls[-2][1:4] == ["rm", "-f", "-v"]
    assert fake.calls[-2][4] == "run-shopping"
    assert fake.calls[-1][1:] == ["network", "rm", "run-net"]


@pytest.mark.parametrize("agent", [False, True])
def test_the_exit_waits_for_a_container_that_starts(docker, monkeypatch, agent):
    """It would not find the container otherwise."""
    cleanups, threads, early = [], [], []

    class Cleanup(wa.Cleanup):
        def __init__(self, action):
            super().__init__(action)
            cleanups.append(self)

    def at_start():
        threads.append(threading.Thread(target=cleanups[-1]))  # the exit
        threads[0].start()
        threads[0].join(0.3)
        early.extend(fake.of("rm"))

    monkeypatch.setattr(wa, "Cleanup", Cleanup)
    fake = docker()
    fake.at_start = at_start
    with contextlib.suppress(RuntimeError):  # removed while it runs
        if agent:
            wa.launch("run-agent", "none", ["--tasks"])
        else:
            wa.RunningSites(["reddit"], "run").__enter__()
    threads[0].join()
    assert not early and len(fake.of("rm")) == 1


def test_no_site_starts_once_gbench_exits(docker, monkeypatch):
    """A suite in a thread may still be at its start then."""
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    cleanups = []

    class Cleanup(wa.Cleanup):
        def __init__(self, action):
            super().__init__(action)
            cleanups.append(self)

    monkeypatch.setattr(wa, "Cleanup", Cleanup)
    monkeypatch.setattr(
        wa.container_guard,
        "require_metadata_blocked",
        lambda *args: cleanups[-1](),  # what the exit calls
    )
    fake = docker()
    with pytest.raises(RuntimeError, match="was stopped"):
        _run()
    assert not fake.of("run", "-d")
    assert len(fake.of("network", "rm")) == 1


STOPPED = """
import signal, sys, threading, time
from gbench.runners import evals
from gbench.runners.eval_suites import webarena_verified as wa
from gbench.utils import process_groups

wa.container_guard.require_metadata_blocked = lambda *args: None


def suite():
    with wa.RunningSites(["reddit", "shopping"], "run") as running:
        wa.launch("run-agent", running.network, sites=running.started)


def stop(signum, frame):  # as the CLI's handler
    process_groups.request_stop(signum)
    open("stopped", "w").close()
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, stop)
seconds = float(sys.argv[1])
result = evals._run_with_timeout("webarena_verified", suite, {}, seconds, "m")
print(result["status"], flush=True)
for thread in threading.enumerate():
    if thread is not threading.main_thread():
        thread.join(20)
"""
DOCKER = """#!/bin/sh
echo "$@" >> log
case "$*" in
  *"$STOPPED_AT"*) kill $PPID; until [ -e stopped ]; do sleep 0.1; done;;
esac
case "$*" in *webarena_verified_run) exec sleep 60;; esac
"""


@pytest.mark.parametrize(
    "seconds, stopped_at, code",
    [
        (5, "by the clock", 0),
        (60, "webarena_verified_run", 128 + signal.SIGTERM),
        (60, "--name run-shopping", 128 + signal.SIGTERM),
    ],
)
def test_what_a_run_started_is_gone_when_gbench_exits(
    tmp_path, seconds, stopped_at, code
):
    """After --suite-timeout the other suites go on. After SIGTERM the process
    ends, and the thread with the suite ends with it. Until then it goes on:
    the last site may just have started."""
    (tmp_path / "docker").write_text(DOCKER)
    (tmp_path / "docker").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PYTHONPATH": str(ROOT),
        "STOPPED_AT": stopped_at,
    }
    proc = subprocess.run(
        [sys.executable, "-c", STOPPED, str(seconds)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert proc.returncode == code
    assert proc.stdout == ("" if code else "timeout\n")
    log = (tmp_path / "log").read_text()
    with_agent = stopped_at != "--name run-shopping"
    assert ("webarena_verified_run" in log) == with_agent
    assert [c for c in log.splitlines() if "rm" in c.split()[:2]] == [
        *["rm -f -v run-agent run-reddit run-shopping"] * with_agent,
        "rm -f -v run-reddit run-shopping",
        "network rm run-net",
    ]


@pytest.mark.parametrize(
    "other", [{"dataset_sha256": "0" * 64}, {"launcher": wa.LAUNCHER + 1}]
)
def test_an_image_of_another_version_does_not_run(docker, monkeypatch, other):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    fake = docker(listing=other)
    with pytest.raises(RuntimeError, match="another version of gBench"):
        _run()
    assert not fake.of("network", "create")


def test_a_shard_without_tasks_starts_nothing(docker, monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    monkeypatch.setenv("GBENCH_SHARD", "2/2")
    fake = docker()
    r = _run()
    assert r["empty_shard"] and r["accuracy"] is None
    assert not fake.of("network", "create")


def test_a_thinking_run_gets_its_own_budget(docker, monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    fake = docker([_row(2, 1.0)])
    r = _run(enable_thinking=True, max_output_tokens=20000)
    assert fake.config["max_new_tokens"] == 20000
    assert r["model_endpoint_relay"]["sets_body_fields"] == {
        "chat_template_kwargs": {"enable_thinking": True}
    }
    assert "at temperature 1.0" in r["leaderboard_comparable_reason"]


def test_the_map_does_not_share_its_databases(docker, monkeypatch, tmp_path):
    """Two database servers on the same files would damage them."""
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "map,wikipedia")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GBENCH_WEBARENA_WIKIPEDIA_DIR", "articles")
    (tmp_path / "articles").mkdir()
    (tmp_path / "articles" / wa.WIKIPEDIA_FILE).touch()
    fake = docker([_row(5, 1.0)])
    _run()
    wikipedia, site_map = fake.of("run", "-d")
    assert f"{tmp_path}/articles:/data:ro" in wikipedia
    assert "webarena_verified_map_tile_db:/data/database" in site_map
    fake = docker([_row(5, 1.0)])
    fake.in_use = "webarena_verified_map_website_db"
    with pytest.raises(RuntimeError, match="another container uses"):
        _run()
    assert len(fake.of("run", "-d")) == 1
    assert fake.of("rm", "-f", "-v")[0][4:] == [
        c for c in fake.of("run", "-d")[0] if c.endswith("-wikipedia")
    ]


def test_a_failed_cleanup_does_not_cost_the_result(docker, monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    fake = docker([_row(2, 1.0)])
    fake.hangs = ("rm", "inspect")
    assert _run()["accuracy"] == 100.0
    assert fake.of("network", "rm")


def test_an_episode_on_a_site_that_stopped_is_a_harness_error(
    docker, monkeypatch
):
    """Chromium then shows its error page, and BrowserGym ends the episode as
    if the agent had left the sites."""
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "shopping,reddit")
    rows = [_row(i, 0.0, "left_the_sites") for i in (2, 3)] + [_row(4, 1.0)]
    r = {}
    for stopped in ("-none", "-reddit"):
        docker(rows).stopped = stopped
        r[stopped] = _run()
    assert r["-none"]["accuracy"] == pytest.approx(33.33, abs=0.01)
    assert r["-none"]["status"] == "success"
    assert r["-reddit"]["accuracy"] == 50.0
    assert r["-reddit"]["harness_error_ids"] == ["2"]


def test_only_a_stopped_container_counts_as_a_stopped_site(docker):
    running = wa.RunningSites(["shopping", "reddit"], "run")
    docker().stopped = "-reddit"
    assert running.stopped() == ["reddit"]
    docker().hangs = ("inspect",)
    assert running.stopped() == []
    docker().daemon_fails = True
    assert running.stopped() == []


def test_a_window_without_room_for_a_page_is_reported(docker, monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    windows = iter([131072, 40000, 8192])
    monkeypatch.setattr(wa, "get_run_knob", lambda name: next(windows))
    fake = docker([_row(2, 1.0)])
    assert "tokens for a prompt" not in _run()["leaderboard_comparable_reason"]
    assert fake.config["window"] == 131072
    r = _run()
    assert r["prompt_tokens_limit"] == 40000 - 4096
    assert "35904 tokens for a prompt" in r["leaderboard_comparable_reason"]
    with pytest.raises(RuntimeError, match="4096 for a prompt"):
        _run()


def test_a_crash_of_the_evaluator_is_counted(docker, monkeypatch):
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    row = _row(2, 0.0)
    row["verdict"].update(status="error", error_msg="2+ items")
    docker([row])
    r = _run()
    assert (r["accuracy"], r["evaluator_errors"]) == (0.0, 1)
    assert r["sample_traces"][0]["evaluation_error"] == "2+ items"


def test_merged_shards_give_the_result_of_a_whole_run(docker, monkeypatch):
    monkeypatch.setenv(
        "GBENCH_WEBARENA_SITES", "shopping,shopping_admin,reddit"
    )
    counts = {}
    record = wa.EndpointRelay.record
    monkeypatch.setattr(
        wa.EndpointRelay, "record", lambda self: {**record(self), **counts}
    )
    rows = [
        _row(0, 1.0),
        _row(1, 0.0),
        _row(2, 0.0, "step_limit"),
        _row(3, None, "error", "Timeout"),
        _row(4, 1.0),
    ]
    results = {}
    for shard, relayed in (("1/2", 30), ("2/2", 12), (None, 42)):
        docker(rows)
        if shard:
            monkeypatch.setenv("GBENCH_SHARD", shard)
        else:
            monkeypatch.delenv("GBENCH_SHARD")
        counts = {
            "requests_relayed": relayed,
            "completion_replies": relayed,
            "replies_cut_off": relayed // 6,
            "upstream_errors": {"http_500": relayed // 6},
        }
        results[shard] = json.loads(json.dumps(_run()))
    whole = results.pop(None)
    merged = wa.merge_shards(list(results.values()))
    for field in whole:
        if field not in (
            "duration_s",
            "sample_traces",
            "model_endpoint_relay",
        ):
            assert merged.get(field) == whole[field], field
    relay = merged["model_endpoint_relay"]
    assert relay["requests_relayed"] == 42 and relay["replies_cut_off"] == 7
    assert relay["upstream_errors"] == {"http_500": 7}
    keys = [t["sample_key"] for t in merged["sample_traces"]]
    assert sorted(keys) == [f"task:{i}" for i in range(5)]


def test_only_a_limit_of_the_run_makes_cut_off_replies_a_reason(
    docker, monkeypatch
):
    """Without --thinking the limit is AgentLab's own."""
    monkeypatch.setenv("GBENCH_WEBARENA_SITES", "reddit")
    record = wa.EndpointRelay.record
    monkeypatch.setattr(
        wa.EndpointRelay,
        "record",
        lambda self: {**record(self), "replies_cut_off": 3},
    )
    for thinking in (False, True):
        docker([_row(2, 1.0)])
        r = _run(enable_thinking=thinking, max_output_tokens=20000)
        assert r["truncated_turns"] == 3
        reason = r["leaderboard_comparable_reason"]
        assert ("cut off" in reason) == thinking


# ------------------------------------------------------------------------- #
# the launcher in the image
# ------------------------------------------------------------------------- #
def test_the_order_through_a_task_that_does_not_run_stays():
    graph = {"a": [], "b": ["a"], "c": ["b"], "d": ["c", "a"]}
    assert launcher.reduced_graph(graph, {"a", "c", "d"}) == {
        "a": [],
        "c": ["a"],
        "d": ["a", "c"],
    }


def test_only_sites_that_run_are_warmed_up():
    sites_of = {
        "webarena_verified.23.410.2": ["reddit"],
        "webarena_verified.88.562.2": ["gitlab", "reddit"],
        "webarena_verified.1.2.2": ["reddit"],
    }
    assert launcher.warm_up_tasks(sites_of, ["reddit"]) == [
        "webarena_verified.23.410.2"
    ]


def test_a_site_is_up_once_it_answers_at_its_own_address():
    seen = []

    class Site(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            if len(seen) == 1:
                self.send_error(502)
            elif len(seen) == 2:  # still under the address it was built with
                self.send_response(302)
                self.send_header("Location", other)
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()

        def log_message(self, *args):
            pass

    servers = [
        http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
        for _ in range(2)
    ]
    url, other = (f"http://127.0.0.1:{s.server_port}/" for s in servers)
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        launcher.wait_for_site(url, seconds=20, pause=0)
        # 502, then the redirect and its target, then the site itself
        assert len(seen) == 4
        with pytest.raises(SystemExit, match="did not come up"):
            launcher.wait_for_site("http://127.0.0.1:1/", seconds=0, pause=0)
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def _episode(folder, summary=None, verdict=None):
    folder.mkdir()
    if summary is not None:
        (folder / "summary_info.json").write_text(json.dumps(summary))
    if verdict is not None:
        (folder / "verdict.json").write_text(json.dumps(verdict))
    return launcher.task_row(7, folder, max_steps=30)


def test_how_an_episode_ended_decides_its_score(tmp_path):
    done = {"err_msg": None, "n_steps": 4, "stats.cum_n_retry": 2}
    r = _episode(tmp_path / "a", done, {"score": 1.0})
    assert (r["score"], r["end"], r["stats"]) == (
        1.0,
        "answered",
        {"n_retry": 2},
    )
    r = _episode(tmp_path / "b", {**done, "n_steps": 30})
    assert (r["score"], r["end"]) == (0.0, "step_limit")
    r = _episode(tmp_path / "c", done)
    assert (r["score"], r["end"]) == (0.0, "no_action")
    r = _episode(tmp_path / "f", {**done, "terminated": True})
    assert (r["score"], r["end"]) == (0.0, "left_the_sites")
    r = _episode(
        tmp_path / "d", {**done, "err_msg": "Timeout"}, {"score": 1.0}
    )
    assert (r["score"], r["end"], r["error"]) == (None, "error", "Timeout")
    assert _episode(tmp_path / "e")["score"] is None


def test_the_steps_hold_the_action_and_the_error_after_it(tmp_path):
    infos = [
        types.SimpleNamespace(
            obs={"last_action_error": ""},
            action="click('9')",
            agent_info={"think": "a button"},
        ),
        types.SimpleNamespace(
            obs={"last_action_error": "no element 9"},
            action=None,
            agent_info={},
        ),
    ]
    for i, info in enumerate(infos):
        with gzip.open(tmp_path / f"step_{i}.pkl.gz", "wb") as f:
            pickle.dump(info, f)
    assert launcher.steps_of(tmp_path) == [
        {"think": "a button", "action": "click('9')", "error": "no element 9"}
    ]


def _event(url="/", cookies=(), postData=None, reply=None):
    """An event of a Playwright trace as webarena-verified holds it."""
    request = {"url": url, "cookies": list(cookies), "postData": postData}
    reply = {"status": 200, "headers": [], "cookies": [], **(reply or {})}
    return types.SimpleNamespace(data={"request": request, "response": reply})


@pytest.fixture
def read_trace(monkeypatch, tmp_path):
    """The launcher's read_trace on events that webarena-verified's reader
    returned, with the files that the trace has next to them."""

    def read(events, files=()):
        trace = types.SimpleNamespace(events=events)
        tracing = types.ModuleType("webarena_verified.types.tracing")
        tracing.NetworkTrace = types.SimpleNamespace(
            from_content=lambda path: trace
        )
        for name in ("webarena_verified", "webarena_verified.types"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, tracing.__name__, tracing)
        with zipfile.ZipFile(tmp_path / "trace.zip", "w") as z:
            for name, text in dict(files).items():
                z.writestr(f"resources/{name}", text)
        assert launcher.read_trace(tmp_path / "trace.zip") is trace
        return [e.data for e in events]

    return read


def test_the_scorer_gets_the_bodies_that_playwright_keeps_apart(read_trace):
    """A Playwright trace names a body's file, and webarena-verified reads
    only the text in the trace itself."""

    def body(kind, file, text=""):
        return {"mimeType": kind, "_sha1": file, "text": text}

    form = "application/x-www-form-urlencoded; charset=UTF-8"
    files = {"a.dat": "product=71337", "b.png": "pixels", "c.json": "{}"}
    files["d.dat"] = "--x a title"
    events = read_trace(
        [
            _event(postData=body(form, "a.dat")),
            _event(postData=body(form, "a.dat", "x=1")),
            _event(postData=body("multipart/form-data; boundary=x", "d.dat")),
            _event(reply={"content": body("image/png", "b.png")}),
            _event(reply={"content": body("application/json", "c.json")}),
            _event(reply={"content": body("application/json", "gone")}),
        ],
        files,
    )
    sent = [e["request"]["postData"]["text"] for e in events[:3]]
    assert sent == ["product=71337", "x=1", "--x a title"]
    replies = [e["response"]["content"]["text"] for e in events[3:]]
    assert replies == ["", "{}", ""]


def test_the_scorer_gets_the_cookies_that_a_redirect_sets(read_trace):
    """Playwright often writes the redirect before they arrive. The request
    that follows it has them."""

    def cookies(**values):
        return [{"name": k, "value": v} for k, v in values.items()]

    redirect = {"status": 302, "redirectURL": "/list"}
    header = {"name": "Set-Cookie", "value": "b=1"}
    events = read_trace(
        [
            _event("/add", cookies(id="7", old="1"), reply=redirect),
            _event("/new", reply={**redirect, "status": 201}),
            _event("/list", cookies(id="7", old="2", note="ok")),
            _event(
                "/add",
                reply={
                    **redirect,
                    "headers": [header],
                    "cookies": cookies(b="1"),
                },
            ),
            _event("/list", cookies(late="1")),
        ]
    )
    assert [e["response"]["cookies"] for e in events] == [
        cookies(old="2", note="ok"),
        [],
        [],
        cookies(b="1"),
        [],
    ]
    page = "http://shop.test/page"
    events = read_trace(
        [
            _event(page, reply={"status": 302, "redirectURL": "list?p=2"}),
            _event(page, reply={"status": 304, "redirectURL": ""}),
            _event("http://shop.test/list?p=2", cookies(note="ok")),
            _event(page, cookies(late="1")),
        ]
    )
    assert [e["response"]["cookies"] for e in events] == [
        cookies(note="ok"),
        [],
        [],
        [],
    ]


def test_the_reward_is_the_task_score_not_the_mean_of_the_evaluators(
    monkeypatch, tmp_path
):
    """One of two evaluators passes: half a point in BrowserGym, no point in
    webarena-verified."""

    class Result(types.SimpleNamespace):
        def model_dump(self, mode):
            return {"score": self.score, "status": "failure"}

    class Upstream:
        def __init__(self):
            self.evaluator = types.SimpleNamespace(
                evaluate_task=lambda context: Result(score=0.0)
            )

        def __call__(self, trajectory, config_file, page=None, client=None):
            if trajectory[-1].get("answer") is None:
                return 0.0
            self.evaluator.evaluate_task(context=None)
            return 0.5

    package = types.ModuleType("browsergym.webarena_verified")
    package.evaluators = types.SimpleNamespace(
        WebArenaVerifiedEvaluator=Upstream
    )
    package.task = types.SimpleNamespace(WebArenaVerifiedEvaluator=Upstream)
    monkeypatch.setitem(
        sys.modules, "browsergym", types.ModuleType("browsergym")
    )
    monkeypatch.setitem(sys.modules, "browsergym.webarena_verified", package)
    launcher.keep_task_score(tmp_path)
    reader = package.evaluators.NetworkTrace.from_content
    assert reader is launcher.read_trace
    evaluator = package.task.WebArenaVerifiedEvaluator()
    assert evaluator([{}, {}], "c.json") == 0.0
    assert not (tmp_path / "verdict.json").exists()
    assert evaluator([{}, {"answer": "42"}], "c.json") == 0.0
    verdict = json.loads((tmp_path / "verdict.json").read_text())
    assert verdict == {"score": 0.0, "status": "failure", "answer": "42"}


@pytest.fixture
def upstream(monkeypatch):
    """Stand-ins for the parts of BrowserGym and AgentLab that run() uses.
    `outcomes` has the result of each task in each round."""
    calls = types.SimpleNamespace(rounds=[], outcomes={}, warmed=[], sites=[])
    names = ["webarena_verified.23.410.2"] + [
        f"webarena_verified.1.{i}.2" for i in range(1, 5)
    ]
    metadata = [
        {"task_name": n, "task_id": n.split(".")[2], "sites": "reddit"}
        for n in names
    ]

    class Benchmark:
        env_args_list = [
            types.SimpleNamespace(task_name=n, max_steps=30) for n in names
        ]
        task_metadata = types.SimpleNamespace(to_dict=lambda kind: metadata)

        def dependency_graph_over_tasks(self):
            return {n: names[:i][-1:] for i, n in enumerate(names)}

    class Agent(types.SimpleNamespace):
        def set_benchmark(self, benchmark, demo_mode):
            assert not demo_mode

    class Episode(types.SimpleNamespace):
        is_dummy, before = False, ()

    def add_dependencies(episodes, graph):
        for e in episodes:
            e.before = graph[e.env_args.task_name]
        calls.agent = episodes[0].agent_args
        return episodes

    def run_experiments(
        jobs, episodes, out, parallel_backend, avg_step_timeout
    ):
        # Only with "ray" is each episode in a process that may end.
        assert (jobs, parallel_backend, avg_step_timeout) == (2, "ray", 600)
        todo = [e for e in episodes if not e.is_dummy]
        calls.rounds.append([e.env_args.task_name for e in todo])
        calls.before = {e.env_args.task_name: e.before for e in episodes}
        for e in todo:
            e.exp_dir = out / e.env_args.task_name
            e.exp_dir.mkdir(exist_ok=True)
            task_id = int(e.env_args.task_name.split(".")[2])
            left = calls.outcomes.get(task_id, [])
            e.error = left.pop(0) if left else None
            if e.error == "cancelled":
                e.status = "incomplete"
                continue
            e.status = "error" if e.error else "done"
            summary = {"err_msg": e.error, "n_steps": 1}
            (e.exp_dir / "summary_info.json").write_text(json.dumps(summary))
            if not e.error:
                (e.exp_dir / "verdict.json").write_text('{"score": 1.0}')

    def find_incomplete(out, include_errors):
        for e in calls.episodes:
            e.is_dummy = not (include_errors and e.error)
        return calls.episodes

    def episode(**kwargs):
        calls.episodes.append(Episode(**kwargs))
        return calls.episodes[-1]

    calls.episodes, calls.episode = [], episode
    parts = {
        "bgym": {"DEFAULT_BENCHMARKS": {"webarena_verified": Benchmark}},
        "browsergym": {},
        "browsergym.webarena_verified": {},
        "browsergym.experiments": {},
        "browsergym.experiments.benchmark": {},
        "browsergym.experiments.benchmark.utils": {
            "massage_tasks": calls.warmed.append
        },
        "agentlab": {},
        "agentlab.agents": {},
        "agentlab.agents.generic_agent": {},
        "agentlab.agents.generic_agent.agent_configs": {
            "FLAGS_GPT_4o": types.SimpleNamespace(max_prompt_tokens=40000)
        },
        "agentlab.agents.generic_agent.generic_agent": {
            "GenericAgentArgs": Agent
        },
        "agentlab.experiments": {},
        "agentlab.experiments.exp_utils": {
            "add_dependencies": add_dependencies
        },
        "agentlab.experiments.launch_exp": {
            "find_incomplete": find_incomplete,
            "non_dummy_count": lambda es: sum(not e.is_dummy for e in es),
            "run_experiments": run_experiments,
        },
        "agentlab.llm": {},
        "agentlab.llm.chat_api": {
            "SelfHostedModelArgs": types.SimpleNamespace
        },
    }
    for name, attributes in parts.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(launcher, "wait_for_site", calls.sites.append)
    return calls


CONFIG = {
    "sites": {"reddit": "http://reddit.test"},
    "task_ids": [410, 1, 2, 4],
    "model": "m",
    "temperature": 0.0,
    "max_new_tokens": 4096,
    "window": 100000,
    "jobs": 2,
}


def test_the_launcher_reruns_harness_errors_in_upstreams_order(upstream):
    upstream.outcomes = {2: ["Timeout"]}
    r = launcher.run(CONFIG, upstream.episode)
    one, two, four = (f"webarena_verified.1.{i}.2" for i in (1, 2, 4))
    warm_up = "webarena_verified.23.410.2"
    assert upstream.rounds == [[warm_up, one, two, four], [two]]
    assert upstream.before == {
        warm_up: [],
        one: [warm_up],
        two: [one],
        four: [two],
    }
    assert upstream.warmed == [[warm_up], [warm_up]]
    assert upstream.sites == ["http://reddit.test"]
    assert r["rounds"] == 2
    assert [(t["task_id"], t["score"]) for t in r["tasks"]] == [
        (1, 1.0),
        (2, 1.0),
        (4, 1.0),
        (410, 1.0),
    ]
    model = upstream.agent.chat_model_args
    assert model.max_input_tokens == 100000 - 4096
    assert (model.temperature, model.max_new_tokens) == (0.0, 4096)
    assert upstream.agent.flags.max_prompt_tokens == 40000


@pytest.mark.parametrize(
    "failing, how, rounds",
    [((2,), "Timeout", 3), ((1, 2), "Timeout", 1), ((1, 2), "cancelled", 3)],
)
def test_the_launcher_stops_like_agentlab(upstream, failing, how, rounds):
    """After three rounds, or one in which more than 30% of them failed. An
    episode that did not run is no failure."""
    upstream.outcomes = {i: [how] * 9 for i in failing}
    r = launcher.run(CONFIG, upstream.episode)
    assert (r["rounds"], len(upstream.rounds)) == (rounds, rounds)
    assert {t["task_id"] for t in r["tasks"] if t["score"] is None} == set(
        failing
    )


def test_an_episode_reads_a_reply_without_content_as_empty(monkeypatch):
    """AgentLab asks again after an empty reply, but can't parse null."""
    ran, module = [], types.ModuleType
    chat_api, llm_utils = module("chat_api"), module("llm_utils")
    llm_utils.AIMessage = lambda content: {"content": content}
    openai = module("openai")
    openai._base_client = types.SimpleNamespace(DEFAULT_TIMEOUT=600)
    package = module("agentlab.llm")
    package.chat_api, package.llm_utils = chat_api, llm_utils
    monkeypatch.setitem(sys.modules, "agentlab", module("agentlab"))
    monkeypatch.setitem(sys.modules, "agentlab.llm", package)
    monkeypatch.setitem(sys.modules, "openai", openai)
    monkeypatch.setattr(launcher, "keep_task_score", ran.append)
    monkeypatch.setattr(launcher, "model_error", lambda: "")
    limits = []
    monkeypatch.setattr(
        launcher, "limit_browser_calls", lambda: limits.append(1)
    )

    class Upstream:
        exp_dir = "folder"

        def run(self):
            ran.append(chat_api.AIMessage(None))
            ran.append(chat_api.AIMessage("click"))

    episode = type("Episode", (Upstream,), {})()
    monkeypatch.setattr(launcher, "super", lambda: Upstream(), raising=False)
    launcher.Episode.run(episode)
    folder = pathlib.Path("folder")
    assert ran == [folder, {"content": ""}, {"content": "click"}]
    assert limits == [1]
    assert openai._base_client.DEFAULT_TIMEOUT == 6000


HANG = """
import sys, time, types
sys.path.insert(0, sys.argv[1])
import webarena_verified_run as launcher


class BrowserEnv:
    def step(self, seconds):
        time.sleep(seconds)
        return seconds

    reset = close = step


env = types.ModuleType("browsergym.core.env")
env.BrowserEnv = BrowserEnv
for name in ("browsergym", "browsergym.core"):
    sys.modules[name] = types.ModuleType(name)
sys.modules[env.__name__] = env
launcher.BROWSER_TIMEOUT_S = 0.3
launcher.limit_browser_calls()
once = BrowserEnv.step
launcher.limit_browser_calls()
assert BrowserEnv.step is once
assert BrowserEnv().step(0) == 0
time.sleep(0.6)
print("a call that ended has no limit", flush=True)
getattr(BrowserEnv(), sys.argv[2])(60)
"""


@pytest.mark.parametrize("call", ["reset", "step", "close"])
def test_a_process_whose_browser_hangs_ends(call):
    """Ray starts its episode again. Nothing else would end the call."""
    folder = pathlib.Path(launcher.__file__).parent
    proc = subprocess.run(
        [sys.executable, "-c", HANG, str(folder), call],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.stdout == "a call that ended has no limit\n"
    assert (proc.returncode, proc.stderr) == (1, "")


def test_the_launcher_itself_does_not_end_with_a_hung_browser(monkeypatch):
    class BrowserEnv:
        def reset(self):
            pass

        step = close = reset

    env = types.ModuleType("browsergym.core.env")
    env.BrowserEnv = BrowserEnv
    for name in ("browsergym", "browsergym.core"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, env.__name__, env)
    monkeypatch.setenv(launcher.LAUNCHER_PID, str(os.getpid()))
    launcher.limit_browser_calls()
    assert not hasattr(BrowserEnv.step, "__wrapped__")
    monkeypatch.setenv(launcher.LAUNCHER_PID, str(os.getppid()))
    launcher.limit_browser_calls()
    assert hasattr(BrowserEnv.step, "__wrapped__")


MAIN = """
import os, sys
sys.path.insert(0, sys.argv[1])
import webarena_verified_run as launcher
launcher.benchmark_tasks = dict
launcher.run = lambda config, episode: print("a print of AgentLab") or {
    "own": os.environ[launcher.LAUNCHER_PID] == str(os.getpid()),
    "site": os.environ["WA_REDDIT"],
}
launcher.main([])
"""


def test_the_launcher_notes_its_process_for_the_workers():
    folder = pathlib.Path(launcher.__file__).parent
    proc = subprocess.run(
        [sys.executable, "-c", MAIN, str(folder)],
        input=json.dumps({**CONFIG, "base_url": "http://x/v1"}),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(proc.stdout) == {
        "own": True,
        "site": "http://reddit.test",
    }


@pytest.mark.parametrize(
    "left_behind, saved",
    [
        ([], (False, "the browser hung, or the episode's process died")),
        (["verdict.json"], (True, None)),
        (["verdict.json", "summary_info.json"], None),
    ],
)
def test_an_episode_whose_process_died_is_settled(
    tmp_path, monkeypatch, left_behind, saved
):
    """Its answer may have changed the site, so a second attempt in the same
    round could turn a right answer into a wrong one."""
    loop = types.ModuleType("agentlab.experiments.loop")
    loop.StepInfo = dict
    monkeypatch.setitem(sys.modules, loop.__name__, loop)
    for name in ("agentlab", "agentlab.experiments"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name in ["experiment.log", *left_behind]:
        (tmp_path / name).touch()
    (tmp_path / "step_0.pkl.gz").write_bytes(
        gzip.compress(pickle.dumps("the first step"))
    )
    episode, calls = launcher.Episode(), []
    episode.exp_dir = str(tmp_path)
    episode.save_summary_info = lambda *args: calls.append(args)
    episode.run()
    if saved is None:
        assert calls == []
    else:
        terminated, error = saved
        steps = ["the first step", {"step": 1, "terminated": terminated}]
        assert calls == [(steps, tmp_path, error, "")]


def test_an_episode_fails_at_once_without_a_model_server(monkeypatch):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_response(self.server.status)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("VLLM_API_URL", url)
    errors = []
    for server.status in (200, 404, 502):
        errors.append(launcher.model_error())
    server.shutdown()
    server.server_close()
    assert errors == ["", "", "the model server answers with status 502"]
    saved = []
    episode = types.SimpleNamespace(
        exp_dir="folder", save_summary_info=lambda *a: saved.append(a)
    )
    launcher.Episode.run(episode)
    ((steps, folder, error, trace),) = saved
    assert (steps, folder, trace) == ([], pathlib.Path("folder"), "")
    assert error.startswith("the model server does not answer")


def test_the_image_and_the_suite_name_the_same_versions():
    dockerfile = (
        ROOT / "gbench/docker/webarena_verified.Dockerfile"
    ).read_text()
    pins = (
        ROOT / "gbench/docker/webarena_verified.constraints.txt"
    ).read_text()
    for pin in ("webarena-verified==1.2.3", "agentlab==0.4.2"):
        assert pin in dockerfile and f"\n{pin}\n" in pins
    assert launcher.LAUNCHER == wa.LAUNCHER
    assert wa.IMAGE.endswith(":1.2.3")
    assert "AgentLab 0.4.2" in wa.SAMPLING.reference
    assert base.RENAMED_SUITES["lmarena_web_agent"] == wa.EVAL
