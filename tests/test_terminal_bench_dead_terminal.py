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
"""A terminal_bench trial whose terminal died by itself is not the model's 0.

Harbor's agent loop returns in silence when the task container's tmux session is gone, and the
verifier then scores the unfinished work. The patch raises instead when nothing the model did
explains it, and terminal_bench reads that as a harness error.
"""

import asyncio
import json
import os
import types

import pytest

import gbench.runners.eval_suites.terminus_salvage_patch as P
import gbench.runners.eval_suites.terminal_bench as TB

#: The container after its tmux server was killed: a zombie, a recording that never finished.
UP = ("gbench-up\nName:\tsleep\nState:\tS (sleeping)\nName:\ttmux: server\nState:\tZ (zombie)\n"
      "oom 0\noom_kill 0\nasciinema: recording asciicast to\n")


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    monkeypatch.setattr(P, "RECHECK_DELAYS_S", (0, 0, 0))


def _session(alive, *, container=UP, send_error=None):
    """A session of a fresh patched class: `alive` lists the answers of tmux has-session (the
    last one repeats), `container` what the task container prints (an exception: it is gone)."""
    answers = list(alive)

    class Session:
        def __init__(self):
            async def _exec(command, user=None):
                if isinstance(container, Exception):
                    raise container
                return types.SimpleNamespace(stdout=container, return_code=0)
            self.environment = types.SimpleNamespace(exec=_exec)
            self.sent = []

        async def is_session_alive(self):
            return answers.pop(0) if len(answers) > 1 else answers[0]

        async def send_keys(self, keys, block=False, min_timeout_sec=0.0):
            self.sent.append(keys)
            if send_error:
                raise send_error
    assert P.install_terminal_check(Session) is True
    return Session()


def _type(session, *texts):
    for text in texts:
        asyncio.run(session.send_keys(text, min_timeout_sec=0.1))


def test_a_terminal_that_died_by_itself_raises():
    s = _session([False])
    _type(s, "sleep 60; tail -3 /tmp/rstan_install.log\n", "Rscript -e 'install.packages(\"x\")'\n")
    with pytest.raises(P.AgentTerminalDiedError):
        asyncio.run(s.is_session_alive())
    assert len(s.sent) == 2                                # the keys still reach Harbor


def test_one_failed_look_is_not_a_dead_terminal():
    assert asyncio.run(_session([False, False, True]).is_session_alive()) is True
    assert asyncio.run(_session([True]).is_session_alive()) is True


KILLS = ["kill -9 -1\n", "pkill -f server\n", "tmux kill-server\n", "sudo reboot\n", "kill %1\n",
         "cat > stop.py <<'X'\nimport os, signal\nos.kill(1, signal.SIGTERM)\nX\n"]
SHELL_ENDS = ["exit\n", "cd /app && exit 0\n", "make || exit 1\n", "C-d", "\x04", "set -e\n",
              "set -euo pipefail\n", "set -u -e\n", "set -o pipefail -o errexit\n",
              "exec python3 app.py\n", "eval 'exit 1'\n", "builtin exit\n", ". ./env.sh\n",
              "source setup.sh\n", "case $x in a) exit 1;; esac\n"]
ORDINARY = ["python3 -c 'import sys; sys.exit(1)'\n", "echo how to exit vim\n", "cat skill.md\n",
            "grep -nE 'non-zero|exit status' a.log | head\n", "ls -la . ; cat a.log\n",
            "find . -name '*.py' -exec wc -l {} +\n", "git reset --hard\n", ""]


@pytest.mark.parametrize("typed", KILLS)
def test_a_typed_kill_stays_as_in_harbor(typed):
    s = _session([False])
    _type(s, typed, "ls\n")
    assert asyncio.run(s.is_session_alive()) is False


@pytest.mark.parametrize("container", [
    UP + "asciinema: recording finished\n",                              # the shell ended
    UP.replace("Z (zombie)", "S (sleeping)"),                            # tmux lost its socket
    UP.replace("oom_kill 0", "oom_kill 1"), "", RuntimeError("container is not running")])
def test_what_the_container_shows_can_keep_the_trial_the_models(container):
    s = _session([False], container=container)
    _type(s, "make -j\n")
    assert asyncio.run(s.is_session_alive()) is False


@pytest.mark.parametrize("typed", SHELL_ENDS)
def test_the_recording_decides_whether_the_shell_ended(typed):
    s = _session([False])                       # recorded, and the shell did not end by itself
    _type(s, typed)
    with pytest.raises(P.AgentTerminalDiedError):
        asyncio.run(s.is_session_alive())
    s = _session([False], container=UP.replace("asciinema: recording asciicast to\n", ""))
    _type(s, typed)                             # no recording: what was typed decides
    assert asyncio.run(s.is_session_alive()) is False


@pytest.mark.parametrize("typed", ORDINARY)
def test_ordinary_commands_explain_nothing(typed):
    assert P._typed(P._KILLS, [typed]) is None and P._typed(P._ENDS_SHELL, [typed]) is None


def test_keys_that_cannot_reach_a_dead_terminal_raise_too():
    gone = RuntimeError("failed to send non-blocking keys: no server running")
    s = _session([False], send_error=gone)
    with pytest.raises(P.AgentTerminalDiedError) as e:
        _type(s, "ls\n")
    assert e.value.__cause__ is gone
    for alive, typed in (([True], "ls\n"), ([False], "kill -9 -1\n")):
        with pytest.raises(RuntimeError) as e:
            _type(_session(alive, send_error=gone), typed)
        assert e.value is gone                             # Harbor's own error, unchanged


def test_installing_twice_or_on_an_unknown_class_is_harmless():
    session = type(_session([True]))
    before = session.is_session_alive
    assert P.install_terminal_check(session) is True and session.is_session_alive is before
    assert P.install_terminal_check(type("Other", (), {})) is False
    assert "_m.install_terminal_check()" in P._bootstrap_source("/x.py")


def _died(**extra):
    return {"exception_info": {"exception_type": "AgentTerminalDiedError",
                               "exception_message": "the agent's tmux session died"},
            "agent_execution": {"started_at": "t0"}, "verifier": {"started_at": "t1"}, **extra}


def test_the_verdict_of_a_dead_terminal():
    for reward in (None, 0.0, 1.0):                        # leaving out only the 0s would inflate
        why, note = TB.trial_exception_verdict(_died(), reward)
        assert why.startswith("AgentTerminalDiedError") and note is None


def _run(monkeypatch, trials):
    monkeypatch.setattr(TB, "check_terminal_bench_prerequisites", lambda: (True, ""))
    monkeypatch.setattr(TB, "require_task_metadata_blocked", lambda task_names=None: None)
    monkeypatch.setattr(TB, "prepare_task_images",
                        lambda task_names=None: ({"cached": 0}, {"present": 0}))
    monkeypatch.setattr(TB, "FULL_TASK_COUNT", len(trials))
    monkeypatch.setattr(TB, "TERMINAL_BENCH_TRIALS", 1)

    class _Proc:
        returncode = 0
        stdout = iter(())
        poll = wait = lambda self: 0

    def _popen(cmd, **kw):
        jobs = cmd[cmd.index("--jobs-dir") + 1]
        for name, reward, extra, log in trials:
            trial = os.path.join(jobs, "job", name)
            os.makedirs(trial)
            with open(os.path.join(trial, "trial.log"), "w") as f:
                f.write(log)
            with open(os.path.join(trial, "result.json"), "w") as f:
                json.dump({"trial_name": name, "agent_execution": {"started_at": "t0"},
                           "verifier": {"started_at": "t1"},
                           "verifier_result": {"rewards": {"reward": reward}}, **extra}, f)
        return _Proc()
    monkeypatch.setattr(TB.subprocess, "Popen", _popen)
    return TB.run_terminal_bench("m", "http://h:1/v1", 1)


def test_a_run_leaves_a_dead_terminal_out_and_names_one_the_model_ended(monkeypatch):
    ended = TB.TERMINAL_ENDED_LOG + "\n"
    res = _run(monkeypatch, [("t-pass", 1.0, {}, ""), ("t-died", 0.0, _died(), ""),
                             ("t-exit", 0.0, {}, ended), ("t-pass-exit", 1.0, {}, ended),
                             ("t-died-pass", 1.0, _died(), "")])
    assert res["total_questions"] == 3 and res["correct_answers"] == 2
    assert res["harness_errors"] == {"exception": 2}
    assert res["harness_error_trials"] == ["t-died", "t-died-pass"]
    assert res["status"] == "completed_with_errors"
    assert res["terminals_ended_as_model_outcome"] == 1
    assert "terminal ended" in res["status_reason"]
    by = {t["trial_name"]: t for t in res["sample_traces"]}
    assert "terminal_note" in by["t-exit"] and "terminal_note" not in by["t-pass-exit"]


def test_a_run_with_only_ended_terminals_keeps_its_status_and_says_so(monkeypatch):
    res = _run(monkeypatch, [("t-exit", 0.0, {}, TB.TERMINAL_ENDED_LOG)])
    assert res["status"] == "success" and res["accuracy"] == 0.0
    assert "1 trial(s) stopped because the agent's terminal ended" in res["status_reason"]
    merged = TB.merge_harbor_shards([dict(res, shard="1/2"), dict(res, shard="2/2")])
    assert merged["terminals_ended_as_model_outcome"] == 2
    assert "2 trial(s) stopped because the agent's terminal ended" in merged["status_reason"]
