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
"""Regression: code-exec suites must feed a large program/harness on STDIN (`python -`), not as a
`-c <script>` argument. LCB functional inputs (>100KB, embedded via {inp!r}/{args!r})
and the codeforces checker driver (embeds the input twice) exceeded Linux MAX_ARG_STRLEN (128KB),
raising OSError('Argument list too long') that `except Exception: return False` silently scored as a
wrong answer -> correct solutions marked failed (lcb 33%->67%, codeforces 67%->100%)."""

import inspect
import sys

import pytest

from gbench.runners.eval_suites import codeforces, lcb, sandbox
from gbench.runners.eval_suites.sandbox import run_sandboxed


@pytest.fixture
def _require_bwrap(monkeypatch):
    # conftest.py defaults GBENCH_SANDBOX=none; opt these tests into bwrap and
    # skip only when bubblewrap itself cannot execute on this host (macOS has
    # Seatbelt instead, and no single-argument limit to run into).
    monkeypatch.setenv("GBENCH_SANDBOX", "bwrap")
    sandbox.sandbox_available.cache_clear()
    sandbox._probe_bwrap.cache_clear()
    try:
        if sandbox._backend() != "bwrap" or not sandbox._probe_bwrap():
            pytest.skip("bubblewrap unavailable")
        yield
    finally:
        sandbox.sandbox_available.cache_clear()
        sandbox._probe_bwrap.cache_clear()


def test_large_program_runs_via_stdin(_require_bwrap):
    big = "print('OK')\n# padding: " + ("A" * 200000)   # ~200KB, well over MAX_ARG_STRLEN
    r = run_sandboxed([sys.executable, "-"], input=big, capture_output=True, text=True, timeout=15)
    assert r.returncode == 0 and (r.stdout or "").strip() == "OK"


def test_large_program_via_dash_c_would_have_failed(_require_bwrap):
    # Document the failure mode the fix avoids: the same script as a `-c` argument is rejected.
    big = "print('OK')\n# padding: " + ("A" * 200000)
    with pytest.raises(OSError):
        run_sandboxed([sys.executable, "-c", big], capture_output=True, text=True, timeout=15)


def test_lcb_does_not_pass_test_script_via_dash_c():
    src = inspect.getsource(lcb)
    assert '"-c", test_script' not in src, "lcb must feed test_script on stdin, not -c (E2BIG)"


def test_codeforces_checker_does_not_pass_script_via_dash_c():
    src = inspect.getsource(codeforces)
    assert '"-c", script' not in src, "codeforces checker must feed the driver on stdin, not -c (E2BIG)"


def test_bwrap_probe_timeout_is_not_cached_and_does_not_blame_apparmor(
    monkeypatch,
):
    import subprocess
    from types import SimpleNamespace

    monkeypatch.setenv("GBENCH_SANDBOX", "required")
    monkeypatch.setattr(sandbox.shutil, "which", lambda _n: "/usr/bin/bwrap")
    calls = []

    def _fake_run(cmd, **kwargs):
        calls.append(kwargs.get("timeout"))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 30))
        if len(calls) == 2:
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 30))
        return SimpleNamespace(returncode=0, stdout="1\n", stderr="")

    monkeypatch.setattr(sandbox.subprocess, "run", _fake_run)
    sandbox._probe_bwrap.cache_clear()
    sandbox.sandbox_available.cache_clear()
    try:
        assert sandbox._PROBE_TIMEOUT >= 30
        assert sandbox.sandbox_available() is False
        reason = sandbox.sandbox_skip_reason()
        assert reason is not None and "timed out" in reason
        assert "AppArmor" not in reason
        # Subsequent call retries and caches True once the probe succeeds.
        assert sandbox.sandbox_available() is True
        assert sandbox.sandbox_available() is True
        assert sandbox.sandbox_skip_reason() is None
        assert len(calls) == 3
    finally:
        sandbox._probe_bwrap.cache_clear()
        sandbox.sandbox_available.cache_clear()
