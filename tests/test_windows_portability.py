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

"""Cross-platform and Windows client-orchestration portability regressions (#55, #56, #57)."""

from __future__ import annotations

import os
import select
import shutil
import socket
import subprocess
import sys
import types
from pathlib import Path

import pytest

from gbench.runners import quality as quality_mod
from gbench.runners.eval_suites.swebench_common import _ClientWatch
from gbench.utils import calibrate, dependency_checks, endpoint_lock, proc_compat


def test_quality_file_lock_works_without_fcntl(tmp_path, monkeypatch):
    monkeypatch.setattr(quality_mod, "fcntl", None)
    lock_path = tmp_path / "quality.lock"
    with quality_mod.FileLock(str(lock_path)):
        assert lock_path.exists()


def test_ram_gb_handles_missing_sysconf_and_windows_helper(monkeypatch):
    real_open = open

    def _no_proc_meminfo(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            raise FileNotFoundError(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _no_proc_meminfo)
    monkeypatch.setattr(calibrate.os, "name", "nt", raising=False)
    monkeypatch.setattr(calibrate, "_windows_ram_gb", lambda: (32.0, 24.5))
    total, avail = calibrate._ram_gb()
    assert (total, avail) == (32.0, 24.5)


def test_proc_compat_kwargs_and_pid_alive(monkeypatch):
    assert proc_compat.pid_alive(os.getpid()) is True
    assert proc_compat.pid_alive(0) is False
    assert proc_compat.pid_alive(-1) is False
    assert endpoint_lock._alive(os.getpid()) is True

    monkeypatch.setattr(proc_compat.os, "name", "nt", raising=False)
    kw = proc_compat.new_process_group_kwargs()
    assert "creationflags" in kw
    assert "start_new_session" not in kw

    monkeypatch.setattr(proc_compat.os, "name", "posix", raising=False)
    assert proc_compat.new_process_group_kwargs() == {"start_new_session": True}


def test_terminate_process_group_falls_back_to_taskkill_on_windows(monkeypatch):
    calls: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(proc_compat.os, "name", "nt", raising=False)
    monkeypatch.delattr(proc_compat.os, "killpg", raising=False)
    monkeypatch.setattr(proc_compat.subprocess, "run", _fake_run)

    proc_compat.terminate_process_group(4321, force=False)
    proc_compat.terminate_process_group(4321, force=True)
    assert calls == [
        ["taskkill", "/T", "/PID", "4321"],
        ["taskkill", "/F", "/T", "/PID", "4321"],
    ]


def test_client_watch_falls_back_when_select_poll_missing(monkeypatch):
    monkeypatch.delattr(select, "poll", raising=False)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    cli = socket.create_connection(srv.getsockname())
    conn, _ = srv.accept()
    try:
        watch = _ClientWatch(conn)
        watch.POLL_S = 0.05
        assert watch._client_left() is None
        cli.close()
        assert watch._client_left() is True
    finally:
        conn.close()
        cli.close()
        srv.close()


def test_windows_imports_and_web_app_bootstrap(tmp_path):
    """Core client-orchestration modules import and create_app starts cleanly on every OS."""
    from fastapi.testclient import TestClient

    from gbench.runners.eval_suites import cimemories  # noqa: F401
    from gbench.web.app import create_app

    app = create_app(results_dir=tmp_path, auth_token="portability-test-token")
    with TestClient(app, base_url="http://127.0.0.1:8080") as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        hw = client.get(
            "/api/hardware",
            headers={"Authorization": "Bearer portability-test-token"},
        )
        assert hw.status_code == 200
        assert "hardware" in hw.json()


def test_log_manager_windows_msvcrt_lock_cycle(tmp_path, monkeypatch):
    """Simulated Windows msvcrt byte-range lock takes, detects contention, and releases."""
    from types import SimpleNamespace

    from gbench.utils import log_manager

    held: set[str] = set()

    def _fake_locking(fd, mode, nbytes):
        assert nbytes == 1
        key = str((tmp_path / "run" / log_manager.RUN_LOCK_NAME).resolve())
        if mode == 2:  # LK_NBLCK
            if key in held:
                raise PermissionError("locked")
            held.add(key)
        elif mode == 0:  # LK_UNLCK
            held.discard(key)

    fake_msvcrt = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=_fake_locking)
    monkeypatch.setattr(log_manager, "fcntl", None)
    monkeypatch.setattr(log_manager, "msvcrt", fake_msvcrt)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    lock, err = log_manager.lock_run_dir(run_dir)
    assert lock is not None and err == ""
    assert log_manager.run_dir_in_use(run_dir).startswith("in use by pid ")
    lock2, err2 = log_manager.lock_run_dir(run_dir)
    assert lock2 is None and err2.startswith("in use by pid ")
    lock.release()
    assert log_manager.run_dir_in_use(run_dir) == ""


def test_endpoint_key_loopback_fast_path_skips_dns(monkeypatch):
    """Loopback URLs must resolve without calling getaddrinfo (avoids macOS .local mDNS stalls)."""
    def _no_dns(*_args, **_kwargs):
        raise AssertionError("socket.getaddrinfo must not be called for loopback URLs")

    monkeypatch.setattr(endpoint_lock.socket, "getaddrinfo", _no_dns)
    for url, expected in (
        ("http://127.0.0.1:18000/v1", "local:18000"),
        ("http://localhost:8000/v1", "local:8000"),
        ("http://0.0.0.0:8080/v1", "local:8080"),
        ("http://[::1]:9000/v1", "local:9000"),
    ):
        assert endpoint_lock.endpoint_key(url) == expected


def test_a_local_tokenizer_path_with_a_drive_letter_is_loaded(monkeypatch):
    """C:\\models\\m has a colon and no forward slash, like an Ollama tag. The stress
    and serving runners then refused to run: they could not load the tokenizer."""
    loaded = []

    def _get_tokenizer(path, trust_remote_code=False):
        loaded.append(path)
        return "tokenizer"

    vllm, tokenizers = types.ModuleType("vllm"), types.ModuleType("vllm.tokenizers")
    tokenizers.get_tokenizer = _get_tokenizer
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.tokenizers", tokenizers)
    local = "C:\\models\\gemma"
    monkeypatch.setattr(dependency_checks.os.path, "exists", lambda p: p == local)

    assert dependency_checks.safe_get_tokenizer(local) == "tokenizer"
    assert dependency_checks.safe_get_tokenizer("llama3:8b", custom_tokenizer=local) == "tokenizer"
    assert dependency_checks.safe_get_tokenizer("org/model") == "tokenizer"
    assert loaded == [local, local, "org/model"]
    for tag in ("llama3:8b", "library/llama3:8b", "gemma", "C:\\models\\missing", ""):
        assert dependency_checks.safe_get_tokenizer(tag) is None
    assert len(loaded) == 3


def test_text_files_are_checked_out_with_lf_on_every_platform():
    """Git for Windows defaults to core.autocrlf=true. CRLF breaks the shell scripts and every
    file whose bytes are pinned by a sha256 or a canonical_sync fingerprint."""
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists() or shutil.which("git") is None:
        pytest.skip("not a git checkout")
    paths = [
        "scripts/check_no_leaks.sh",
        "gbench/third_party/_json_repair_vendor/__init__.py",
        "gbench/runners/eval_suites/canonical_sync.py",
    ]
    out = subprocess.run(["git", "check-attr", "eol", "--", *paths], cwd=root,
                         capture_output=True, text=True, check=True).stdout
    assert out.splitlines() == [f"{p}: eol: lf" for p in paths]
