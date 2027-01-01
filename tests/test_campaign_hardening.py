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

"""Regression tests for OJBench COS kernel patch, OmniDocBench hardening, and --rescore-only."""

import argparse
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from gbench import cli
from gbench.core.models import ModelFormat
from gbench.runners.eval_suites import base
import gbench.runners.eval_suites.ojbench as OJ
import gbench.runners.eval_suites.omnidocbench as O
from gbench.utils.log_manager import LogManager
from gbench.utils.sample_journal import SCHEMA, SampleJournal

REPO = Path(__file__).resolve().parent.parent


def _load_patch_module():
    spec = importlib.util.spec_from_file_location(
        "ojbench_patch_dmoj_tracer", REPO / "docker" / "ojbench_patch_dmoj_tracer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ojbench_tracer_patch_handles_plus_kernel_suffix_and_is_idempotent(tmp_path):
    mod = _load_patch_module()
    tracer = tmp_path / "tracer.py"
    tracer.write_text("import os, sys\n" + mod.OLD, encoding="utf-8")

    mod.patch_file(str(tracer))
    patched = tracer.read_text(encoding="utf-8")
    assert "_gbench_re" in patched

    # Idempotent second call
    mod.patch_file(str(tracer))
    assert tracer.read_text(encoding="utf-8") == patched

    for release, expected in [
        ("6.6.110+", False),
        ("4.4.0+", True),
        ("7.3.3-1rodete1-amd64", False),
        ("4.8.0-generic", False),
    ]:
        ns = {}
        with mock.patch.object(os, "uname", return_value=types.SimpleNamespace(release=release)), \
                mock.patch.object(sys, "platform", "linux"):
            exec(compile(patched, str(tracer), "exec"), ns)
        assert ns["BAD_SECCOMP"] is expected, f"release={release}"


def test_ojbench_prereqs_checks_dmoj_tracer_import(monkeypatch, tmp_path):
    td = tmp_path / "testdata"
    (td / "NOI").mkdir(parents=True)
    (td / "ICPC").mkdir()
    monkeypatch.setenv("GBENCH_OJBENCH_TESTDATA", str(td))
    monkeypatch.setattr(OJ.shutil, "which", lambda _x: "/usr/bin/docker")

    def fake_run(cmd, **_kw):
        if "run" in cmd:
            return types.SimpleNamespace(
                returncode=1, stdout="", stderr="ValueError: invalid literal for int() with base 10: '110+'"
            )
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(OJ.subprocess, "run", fake_run)
    ok, msg = OJ.check_ojbench_prerequisites()
    assert not ok
    assert "dmoj.cptbox.tracer" in msg
    assert "110+" in msg


def test_omnidocbench_worker_timeout_and_memory_env_overrides(monkeypatch):
    monkeypatch.setenv("GBENCH_OMNIDOCBENCH_WORKERS", "4")
    assert O._default_workers(96) == 4
    monkeypatch.setenv("GBENCH_OMNIDOCBENCH_WORKERS", "0")
    with pytest.raises(ValueError, match=">= 1"):
        O._default_workers(96)
    monkeypatch.setenv("GBENCH_OMNIDOCBENCH_WORKERS", "abc")
    with pytest.raises(ValueError, match="positive integer"):
        O._default_workers(96)
    monkeypatch.delenv("GBENCH_OMNIDOCBENCH_WORKERS")

    monkeypatch.delenv("GBENCH_OMNIDOCBENCH_TIMEOUT_S", raising=False)
    assert O._scorer_timeout_s() == O._DEFAULT_TIMEOUT_S
    monkeypatch.setenv("GBENCH_OMNIDOCBENCH_TIMEOUT_S", "120")
    assert O._scorer_timeout_s() == 120.0
    monkeypatch.setenv("GBENCH_OMNIDOCBENCH_TIMEOUT_S", "0")
    assert O._scorer_timeout_s() is None
    monkeypatch.delenv("GBENCH_OMNIDOCBENCH_TIMEOUT_S")

    monkeypatch.setenv("GBENCH_OMNIDOCBENCH_MEMORY", "32g")
    cmd = O._build_command("img", "/w/gt.json", "/w/preds", "/w/out", 4)
    assert "--memory" in cmd and cmd[cmd.index("--memory") + 1] == "32g"
    monkeypatch.delenv("GBENCH_OMNIDOCBENCH_MEMORY")


def test_omnidocbench_timeout_reaps_container(monkeypatch, tmp_path):
    monkeypatch.setenv("GBENCH_OMNIDOCBENCH_TIMEOUT_S", "5")
    reaped = []

    def fake_run(cmd, **kw):
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        if cmd[:3] == ["docker", "rm", "-f"]:
            reaped.append(cmd[3])
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(O.subprocess, "run", fake_run)
    result = {"sample_traces": [
        {"response_text": "# hi", "gold_answer": json.dumps({"page_name": "p1.jpg"})}
    ]}
    anno = {"p1.jpg": {"page_info": {"image_path": "images/p1.jpg"}, "layout_dets": []}}
    with pytest.raises(RuntimeError, match="timed out after 5.0s"):
        O._score_pages_in(result, str(tmp_path), image="img", anno_by_name=anno, limit=1,
                          enable_thinking=False)
    assert len(reaped) == 1 and reaped[0].startswith("gbench-omnidocbench-")


def test_rescore_only_journal_copies_cross_host_and_blocks_endpoint(tmp_path):
    src_dir = tmp_path / "archive"
    src_dir.mkdir()
    src_journal = src_dir / ".journal_eval_hmmt_m_remote-endpoint.old123.jsonl"
    req = {"model_name": "org/m", "messages": [{"role": "user", "content": "1+1?"}],
           "extra_payload": {}, "max_output_tokens": 64, "temperature": 0.0, "thinking": False}
    digest = base.request_sha256(base.chat_payload(**req))
    reply = base.Reply(text="2", tool_calls=[], finish_reason="stop")
    src_journal.write_text(
        json.dumps({"schema": SCHEMA, "session": "old123",
                    "identity": {"host": "other-pod", "suite": "hmmt", "model": "org/m",
                                 "engine": "deadbeef"}}) + "\n"
        + json.dumps({"at": [0, 0, 0], "request": digest, "reply": reply._asdict()}) + "\n",
        encoding="utf-8",
    )

    dst_base = tmp_path / "rescore_out"
    lm = LogManager(str(dst_base))
    j = SampleJournal(
        lm, "eval_hmmt_m_remote-endpoint.json",
        {"host": "local-host", "suite": "hmmt", "model": "org/m", "engine": "cafebabe"},
        rescore_only=True,
    )
    j_bad = SampleJournal(
        lm, "eval_hmmt_m_remote-endpoint.json",
        {"host": "local-host", "suite": "hmmt", "model": "other/model"},
        rescore_only=True,
    )
    try:
        j.claim([src_dir])
        # Original journal preserved (copied, not moved)
        assert src_journal.exists()
        assert len(j._saved) == 1

        # Mismatched model rejected even in rescore_only
        assert "model" in j_bad._claim(src_journal)

        # Hit replays without hitting network
        got = asyncio.run(base._replay_or_send(j, (0, 0, 0), req, api_url="rescore-only://offline"))
        assert got.text == "2"

        # Miss fails fast without calling _send_single_request
        with mock.patch.object(base, "_send_single_request") as send_mock:
            with pytest.raises(RuntimeError, match="--rescore-only"):
                asyncio.run(base._replay_or_send(j, (0, 1, 0), req, api_url="rescore-only://offline"))
            send_mock.assert_not_called()
    finally:
        j.close()
        j_bad.close()


def test_omnidocbench_timeout_reaper_error_does_not_mask_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv("GBENCH_OMNIDOCBENCH_TIMEOUT_S", "5")

    def fake_run(cmd, **kw):
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        if cmd[:3] == ["docker", "rm", "-f"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=30)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(O.subprocess, "run", fake_run)
    result = {"sample_traces": [
        {"response_text": "# hi", "gold_answer": json.dumps({"page_name": "p1.jpg"})}
    ]}
    anno = {"p1.jpg": {"page_info": {"image_path": "images/p1.jpg"}, "layout_dets": []}}
    with pytest.raises(RuntimeError, match="timed out after 5.0s"):
        O._score_pages_in(result, str(tmp_path), image="img", anno_by_name=anno, limit=1,
                          enable_thinking=False)


def test_rescore_only_repairs_torn_tail_on_copy_of_read_only_journal(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    source = archive / ".journal_eval_hmmt_m_hf.old.jsonl"
    identity = {"suite": "hmmt", "model": "org/m"}
    header = {"schema": SCHEMA, "session": "old", "identity": identity}
    record = {"at": [0, 0, 0], "request": "req", "reply": {"text": "2"}}
    complete = (json.dumps(header) + "\n" + json.dumps(record) + "\n").encode()
    original = complete + b'{"at":'
    source.write_bytes(original)
    source.chmod(0o400)
    mode = source.stat().st_mode
    lm = LogManager(str(tmp_path / "out"))
    journal = SampleJournal(lm, "eval_hmmt_m_remote-endpoint.json", identity, rescore_only=True)
    try:
        journal.claim([archive])
        assert journal.take((0, 0, 0), "req") == record
        assert journal.path.read_bytes() == complete
        assert journal.path.stat().st_mode & 0o200  # also exercise this when run as root
        assert source.stat().st_mode == mode
        assert source.read_bytes() == original
    finally:
        journal.close()


def test_rescore_only_claims_local_hf_journal_and_ignores_mismatched_shards(tmp_path):
    src_dir = tmp_path / "archive"
    src_dir.mkdir()
    hf_journal = src_dir / ".journal_eval_hmmt_m_hf.old123.jsonl"
    shard_journal = src_dir / ".journal_eval_hmmt_m_hf.shard-1of2.newer999.jsonl"
    req = {"model_name": "org/m", "messages": [{"role": "user", "content": "1+1?"}],
           "extra_payload": {}, "max_output_tokens": 64, "temperature": 0.0, "thinking": False}
    digest = base.request_sha256(base.chat_payload(**req))
    reply = base.Reply(text="2", tool_calls=[], finish_reason="stop")
    payload = (
        json.dumps({"schema": SCHEMA, "session": "old123",
                    "identity": {"host": "gpu-box", "suite": "hmmt", "model": "org/m",
                                 "format": "hf"}}) + "\n"
        + json.dumps({"at": [0, 0, 0], "request": digest, "reply": reply._asdict()}) + "\n"
    )
    hf_journal.write_text(payload, encoding="utf-8")
    shard_journal.write_text(payload, encoding="utf-8")

    lm = LogManager(str(tmp_path / "rescore_out"))
    j = SampleJournal(
        lm, "eval_hmmt_m_remote-endpoint.json",
        {"host": "local-host", "suite": "hmmt", "model": "org/m", "format": "remote-endpoint"},
        rescore_only=True,
    )
    try:
        j.claim([src_dir])
        assert hf_journal.exists()
        assert len(j._saved) == 1
        assert j._saved[(0, 0, 0)]["reply"]["text"] == "2"
    finally:
        j.close()


def test_rescore_only_fails_fast_when_no_journal_is_found(tmp_path, monkeypatch):
    from gbench.core.config import BenchmarkConfig
    from gbench.core.models import ModelConfig
    from gbench.runners import evals as E

    from gbench.utils import endpoint as EP

    lm = LogManager(str(tmp_path / "empty_out"))
    cfg = BenchmarkConfig(
        evals=["hmmt"],
        rescore_only=True,
        max_model_len_explicit=8192,
    )
    cfg.log_manager = lm
    runner = E.EvalsBenchmarkRunner(cfg)
    model = ModelConfig(short_name="m", hf_model_id="org/m")

    with mock.patch.object(runner, "_run_single_eval") as run_mock, \
            mock.patch.object(EP, "list_served_models") as list_mock:
        out = runner.run(model, ModelFormat.REMOTE)

    run_mock.assert_not_called()
    list_mock.assert_not_called()
    assert len(out) == 1
    assert out[0]["status"] == "error"
    assert "--rescore-only: no saved reply journal found" in out[0]["error"]
    assert E._SERVER_MAX_LEN.get("rescore-only://offline") == 8192


def test_cli_rescore_only_uses_remote_format():
    ns = argparse.Namespace(remote_endpoint=None, rescore_only=True)
    assert cli.get_formats_from_args(ns) == [ModelFormat.REMOTE]
