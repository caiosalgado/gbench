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

"""Contract tests for gbench.web.schemas and gbench.web.cli_contract."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from gbench.cli import create_parser
from gbench.core.config import CAMPAIGN_SLOS, GpuInfo
from gbench.runners.evals import (
    BUILTIN_PILLARS,
    NAMED_ONLY_SUITES,
    builtin_all_suites,
    eval_category_names,
)
from gbench.web.cli_contract import (
    _run_cli_probe,
    build_argv,
    discover_catalog,
    hardware_snapshot,
    planned_per_task_network_suites,
    validate_job_spec,
)
from gbench.web.schemas import JobSpec


def test_rejects_dash_prefixed_model_id():
    with pytest.raises(ValidationError):
        JobSpec(mode="performance", models=["--evil-flag"], num_gpus=1)


def test_rejects_extra_fields_including_eval_plugins_dir():
    with pytest.raises(ValidationError):
        JobSpec(
            mode="evals",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
            evals=["mmlu"],
            max_output_tokens=1024,
            eval_plugins_dir="/tmp/evil_plugins",
        )


def test_rejects_trust_remote_code_and_owned_vllm_serve_args():
    for bad in (
        "--trust-remote-code",
        "--trust_remote_code=true",
        "--trust-remote",
        "--trust-remote-c",
        "--trust_remote",
        "--no-trust-remote-code",
        "--no-trust-remote",
        "--port 9000",
        "--api-key secret",
        "--config /etc/passwd",
        "--max_model_len=8192",
    ):
        with pytest.raises(ValidationError):
            JobSpec(
                mode="performance",
                models=["google/gemma-4-E4B-it"],
                num_gpus=1,
                vllm_serve_args=bad,
            )


def test_rejects_user_overridable_results_dir():
    with pytest.raises(ValidationError):
        JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
            results_dir="/tmp/evil_results",
        )


def test_rejects_personal_conflicts_shard_conflicts_and_duplicate_gpus():
    for kwargs in (
        {"personal": True, "campaigns": ["chat-like"]},
        {"personal": True, "stress_test": True},
        {"personal": True, "throughput_only": True},
    ):
        with pytest.raises(ValidationError):
            JobSpec(
                mode="performance",
                models=["google/gemma-4-E4B-it"],
                num_gpus=1,
                **kwargs,
            )

    with pytest.raises(ValidationError):
        JobSpec(
            mode="evals",
            models=["gemma-4"],
            remote_endpoint="http://127.0.0.1:8000/v1",
            tokenizer="google/gemma-4-E4B-it",
            evals=["mmlu"],
            max_output_tokens=1024,
            shard="1/4",
            smoke=True,
        )

    with pytest.raises(ValidationError):
        JobSpec(
            mode="evals",
            models=["gemma-4"],
            remote_endpoint="http://127.0.0.1:8000/v1",
            tokenizer="google/gemma-4-E4B-it",
            evals=["mmlu"],
            max_output_tokens=1024,
            shard="1/4",
            parallel_suites=2,
        )

    with pytest.raises(ValidationError):
        JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=2,
            gpus=["0", "0"],
        )


def test_defaults_max_output_tokens_by_thinking_mode_on_evals():
    # Omitted max_output_tokens stays None on JobSpec (so build_argv matches
    # cliPreview.ts and lets gbench.cli resolve the mode default), while
    # validation still enforces the 16384/32768 defaults on generative suites.
    spec_no_think = JobSpec(
        mode="evals",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        evals=["gsm8k"],
        max_model_len=20000,
    )
    assert spec_no_think.max_output_tokens is None

    with pytest.raises(ValidationError, match="max_output_tokens"):
        JobSpec(
            mode="evals",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
            evals=["gsm8k"],
            eval_thinking=True,
            max_model_len=20000,
        )

    catalog = discover_catalog()
    assert catalog["default_max_output_tokens"] == {"no_thinking": 16384, "thinking": 32768}
    assert catalog["judge_cascade"]
    assert all(m.startswith("gemini-") for m in catalog["judge_cascade"])


def test_rejects_missing_num_gpus_on_local_runs():
    with pytest.raises(ValidationError):
        JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
        )


def test_rejects_missing_tokenizer_on_remote_runs():
    with pytest.raises(ValidationError):
        JobSpec(
            mode="performance",
            models=["my-model"],
            remote_endpoint="http://127.0.0.1:8000/v1",
        )


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://user:pass@127.0.0.1:8000/v1",
        "file:///etc/passwd",
        "ftp://127.0.0.1:21/v1",
    ],
)
def test_rejects_ssrf_remote_endpoints(endpoint):
    with pytest.raises(ValidationError):
        JobSpec(
            mode="performance",
            models=["my-model"],
            remote_endpoint=endpoint,
            tokenizer="google/gemma-4-E4B-it",
        )


def test_build_argv_performance_all_fields_parses():
    spec = JobSpec(
        mode="performance",
        models=["google/gemma-4-E4B-it"],
        num_gpus=2,
        tensor_parallel=2,
        gpus=["0", "1"],
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        vllm_serve_args="--dtype bfloat16",
        preset="quick",
        campaigns=["chat-like", "agentic"],
        text_only=True,
        serving_only=True,
        eval_thinking=True,
        batch_sizes=[1, 4],
        num_iterations=2,
        warmup_iterations=1,
        max_cv_percent=5.0,
        dataset="random",
        no_stress_test=True,
        tags=["env:test", "team:core"],
        skip_existing=True,
    )
    argv = build_argv(spec, results_dir_override="results")
    parsed = create_parser().parse_args(argv)
    assert parsed.models == ["google/gemma-4-E4B-it"]
    assert parsed.num_gpus == 2
    assert parsed.tensor_parallel == 2
    assert parsed.gpus == "0,1"
    assert parsed.preset == "quick"
    assert parsed.campaign == ["chat-like", "agentic"]
    assert parsed.text_only is True
    assert parsed.serving_only is True
    assert parsed.eval_thinking is True
    assert parsed.batch_sizes == [1, 4]
    assert parsed.no_stress_test is True
    assert parsed.skip_existing is True
    assert parsed.tags == ["env:test", "team:core"]
    assert validate_job_spec(spec) == []


def test_build_argv_performance_stress_and_lengths_parses():
    spec = JobSpec(
        mode="performance",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        multimodal_only=True,
        throughput_only=False,
        input_lengths=[512, 1024],
        output_lengths=[128, 256],
        stress_test=True,
        stress_threshold=2500,
        itl_slo_ms=100,
        stress_reps=3,
        stress_client_procs=4,
        stress_max_qps=200.0,
        stress_max_prompts=500,
        stress_min_samples=15,
        stress_certify="auto",
        stress_certify_budget=30.0,
    )
    argv = build_argv(spec)
    parsed = create_parser().parse_args(argv)
    assert parsed.multimodal_only is True
    assert parsed.input_lengths == [512, 1024]
    assert parsed.output_lengths == [128, 256]
    assert parsed.stress_test is True
    assert parsed.stress_threshold == 2500
    assert parsed.itl_slo_ms == 100
    assert parsed.stress_reps == 3
    assert parsed.stress_client_procs == 4
    assert parsed.stress_max_qps == 200.0
    assert parsed.stress_max_prompts == 500
    assert parsed.stress_min_samples == 15
    assert parsed.stress_certify == "auto"
    assert parsed.stress_certify_budget == 30.0
    assert validate_job_spec(spec) == []


def test_build_argv_evals_remote_and_local_parses():
    local_spec = JobSpec(
        mode="evals",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        tool_call_parser="gemma4",
        reasoning_parser="gemma4",
        evals=["bfcl", "mmlu"],
        evals_only=True,
        max_output_tokens=16384,
        eval_limit=10,
        eval_concurrency=4,
        sandboxes=2,
        eval_thinking=True,
        temperature=1.0,
        attempt_count=2,
    )
    argv = build_argv(local_spec)
    parsed = create_parser().parse_args(argv)
    assert parsed.evals == ["bfcl", "mmlu"]
    assert parsed.evals_only is True
    assert parsed.max_output_tokens == 16384
    assert parsed.eval_limit == 10
    assert parsed.eval_concurrency == 4
    assert parsed.sandboxes == 2
    assert parsed.eval_thinking is True
    assert parsed.temperature == 1.0
    assert parsed.attempt_count == 2
    assert validate_job_spec(local_spec) == []

    remote_spec = JobSpec(
        mode="evals",
        models=["gemma-4"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="google/gemma-4-E4B-it",
        served_model_id="gemma-4-it",
        tokenizer_trust_remote_code=False,
        evals=["bfcl"],
        evals_only=True,
        max_output_tokens=8192,
        parallel_suites=4,
        eval_categories="simple_python",
        smoke=True,
    )
    r_argv = build_argv(remote_spec)
    r_parsed = create_parser().parse_args(r_argv)
    assert r_parsed.remote_endpoint == "http://127.0.0.1:8000/v1"
    assert r_parsed.tokenizer == "google/gemma-4-E4B-it"
    assert r_parsed.served_model_id == "gemma-4-it"
    assert r_parsed.tokenizer_trust_remote_code is False
    assert r_parsed.parallel_suites == 4
    assert r_parsed.eval_categories == "simple_python"
    assert r_parsed.smoke is True
    assert validate_job_spec(remote_spec) == []


def test_tokenizer_trust_remote_code_disallowed_in_web_ui():
    with pytest.raises(ValidationError, match="tokenizer-trust-remote-code"):
        JobSpec(
            mode="evals",
            models=["gemma-4"],
            remote_endpoint="http://127.0.0.1:8000/v1",
            tokenizer="google/gemma-4-E4B-it",
            tokenizer_trust_remote_code=True,
            evals=["bfcl"],
        )

    with pytest.raises(ValidationError, match="tokenizer-trust-remote-code"):
        JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
            tokenizer_trust_remote_code=True,
        )

    unvalidated = JobSpec.model_construct(
        mode="evals",
        models=["gemma-4"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="google/gemma-4-E4B-it",
        tokenizer_trust_remote_code=True,
        evals=["bfcl"],
    )
    with pytest.raises(ValueError, match="tokenizer-trust-remote-code"):
        build_argv(unvalidated)


def test_build_argv_golden_and_quality_parses():
    golden_spec = JobSpec(
        mode="golden",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        tool_call_parser="gemma4",
        golden_only=True,
        golden_track="api_contract",
        golden_tasks=["code_canonical", "tool_call_minimal"],
    )
    g_argv = build_argv(golden_spec)
    assert "--golden-track=api_contract" in g_argv
    g_parsed = create_parser().parse_args(g_argv)
    assert g_parsed.golden_only is True
    assert g_parsed.golden_track == "api_contract"
    assert g_parsed.golden_tasks == ["code_canonical", "tool_call_minimal"]
    assert validate_job_spec(golden_spec) == []

    # Default golden_track='all' does not emit redundant --golden-track flag
    golden_default_spec = JobSpec(
        mode="golden",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        tool_call_parser="gemma4",
        golden_only=True,
    )
    assert all(
        not tok.startswith("--golden-track")
        for tok in build_argv(golden_default_spec)
    )
    assert validate_job_spec(golden_default_spec) == []

    # Local golden run with a non-tool api_contract task skips parser check
    golden_no_tool_spec = JobSpec(
        mode="golden",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        golden_only=True,
        golden_track="api_contract",
        golden_tasks=["bad_input_invalid_params"],
    )
    assert validate_job_spec(golden_no_tool_spec) == []

    # Catalog includes all 49 tasks with track metadata
    catalog = discover_catalog()
    assert len(catalog["golden_tasks"]) == 49
    tracks = {t["track"] for t in catalog["golden_tasks"]}
    assert tracks == {"capability", "api_contract"}

    quality_spec = JobSpec(
        mode="quality",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        tool_call_parser="gemma4",
        reasoning_parser="gemma4",
        eval_thinking=True,
        quality_only=True,
        scenarios=["memory-recall"],
        gemmaclaw_commit="main",
    )
    q_parsed = create_parser().parse_args(build_argv(quality_spec))
    assert q_parsed.quality_only is True
    assert q_parsed.eval_thinking is True
    assert q_parsed.scenarios == ["memory-recall"]
    assert q_parsed.gemmaclaw_commit == "main"
    assert validate_job_spec(quality_spec) == []


def test_planned_per_task_network_suites_defaults_and_aliases(monkeypatch):
    default_eval_spec = JobSpec(
        mode="evals",
        models=["gemma-4"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="google/gemma-4-E4B-it",
        evals=[],
        evals_only=False,
        max_output_tokens=1024,
    )
    net_suites = planned_per_task_network_suites(default_eval_spec)
    assert "terminal_bench" in net_suites
    assert "swe_bench_pro" in net_suites

    monkeypatch.setattr(
        "gbench.web.cli_contract.resolve_suite_name",
        lambda n: "terminal_bench" if n == "tb_legacy" else n,
    )
    alias_spec = JobSpec(
        mode="evals",
        models=["gemma-4"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="google/gemma-4-E4B-it",
        evals=["tb_legacy"],
        max_output_tokens=1024,
    )
    assert planned_per_task_network_suites(alias_spec) == ["terminal_bench"]


def test_cli_probe_timeout_kills_process_group(monkeypatch):
    import asyncio
    import os
    import signal
    import sys

    from gbench.web import cli_contract as cc

    killed: list[tuple[int, object]] = []
    if hasattr(os, "killpg"):
        orig_killpg = os.killpg

        def spy_killpg(pgid, sig):
            killed.append((pgid, sig))
            return orig_killpg(pgid, sig)

        monkeypatch.setattr(os, "killpg", spy_killpg)
    else:
        orig_term = cc.terminate_process_group

        def spy_term(pgid, *, force=False, proc=None):
            killed.append((pgid, "force" if force else "graceful"))
            return orig_term(pgid, force=force, proc=proc)

        monkeypatch.setattr(cc, "terminate_process_group", spy_term)

    orig_exec = asyncio.create_subprocess_exec

    async def _fake_exec(*_args, **kwargs):
        return await orig_exec(
            sys.executable,
            "-c",
            (
                "import subprocess, sys, time; "
                "subprocess.Popen([sys.executable, '-c', 'import time; "
                "time.sleep(30)']); "
                "time.sleep(30)"
            ),
            **kwargs,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    res = asyncio.run(_run_cli_probe([], "--dry-run", timeout_s=0.2))
    assert res["timed_out"] is True
    assert res["ok"] is False
    if hasattr(os, "killpg"):
        assert any(sig == signal.SIGKILL for _, sig in killed)
    else:
        assert any(sig == "force" for _, sig in killed)


def test_validate_job_spec_catches_cli_contract_violations():
    missing_tc = JobSpec(
        mode="evals",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        evals=["bfcl"],
        max_output_tokens=4096,
    )
    assert any(
        "--tool-call-parser" in e for e in validate_job_spec(missing_tc)
    )

    missing_rp = JobSpec(
        mode="evals",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        evals=["mmlu"],
        eval_thinking=True,
        max_output_tokens=4096,
    )
    assert any(
        "--reasoning-parser" in e for e in validate_job_spec(missing_rp)
    )

    bad_cat = JobSpec(
        mode="evals",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        evals=["mmlu"],
        eval_categories="simple_python",
        max_output_tokens=4096,
    )
    assert any("--eval-categories" in e for e in validate_job_spec(bad_cat))

    with pytest.raises(ValidationError):
        JobSpec(
            mode="evals",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
            evals=["mmlu"],
            max_output_tokens=4096,
            max_model_len=4096,
        )

    smoke_local = JobSpec(
        mode="evals",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        evals=["mmlu"],
        max_output_tokens=1024,
        smoke=True,
    )
    assert any(
        "--remote-endpoint" in e for e in validate_job_spec(smoke_local)
    )


def test_discover_catalog_is_dynamic_and_complete():
    cat = discover_catalog()
    assert len(cat["pillars"]) == len(BUILTIN_PILLARS) == 9
    all_suites = builtin_all_suites()
    assert cat["builtin_all_count"] == len(all_suites)
    expected_total = len(all_suites) + len(NAMED_ONLY_SUITES)
    assert cat["total_suites_count"] == expected_total
    by_name = {s["name"]: s for s in cat["suites"]}
    assert len(by_name) == expected_total
    for s in NAMED_ONLY_SUITES:
        assert by_name[s]["named_only"] is True
    assert by_name["bfcl"]["tool_calling"] is True
    assert by_name["terminal_bench"]["sandboxed"] is True
    assert by_name["terminal_bench"]["per_task_network"] is True
    assert by_name["swe_lancer"]["named_only"] is True
    assert by_name["ui_control_osworld"]["named_only"] is True
    assert cat["campaigns"] == CAMPAIGN_SLOS
    expected_cats = {k: sorted(v) for k, v in eval_category_names().items()}
    assert cat["eval_categories"] == expected_cats
    assert len(cat["golden_tasks"]) >= 10


def test_hardware_snapshot_wraps_calibrate(monkeypatch):
    fake_hw = {
        "gpus": 2,
        "gpus_idle": 1,
        "gpu_total_vram_gb": 80.0,
        "gpu_free_vram_gb": 79.0,
        "gpu_idle_free_vram_gb": 79.0,
        "gpu_idle_total_vram_gb": 80.0,
        "cpu_cores": 32,
        "ram_total_gb": 256.0,
        "ram_available_gb": 200.0,
        "docker": True,
        "docker_networks": {"capacity": 31, "in_use": 1, "free": 30},
    }
    fake_gpus = [
        GpuInfo(0, "GPU-aaa", 80.0, 79.0, ()),
        GpuInfo(1, "GPU-bbb", 80.0, 10.0, ("1234",)),
    ]
    monkeypatch.setattr(
        "gbench.utils.calibrate.detect_hardware", lambda: fake_hw
    )
    monkeypatch.setattr(
        "gbench.core.config.gpu_inventory", lambda: fake_gpus
    )
    monkeypatch.setattr(
        "gbench.web.cli_contract.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="NVIDIA H100 80GB HBM3\nNVIDIA H100 80GB HBM3\n",
        ),
    )
    snap = hardware_snapshot()
    assert snap["gpus"] == 2
    assert snap["gpus_idle"] == 1
    assert isinstance(snap["username"], str) and snap["username"]
    assert isinstance(snap["hostname"], str) and snap["hostname"]
    assert snap["gpu_model"] == "NVIDIA H100 80GB HBM3"
    assert len(snap["gpu_inventory"]) == 2
    assert snap["gpu_inventory"][0]["uuid"] == "GPU-aaa"
    assert snap["gpu_inventory"][0]["gpu_name"] == "NVIDIA H100 80GB HBM3"
    assert snap["gpu_inventory"][0]["idle"] is True
    assert snap["gpu_inventory"][1]["idle"] is False
    assert snap["recommended"]["num_gpus"] == 1
    assert snap["recommended"]["sandboxes"] >= 1
    assert isinstance(
        SimpleNamespace(**snap["recommended"]).eval_concurrency, int
    )

    def _raise_missing(*_args, **_kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(
        "gbench.web.cli_contract.subprocess.run", _raise_missing
    )
    snap_no_smi = hardware_snapshot()
    assert snap_no_smi["gpu_model"] is None
    assert snap_no_smi["gpu_inventory"][0]["gpu_name"] is None


def test_build_subprocess_env_activates_venv(tmp_path, monkeypatch):
    import os
    import sys

    from gbench.web.cli_contract import build_subprocess_env

    fake_venv = tmp_path / "my-venv"
    fake_bin = fake_venv / "bin"
    fake_bin.mkdir(parents=True)
    fake_py = fake_bin / "python"
    fake_py.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "prefix", str(fake_venv))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(sys, "executable", str(fake_py))

    env = build_subprocess_env(
        {"PATH": "/usr/bin:/bin", "PYTHONHOME": "/bad/home"}
    )
    assert env["VIRTUAL_ENV"] == str(fake_venv)
    assert "PYTHONHOME" not in env
    assert env["PATH"].split(os.pathsep)[0] == str(fake_bin)


def test_catalog_separates_requires_image_from_sandboxed_and_matches_toolchains(
    monkeypatch,
):
    import re
    from pathlib import Path

    from gbench.runners.eval_suites import (
        DOCKER_IMAGE_SUITES,
        SANDBOXED_SUITES,
        SUITES,
        suite_requires_image,
    )
    from gbench.utils.calibrate import PER_TASK_NETWORK_SUITES

    cat = discover_catalog()
    by_name = {s["name"]: s for s in cat["suites"]}
    assert all(isinstance(s["requires_image"], bool) for s in cat["suites"])

    # Issue #59: harness-image suites that are NOT per-task SANDBOXED_SUITES.
    for name in (
        "toolbench",
        "bfcl",
        "bfcl_live",
        "bfcl_v4_agentic",
        "api_bank",
        "aime",
        "hmmt",
        "cyberseceval",
        "gaia2",
        "livebench",
        "mcp_atlas",
        "mcp_bench",
        "omnidocbench",
        "ui_control_osworld",
    ):
        assert by_name[name]["requires_image"] is True
        assert by_name[name]["sandboxed"] is False

    # Non-Docker sandboxed suites (bubblewrap / local SQLite).
    for name in ("codeforces", "lcb", "scicode", "spider2"):
        assert by_name[name]["sandboxed"] is True
        assert by_name[name]["requires_image"] is False

    # All three categories true on Harbor per-task-network suites.
    assert by_name["terminal_bench"]["requires_image"] is True
    assert by_name["terminal_bench"]["sandboxed"] is True
    assert by_name["terminal_bench"]["per_task_network"] is True
    assert by_name["mmlu"]["requires_image"] is False
    assert by_name["mmlu"]["sandboxed"] is False
    assert by_name["mmlu"]["per_task_network"] is False
    assert PER_TASK_NETWORK_SUITES <= DOCKER_IMAGE_SUITES
    assert DOCKER_IMAGE_SUITES <= set(SUITES)
    assert (DOCKER_IMAGE_SUITES - SANDBOXED_SUITES) != set()

    # Keep DOCKER_IMAGE_SUITES in lockstep with docs/evals/toolchains.md.
    toolchains = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "evals"
        / "toolchains.md"
    ).read_text(encoding="utf-8")
    m = re.search(r"\| Docker CLI \+ running daemon \| ([^\n]+)", toolchains)
    assert m is not None
    doc_suites = set()
    for tok in re.findall(r"`([a-z0-9_*]+)`", m.group(1)):
        if "*" in tok:
            pat = "^" + tok.replace("*", ".*") + "$"
            doc_suites.update(s for s in SUITES if re.match(pat, s))
        else:
            doc_suites.add(tok)
    assert DOCKER_IMAGE_SUITES == doc_suites
    # A suite that both leave out still has a row with the image to build.
    built = set()
    for line in toolchains.splitlines():
        cells = re.split(r"(?<!\\)\|", line)
        if line.startswith("| ") and "`docker build " in cells[1]:
            built |= set(re.findall(r"`([a-z0-9_]+)`", cells[2])) & set(SUITES)
    assert built and built <= DOCKER_IMAGE_SUITES

    # Plugin opt-in via requires_image attribute on runner function.
    def _plugin_runner():
        return {}

    _plugin_runner.requires_image = True  # type: ignore[attr-defined]
    monkeypatch.setitem(SUITES, "_test_plugin_img", _plugin_runner)
    assert suite_requires_image("_test_plugin_img") is True
    assert suite_requires_image("_test_unknown_suite") is False


def test_job_spec_num_servers_validation_and_not_in_argv():
    default_spec = JobSpec(
        mode="performance",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
    )
    assert default_spec.num_servers is None

    for valid in (1, 64):
        spec = JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
            num_servers=valid,
        )
        assert spec.num_servers == valid
        argv = build_argv(spec)
        assert not any(a.startswith("--num-servers") for a in argv)
        assert validate_job_spec(spec) == []

    for invalid in (0, 65):
        with pytest.raises(ValidationError):
            JobSpec(
                mode="performance",
                models=["google/gemma-4-E4B-it"],
                num_gpus=1,
                num_servers=invalid,
            )
