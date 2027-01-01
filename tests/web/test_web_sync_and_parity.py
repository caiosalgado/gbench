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

"""Regression tests for gbench-web CLI contract, progress, and queue parity."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from gbench import cli
from gbench.smoke import COMPLETION_LOGPROB_SUITES
from gbench.web import cli_contract
from gbench.web.db import JobDatabase
from gbench.web.progress import ProgressTracker
from gbench.web.queue_manager import QueueManager
from gbench.web.schemas import JobSpec


def test_validate_requires_tool_call_parser_for_local_specdec_verify_golden():
    spec = JobSpec(
        mode="specdec",
        models=["org/m"],
        num_gpus=1,
        specdec_algorithm="mtp",
        specdec_verify_golden=True,
    )
    errs = cli_contract.validate_job_spec(spec)
    assert any("--tool-call-parser" in e for e in errs)

    # Comma-separated non-tool golden task list is split before checking.
    ok_spec = JobSpec(
        mode="golden",
        models=["org/m"],
        num_gpus=1,
        golden_tasks=["nonexistent_a,nonexistent_b"],
    )
    assert not any(
        "--tool-call-parser" in e
        for e in cli_contract.validate_job_spec(ok_spec)
    )


def test_preflight_exempts_parser_checks_and_uses_300s_default(monkeypatch):
    spec = JobSpec(
        mode="evals",
        models=["org/m"],
        num_gpus=1,
        evals=["bfcl"],
        eval_thinking=True,
        preflight=True,
    )
    errs = cli_contract.validate_job_spec(spec)
    assert not any("--tool-call-parser" in e for e in errs)
    assert not any("--reasoning-parser" in e for e in errs)

    seen = {}

    async def _fake_probe(argv, flag, timeout_s):
        seen["timeout_s"] = timeout_s
        return {"ok": True, "exit_code": 0, "argv": argv, "output": ""}

    monkeypatch.delenv("GBENCH_PREFLIGHT_TIMEOUT_S", raising=False)
    monkeypatch.setattr(cli_contract, "_run_cli_probe", _fake_probe)
    asyncio.run(cli_contract.run_preflight(spec))
    assert seen["timeout_s"] == 300

    monkeypatch.setenv("GBENCH_PREFLIGHT_TIMEOUT_S", "420")
    asyncio.run(cli_contract.run_preflight(spec))
    assert seen["timeout_s"] == 420


def test_specdec_argv_gates_dataset_flags_and_forwards_thinking_temp():
    base_spec = JobSpec(
        mode="specdec",
        models=["org/m"],
        num_gpus=1,
        specdec_dataset="mtbench",
        specdec_speed_split="qualitative",
        specdec_random_isl=1024,
        draft_length=3,
    )
    base_argv = cli_contract.build_argv(base_spec)
    assert "--draft-length" not in base_argv
    assert not any(a.startswith("--specdec-speed-split=") for a in base_argv)
    assert not any(a.startswith("--specdec-random-isl=") for a in base_argv)

    mtp_spec = JobSpec(
        mode="specdec",
        models=["org/m"],
        num_gpus=1,
        specdec_algorithm="mtp",
        draft_length=[2, 4],
        specdec_dataset="speed",
        specdec_speed_split="throughput_2k",
        eval_thinking=True,
        temperature=0.7,
    )
    mtp_argv = cli_contract.build_argv(mtp_spec)
    assert "--draft-length" in mtp_argv
    assert "--specdec-speed-split=throughput_2k" in mtp_argv
    assert "--eval-thinking" in mtp_argv
    assert "--temperature=0.7" in mtp_argv


def test_schema_does_not_mutate_max_output_tokens_and_exempts_logprob():
    spec = JobSpec(
        mode="evals",
        models=["org/m"],
        num_gpus=1,
        evals=["wmdp", "truthfulqa_mc"],
        max_model_len=4096,
    )
    assert spec.max_output_tokens is None
    assert not any(
        a.startswith("--max-output-tokens")
        for a in cli_contract.build_argv(spec)
    )

    with pytest.raises(ValueError, match="max_output_tokens"):
        JobSpec(
            mode="evals",
            models=["org/m"],
            num_gpus=1,
            evals=["gsm8k"],
            max_model_len=4096,
        )


@pytest.mark.parametrize("suite", sorted(COMPLETION_LOGPROB_SUITES))
def test_a_small_window_needs_no_output_budget_for_a_logprob_suite(
    suite, monkeypatch
):
    """These suites generate no answer: neither the CLI nor the Web schema may
    refuse them because the default --max-output-tokens exceeds the window."""

    class _Accepted(Exception):
        pass

    def _models(_args):
        raise _Accepted  # reached only after the argument checks passed

    monkeypatch.setattr(cli, "get_models_from_args", _models)
    argv = ["--models", "org/m", "--num-gpus", "1", "--evals-only"]
    argv += ["--max-model-len", "4096", "--dry-run", "--evals"]
    with pytest.raises(_Accepted):
        cli.main([*argv, suite])
    with pytest.raises(SystemExit):
        cli.main([*argv, "gsm8k"])
    JobSpec(
        mode="evals",
        models=["org/m"],
        num_gpus=1,
        evals=[suite],
        max_model_len=4096,
    )


def test_cli_preview_lists_the_same_logprob_suites():
    source = Path(__file__).parents[2] / "web/src/utils/cliPreview.ts"
    listed = re.search(
        r"logprobAll = new Set\(\[(.*?)\]\)",
        source.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert listed is not None
    assert set(re.findall(r"'(\w+)'", listed[1])) == COMPLETION_LOGPROB_SUITES


def test_progress_expands_audio_filters_licenses_and_tracks_specdec():
    audio_spec = JobSpec(
        mode="evals",
        models=["org/m"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/m",
        evals=["audio"],
    )
    assert ProgressTracker(audio_spec).snapshot().total == 4

    all_spec = JobSpec(
        mode="evals",
        models=["org/m"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/m",
        evals=["all"],
    )
    filt_spec = all_spec.model_copy(update={"exclude_gated": True})
    assert (
        ProgressTracker(filt_spec).snapshot().total
        < ProgressTracker(all_spec).snapshot().total
    )

    sd_spec = JobSpec(
        mode="specdec",
        models=["org/m"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/m",
    )
    tr = ProgressTracker(sd_spec)
    snap0 = tr.snapshot()
    assert snap0.unit == "models" and snap0.total == 1 and snap0.completed == 0
    tr.feed_line("Running paired autoregressive baseline ...")
    assert tr.snapshot().phase == "paired baseline"
    tr.feed_line("Saved specdec results to /tmp/specdec_org_m.json")
    assert tr.snapshot().completed == 1


def test_queue_serializes_perf_and_specdec_on_same_remote_endpoint(tmp_path):
    db = JobDatabase(tmp_path / "web.db")
    qm = QueueManager(db=db, results_dir=tmp_path / "results")
    ep = "http://127.0.0.1:8011/v1"
    eval_spec = JobSpec(
        mode="evals",
        models=["org/m"],
        remote_endpoint=ep,
        tokenizer="org/m",
        evals=["gsm8k"],
    )
    perf_spec = JobSpec(
        mode="performance",
        models=["org/m"],
        remote_endpoint=ep + "/",
        tokenizer="org/m",
        serving_only=True,
    )
    other_perf = JobSpec(
        mode="specdec",
        models=["org/m"],
        remote_endpoint="http://127.0.0.1:8012/v1",
        tokenizer="org/m",
    )
    rdir = str(tmp_path / "results")
    j_eval1 = db.create_job(eval_spec, ["gbench"], rdir)
    j_eval2 = db.create_job(eval_spec, ["gbench"], rdir)
    j_perf = db.create_job(perf_spec, ["gbench"], rdir)
    j_other = db.create_job(other_perf, ["gbench"], rdir)

    async def _run():
        assert await qm._try_acquire_resources(j_eval1) is not None
        # Two eval jobs may share the same remote endpoint.
        assert await qm._try_acquire_resources(j_eval2) is not None
        # Performance job on the same normalized endpoint is deferred.
        assert await qm._try_acquire_resources(j_perf) is None
        # SpecDec job on a distinct endpoint proceeds immediately.
        assert await qm._try_acquire_resources(j_other) is not None

    asyncio.run(_run())


def test_queue_serializes_loopback_aliases_and_allows_local_preflight(
    tmp_path,
):
    db = JobDatabase(tmp_path / "web.db")
    qm = QueueManager(db=db, results_dir=tmp_path / "results")
    rdir = str(tmp_path / "results")
    j_eval = db.create_job(
        JobSpec(
            mode="evals",
            models=["org/m"],
            remote_endpoint="http://127.0.0.1:8013/v1",
            tokenizer="org/m",
            evals=["gsm8k"],
        ),
        ["gbench"],
        rdir,
    )
    j_alias_localhost = db.create_job(
        JobSpec(
            mode="specdec",
            models=["org/m"],
            remote_endpoint="http://localhost:8013/v1",
            tokenizer="org/m",
        ),
        ["gbench"],
        rdir,
    )
    j_alias_v6 = db.create_job(
        JobSpec(
            mode="performance",
            models=["org/m"],
            remote_endpoint="http://[::1]:8013/v1",
            tokenizer="org/m",
            serving_only=True,
        ),
        ["gbench"],
        rdir,
    )
    pf_spec = JobSpec(
        mode="evals",
        models=["org/m"],
        evals=["gsm8k"],
        preflight=True,
        num_gpus=None,
    )
    assert "--preflight" in cli_contract.build_argv(pf_spec)
    assert not any(
        a.startswith("--num-gpus") for a in cli_contract.build_argv(pf_spec)
    )
    j_pf = db.create_job(pf_spec, ["gbench"], rdir)

    with pytest.raises(ValueError, match="num_gpus is required"):
        JobSpec(
            mode="evals",
            models=["org/m"],
            evals=["gsm8k"],
            preflight=False,
            num_gpus=None,
        )

    async def _run():
        assert await qm._try_acquire_resources(j_eval) is not None
        assert await qm._try_acquire_resources(j_alias_localhost) is None
        assert await qm._try_acquire_resources(j_alias_v6) is None
        lease = await qm._try_acquire_resources(j_pf)
        assert lease is not None and lease.get("gpu_uuids") == []

    asyncio.run(_run())


def test_catalog_golden_sends_tools_matches_cli():
    from gbench.cli import _golden_tasks_send_tools

    cat = cli_contract.discover_catalog()
    tasks = cat["golden_tasks"]
    assert len(tasks) >= 49
    for task in tasks:
        assert "sends_tools" in task
        assert task["sends_tools"] == _golden_tasks_send_tools(
            [task["id"]], track="all"
        ), f"sends_tools drift on {task['id']}"
    # Specifically verify probe-embedded tool tasks are flagged True
    by_id = {t["id"]: t for t in tasks}
    assert by_id["bad_input_malformed_tool"]["sends_tools"] is True
    assert by_id["stream_usage_prompt_tokens_text"]["sends_tools"] is True
