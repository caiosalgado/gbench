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

"""Regression tests for multi-pillar and multi-suite run comparisons."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from gbench.core.config import GpuInfo
from gbench.core.scaffold import SCAFFOLD_FIELDS
from gbench.web.app import create_app
from gbench.web.db import JobDatabase
from gbench.web.gcs_sync import GcsSyncManager
from gbench.web.protocols import ArtifactStream, ProviderBundle
from gbench.web.queue_manager import QueueManager


def _write_run(
    root: Path,
    run_id: str,
    *,
    commit: str = "sha-1",
    conditions: Optional[List[Dict[str, Any]]] = None,
    models: Optional[List[Dict[str, Any]]] = None,
    failures: Optional[List[Dict[str, Any]]] = None,
    write_summary: bool = True,
) -> Path:
    rdir = root / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, Any] = {
        "timestamp": run_id,
        "host": "node-1",
        "models": ["google/gemma-4-E4B-it"],
        "gbench": {"commit": commit},
    }
    if conditions is not None:
        meta["conditions"] = conditions
    (rdir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    if write_summary:
        summary_doc: Dict[str, Any] = {
            "timestamp": run_id,
            "models": models or [],
        }
        if failures is not None:
            summary_doc["failures"] = failures
        (rdir / "summary.json").write_text(
            json.dumps(summary_doc),
            encoding="utf-8",
        )
    return rdir


def _cond(
    pillar: str,
    scaffold_id: str,
    *,
    model: str = "google/gemma-4-E4B-it",
    fmt: str = "hf",
    pinned: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "pillar": pillar,
        "model": model,
        "format": fmt,
        "scaffold": {"scaffold_id": scaffold_id, "pinned": pinned or {}},
    }


def _eval_rec(
    eval_name: str,
    *,
    thinking: bool = False,
    scaffold_id: str = "sc_eval_1",
    run_shape: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "benchmark_type": "eval",
        "eval_name": eval_name,
        "model_name": "google/gemma-4-E4B-it",
        "format": "hf",
        "thinking": thinking,
        "scaffold_id": scaffold_id,
        "run_shape": run_shape or {"temperature": 1.0 if thinking else 0.0},
    }


def _fail_rec(eval_name: str = "mmlu", **overrides: Any) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": eval_name,
        "model_name": "google/gemma-4-E4B-it",
        "format": "hf",
        "status": "error",
        "failed": True,
        "error": "server crashed",
    }
    rec.update(overrides)
    return rec


def _api_client(
    tmp_path: Path,
    providers: Optional[ProviderBundle] = None,
) -> tuple[Path, GcsSyncManager, TestClient, Dict[str, str]]:
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    db = JobDatabase(tmp_path / "jobs.db")
    mgr = GcsSyncManager(results_dir=res_dir, db=db)
    qm = QueueManager(
        db=db,
        results_dir=res_dir,
        gpu_provider=lambda: [GpuInfo(0, "L4", 24.0, 24.0, ())],
        port_checker=lambda _p: True,
        process_cmd_prefix=["python", "-c", "print('ok')"],
        gcs_sync=mgr,
    )
    app = create_app(
        results_dir=res_dir,
        db=db,
        queue_manager=qm,
        gcs_sync=None if providers else mgr,
        providers=providers,
        auth_token="bootstrap-secret-token-1234567890",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    headers = {"Authorization": "Bearer bootstrap-secret-token-1234567890"}
    return res_dir, mgr, client, headers


def test_identical_multi_pillar_runs_are_comparable(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [
        _cond("serving", "sc_serv_1", pinned={"load_shape": {"batch": [1]}}),
        _cond("evals", "sc_eval_1", pinned={"decode": {"temperature": 0.0}}),
    ]
    _write_run(
        res_dir, "04-12-010000", conditions=conds, models=[_eval_rec("mmlu")]
    )
    _write_run(
        res_dir, "04-12-020000", conditions=conds, models=[_eval_rec("mmlu")]
    )

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []
    assert res["scaffold_ids"] == ["sc_eval_1", "sc_serv_1"]
    assert res["scaffold_diffs"] == []


def test_genuine_scaffold_mismatch_reports_changed_fields(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    base_pinned = {
        "decode": {"temperature": 0.0},
        "prompt_version": {"thinking": False},
        "scoring_version": {"judge": "gemini"},
        "serving_environment": {"tp": 1},
        "load_shape": {"concurrency": 32},
    }
    cand_pinned = {
        **base_pinned,
        "decode": {"temperature": 0.7},
        "load_shape": {"concurrency": 16},
    }
    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[
            _cond("serving", "sc_serv_1"),
            _cond("evals", "sc_eval_1", pinned=base_pinned),
        ],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[
            _cond("serving", "sc_serv_1"),
            _cond("evals", "sc_eval_2", pinned=cand_pinned),
        ],
    )

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is False
    assert {"scaffold_id", "decode", "load_shape"} <= set(res["divergences"])
    assert len(res["scaffold_diffs"]) == 1
    diff = res["scaffold_diffs"][0]
    assert diff["pillar"] == "evals"
    assert diff["scaffold_ids"] == {
        "04-12-010000": "sc_eval_1",
        "04-12-020000": "sc_eval_2",
    }
    assert diff["fields"]["decode"] == {
        "baseline": {"temperature": 0.0},
        "candidate": {"temperature": 0.7},
    }
    assert diff["fields"]["load_shape"] == {
        "baseline": {"concurrency": 32},
        "candidate": {"concurrency": 16},
    }


def test_multiple_suites_with_different_run_shapes_do_not_diverge(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [_cond("evals", "sc_eval_1"), _cond("serving", "sc_serv_1")]
    recs_a = [
        _eval_rec(
            "mmlu",
            thinking=False,
            run_shape={"temperature": 0.0, "max_output_tokens": 16384},
        ),
        _eval_rec(
            "gpqa",
            thinking=True,
            run_shape={"temperature": 1.0, "max_output_tokens": 65536},
        ),
        {
            "benchmark_type": "serving",
            "model_name": "google/gemma-4-E4B-it",
            "format": "hf",
            "campaign": "chat-like",
            "multimodal": False,
            "batch_size": 32,
            "run_shape": {"batch_size": 32},
        },
    ]
    recs_b = list(reversed(recs_a))
    _write_run(res_dir, "04-12-010000", conditions=conds, models=recs_a)
    _write_run(res_dir, "04-12-020000", conditions=conds, models=recs_b)

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []


def test_genuine_run_shape_mismatch_is_detected(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [_cond("evals", "sc_eval_1")]
    _write_run(
        res_dir,
        "04-12-010000",
        conditions=conds,
        models=[
            _eval_rec("mmlu", run_shape={"temperature": 0.0}),
            _eval_rec("gpqa", thinking=True, run_shape={"temperature": 1.0}),
        ],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=conds,
        models=[
            _eval_rec("mmlu", run_shape={"temperature": 0.0}),
            _eval_rec("gpqa", thinking=True, run_shape={"temperature": 0.6}),
        ],
    )

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is False
    assert res["divergences"] == ["temperature"]


def test_missing_records_and_unrelated_shared_scaffolds(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)

    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[
            _cond("serving", "sc_serv_1"),
            _cond("evals", "sc_eval_1"),
        ],
        models=[_eval_rec("mmlu"), _eval_rec("gpqa")],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[_cond("serving", "sc_serv_1")],
        models=[_eval_rec("mmlu")],
    )
    res_missing = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res_missing["comparable"] is False
    assert {"missing_condition", "missing_record"} <= set(
        res_missing["divergences"]
    )

    _write_run(
        res_dir,
        "04-12-030000",
        conditions=[_cond("evals", "sc_shared", model="org/model-a")],
    )
    _write_run(
        res_dir,
        "04-12-040000",
        conditions=[_cond("serving", "sc_shared", model="org/model-b")],
    )
    res_unrelated = mgr.compare_runs(["04-12-030000", "04-12-040000"])
    assert res_unrelated["comparable"] is False
    assert "missing_condition" in res_unrelated["divergences"]


def test_existing_response_compatibility_via_api(tmp_path):
    results_dir, _mgr, client, headers = _api_client(tmp_path)
    conds = [_cond("serving", "sc_serv_1"), _cond("evals", "sc_eval_1")]
    for rid in ("04-12-100000", "04-12-110000"):
        _write_run(
            results_dir, rid, conditions=conds, models=[_eval_rec("mmlu")]
        )
    with client:
        r = client.get(
            "/api/runs/compare?run_ids=04-12-100000,04-12-110000",
            headers=headers,
        )
        assert r.status_code == 200
        body = r.json()
        assert isinstance(body["runs"], list) and len(body["runs"]) == 2
        assert body["comparable"] is True
        assert body["scaffold_ids"] == ["sc_eval_1", "sc_serv_1"]
        assert body["divergences"] == []


def test_cross_model_comparison_with_identical_scaffolds_is_comparable(
    tmp_path,
):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    model_a = "google/gemma-4-E4B-it"
    model_b = "google/gemma-4-26B-A4B-it"

    conds_a = [
        _cond(
            "serving",
            "sc_serv_1",
            model=model_a,
            fmt="hf",
            pinned={"load_shape": {"batch_sizes": [1, 32]}},
        ),
        _cond(
            "evals",
            "sc_eval_1",
            model=model_a,
            fmt="hf",
            pinned={"decode": {"temperature": 0.0}},
        ),
    ]
    conds_b = [
        _cond(
            "serving",
            "sc_serv_1",
            model=model_b,
            fmt="remote-endpoint",
            pinned={"load_shape": {"batch_sizes": [1, 32]}},
        ),
        _cond(
            "evals",
            "sc_eval_1",
            model=model_b,
            fmt="remote-endpoint",
            pinned={"decode": {"temperature": 0.0}},
        ),
    ]
    recs_a = [
        {
            **_eval_rec("mmlu", scaffold_id="sc_eval_1"),
            "model_name": model_a,
            "format": "hf",
        },
        {
            "benchmark_type": "serving",
            "model_name": model_a,
            "format": "hf",
            "campaign": "chat-like",
            "multimodal": False,
            "batch_size": 32,
            "run_shape": {"batch_size": 32},
        },
    ]
    recs_b = [
        {
            **_eval_rec("mmlu", scaffold_id="sc_eval_1"),
            "model_name": model_b,
            "format": "remote-endpoint",
        },
        {
            "benchmark_type": "serving",
            "model_name": model_b,
            "format": "remote-endpoint",
            "campaign": "chat-like",
            "multimodal": False,
            "batch_size": 32,
            "run_shape": {"batch_size": 32},
        },
    ]

    _write_run(res_dir, "04-12-010000", conditions=conds_a, models=recs_a)
    _write_run(res_dir, "04-12-020000", conditions=conds_b, models=recs_b)

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []
    assert res["scaffold_ids"] == ["sc_eval_1", "sc_serv_1"]
    assert res["scaffold_diffs"] == []

    # Genuine config difference between models must still be detected
    conds_b_diff = [
        conds_b[0],
        _cond(
            "evals",
            "sc_eval_2",
            model=model_b,
            fmt="remote-endpoint",
            pinned={"decode": {"temperature": 0.7}},
        ),
    ]
    _write_run(
        res_dir, "04-12-030000", conditions=conds_b_diff, models=recs_b
    )
    res_diff = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_diff["comparable"] is False
    assert {"scaffold_id", "decode"} <= set(res_diff["divergences"])
    assert res_diff["scaffold_diffs"][0]["pillar"] == "evals"
    assert res_diff["scaffold_diffs"][0]["fields"]["decode"] == {
        "baseline": {"temperature": 0.0},
        "candidate": {"temperature": 0.7},
    }


def test_cross_model_evals_ignores_served_model_id_in_run_shape(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds_a = [_cond("evals", "sc_eval_1", model="google/gemma-4-E4B-it")]
    conds_b = [_cond("evals", "sc_eval_1", model="google/gemma-4-26B-A4B-it")]
    recs_a = [
        _eval_rec(
            "mmlu",
            run_shape={
                "temperature": 0.0,
                "max_output_tokens": 16384,
                "served_model_id": "google/gemma-4-E4B-it",
            },
        )
    ]
    recs_b = [
        {
            **_eval_rec(
                "mmlu",
                run_shape={
                    "temperature": 0.0,
                    "max_output_tokens": 16384,
                    "served_model_id": "google/gemma-4-26B-A4B-it",
                },
            ),
            "model_name": "google/gemma-4-26B-A4B-it",
        }
    ]
    _write_run(res_dir, "04-12-010000", conditions=conds_a, models=recs_a)
    _write_run(res_dir, "04-12-020000", conditions=conds_b, models=recs_b)

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []

    # Other run_shape keys still trigger divergence on cross-model runs
    recs_b_diff = [
        {
            **recs_b[0],
            "run_shape": {
                **recs_b[0]["run_shape"],
                "max_output_tokens": 8192,
            },
        }
    ]
    _write_run(res_dir, "04-12-030000", conditions=conds_b, models=recs_b_diff)
    res_diff = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_diff["comparable"] is False
    assert "max_output_tokens" in res_diff["divergences"]


def test_throughput_sweeps_distinguish_lengths_with_na_batch_size(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [_cond("throughput", "sc_tp_1")]
    recs_a = [
        {
            "benchmark_type": "throughput",
            "model": "gemma-4-E4B-it",
            "batch_size": "N/A",
            "input_length": 128,
            "output_length": 128,
            "scaffold_id": "sc_tp_1",
        },
        {
            "benchmark_type": "throughput",
            "model": "gemma-4-E4B-it",
            "batch_size": "N/A",
            "input_length": 512,
            "output_length": 256,
            "scaffold_id": "sc_tp_1",
        },
        {
            "benchmark_type": "throughput_multimodal",
            "model": "gemma-4-E4B-it",
            "multimodal": True,
            "batch_size": "N/A",
            "input_length": 1152,
            "input_length_nominal": 128,
            "output_length": 128,
            "scaffold_id": "sc_tp_1",
        },
    ]
    recs_b = [
        {**recs_a[0], "model": "gemma-4-26B-A4B-it"},
        {**recs_a[1], "model": "gemma-4-26B-A4B-it"},
        {
            **recs_a[2],
            "model": "gemma-4-26B-A4B-it",
            "input_length": 1088,
        },
    ]
    _write_run(res_dir, "04-12-010000", conditions=conds, models=recs_a)
    _write_run(res_dir, "04-12-020000", conditions=conds, models=recs_b)

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []

    # Dropping one (input_length, output_length) point must not collide
    _write_run(
        res_dir,
        "04-12-030000",
        conditions=conds,
        models=[recs_b[0], recs_b[2]],
    )
    res_missing = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_missing["comparable"] is False
    assert "missing_record" in res_missing["divergences"]


def test_multi_model_single_run_preserves_all_conditions_and_records(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    m1 = "google/gemma-4-E4B-it"
    m2 = "google/gemma-4-26B-A4B-it"
    cond_1 = _cond("evals", "sc_eval_1", model=m1, fmt="hf")
    cond_2 = _cond("evals", "sc_eval_2", model=m2, fmt="hf")
    rec_1 = {
        **_eval_rec("mmlu", scaffold_id="sc_eval_1"),
        "model_name": m1,
    }
    rec_2 = {
        **_eval_rec("mmlu", scaffold_id="sc_eval_2"),
        "model_name": m2,
    }

    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[cond_1, cond_2],
        models=[rec_1, rec_2],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[cond_2, cond_1],
        models=[rec_2, rec_1],
    )
    res_ok = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res_ok["comparable"] is True
    assert res_ok["divergences"] == []

    # Comparing a 2-model run vs a 1-model run must surface missing entries
    _write_run(res_dir, "04-12-030000", conditions=[cond_2], models=[rec_2])
    res_partial = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_partial["comparable"] is False
    assert {"missing_condition", "missing_record"} <= set(
        res_partial["divergences"]
    )


def test_three_run_comparison_missing_run_and_ordering_symmetry(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    cond_ok = [
        _cond("evals", "sc_eval_1", pinned={"decode": {"temperature": 0.0}})
    ]
    cond_diff = [
        _cond("evals", "sc_eval_2", pinned={"decode": {"temperature": 0.6}})
    ]
    rec_ok = [_eval_rec("mmlu", scaffold_id="sc_eval_1")]
    rec_diff = [_eval_rec("mmlu", scaffold_id="sc_eval_2")]

    _write_run(res_dir, "04-12-010000", conditions=cond_ok, models=rec_ok)
    _write_run(res_dir, "04-12-020000", conditions=cond_ok, models=rec_ok)
    _write_run(res_dir, "04-12-030000", conditions=cond_ok, models=rec_ok)
    _write_run(res_dir, "04-12-040000", conditions=cond_diff, models=rec_diff)

    res_three = mgr.compare_runs(
        ["04-12-010000", "04-12-020000", "04-12-030000"]
    )
    assert res_three["comparable"] is True
    assert res_three["divergences"] == []

    # Missing third run must invalidate comparability rather than drop silently
    res_missing_run = mgr.compare_runs(
        ["04-12-010000", "04-12-020000", "04-12-999999"]
    )
    assert res_missing_run["comparable"] is False
    assert "missing_run" in res_missing_run["divergences"]

    fwd = mgr.compare_runs(["04-12-010000", "04-12-020000", "04-12-040000"])
    rev = mgr.compare_runs(["04-12-040000", "04-12-020000", "04-12-010000"])
    assert fwd["comparable"] is False
    assert rev["comparable"] is False
    assert fwd["divergences"] == rev["divergences"]
    assert fwd["scaffold_diffs"][0]["scaffold_ids"] == {
        "04-12-010000": "sc_eval_1",
        "04-12-020000": "sc_eval_1",
        "04-12-040000": "sc_eval_2",
    }


def test_scaffold_diff_edge_cases_and_api_contract(tmp_path):
    res_dir, _mgr, client, headers = _api_client(tmp_path)
    # Different scaffold_id with identical pinned fields vs same id w/ diff
    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[
            _cond("evals", "sc_eval_1", pinned={"decode": {"temp": 0.0}}),
            _cond("golden", "sc_gold_a"),
        ],
        models=[_eval_rec("mmlu", scaffold_id="sc_eval_1")],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[
            _cond("evals", "sc_eval_1", pinned={"decode": {"temp": 0.5}}),
            _cond("golden", "sc_gold_b"),
        ],
        models=[_eval_rec("mmlu", scaffold_id="sc_eval_1")],
    )
    with client:
        resp = client.get(
            "/api/runs/compare?run_ids=04-12-010000,04-12-020000",
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["comparable"] is False
        assert {"scaffold_id", "decode"} <= set(body["divergences"])
        diffs = {d["pillar"]: d for d in body["scaffold_diffs"]}
        assert diffs["evals"]["fields"]["decode"] == {
            "baseline": {"temp": 0.0},
            "candidate": {"temp": 0.5},
        }
        assert diffs["golden"]["fields"] == {}
        assert diffs["golden"]["scaffold_ids"] == {
            "04-12-010000": "sc_gold_a",
            "04-12-020000": "sc_gold_b",
        }


def test_all_canonical_scaffold_fields_and_absent_vs_null(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    base_pinned = {f.value: {"v": 1} for f in SCAFFOLD_FIELDS}
    cand_pinned = {
        **base_pinned,
        "attempts": {"attempts_per_sample": 4},
        "dataset_snapshot": {"eval_limit": 50},
        "schema_version": "v2",
        "tool_permissions": ["read_only"],
    }
    cond_base = {
        **_cond("golden", "sc_g1", pinned=base_pinned),
        "subject": {"subject_id": "sub_a", "model": "m_a"},
    }
    cond_cand = {
        **_cond(
            "golden", "sc_g2", model="m_b", fmt="gguf", pinned=cand_pinned
        ),
        "subject": {"subject_id": "sub_b", "model": "m_b"},
    }
    _write_run(res_dir, "04-12-010000", conditions=[cond_base])
    _write_run(res_dir, "04-12-020000", conditions=[cond_cand])

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is False
    expected_changed = {
        "attempts",
        "dataset_snapshot",
        "schema_version",
        "tool_permissions",
    }
    assert expected_changed <= set(res["divergences"])
    fields = res["scaffold_diffs"][0]["fields"]
    assert set(fields) == expected_changed

    # Explicit null vs absent field must be distinguished, while unpinned
    # subject differences must not produce false field diffs
    _write_run(
        res_dir,
        "04-12-030000",
        conditions=[
            _cond("evals", "sc_e1", model="m_a", pinned={"decode": None})
        ],
    )
    _write_run(
        res_dir,
        "04-12-040000",
        conditions=[_cond("evals", "sc_e2", model="m_b", pinned={})],
    )
    res_null = mgr.compare_runs(["04-12-030000", "04-12-040000"])
    assert res_null["comparable"] is False
    assert "decode" in res_null["divergences"]
    decode_diff = res_null["scaffold_diffs"][0]["fields"]["decode"]
    assert "baseline" in decode_diff and decode_diff["baseline"] is None
    assert "candidate" not in decode_diff
    by_run = res_null["scaffold_diffs"][0]["values_by_run"]["decode"]
    assert by_run == {"04-12-030000": None}

    # Older metadata omitting optional pinned fields must compare safely
    _write_run(
        res_dir,
        "04-12-050000",
        conditions=[_cond("evals", "sc_old", model="m_a", pinned={})],
    )
    _write_run(
        res_dir,
        "04-12-060000",
        conditions=[_cond("evals", "sc_old", model="m_b", pinned={})],
    )
    res_old = mgr.compare_runs(["04-12-050000", "04-12-060000"])
    assert res_old["comparable"] is True
    assert res_old["scaffold_diffs"] == []


def test_four_run_scaffold_diffs_preserve_all_values_and_missing(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    specs = {
        "04-12-010000": ("sc_1", {"decode": "greedy"}),
        "04-12-020000": ("sc_2", {"decode": "temp_0.2"}),
        "04-12-030000": ("sc_3", {"decode": "temp_0.8"}),
        "04-12-040000": ("sc_4", {"decode": "sampling"}),
        "04-12-050000": ("sc_1", {"decode": "greedy"}),
        "04-12-060000": ("sc_old", {}),
    }
    for rid, (scaf, pinned) in specs.items():
        _write_run(
            res_dir, rid, conditions=[_cond("evals", scaf, pinned=pinned)]
        )
    res4 = mgr.compare_runs(
        ["04-12-010000", "04-12-020000", "04-12-030000", "04-12-040000"]
    )
    assert res4["comparable"] is False
    diff4 = res4["scaffold_diffs"][0]
    assert diff4["fields"]["decode"] == {
        "baseline": "greedy",
        "candidate": "temp_0.2",
    }
    assert diff4["values_by_run"]["decode"] == {
        "04-12-010000": "greedy",
        "04-12-020000": "temp_0.2",
        "04-12-030000": "temp_0.8",
        "04-12-040000": "sampling",
    }

    # Difference only in 3rd/4th run + missing value in 3rd run
    res_late = mgr.compare_runs(
        ["04-12-010000", "04-12-050000", "04-12-060000", "04-12-040000"]
    )
    assert res_late["comparable"] is False
    assert "decode" in res_late["divergences"]
    assert res_late["scaffold_diffs"][0]["values_by_run"]["decode"] == {
        "04-12-010000": "greedy",
        "04-12-050000": "greedy",
        "04-12-040000": "sampling",
    }


def test_summary_failures_distinguished_from_missing_and_completed(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [_cond("evals", "sc_eval_1")]
    failed_mmlu = _fail_rec(
        "mmlu",
        model_short="gemma-4-E4B-it",
        failure_kind="timeout",
        error="exceeded budget",
        accuracy=None,
        accuracy_withheld_reason="the suite did not run",
    )

    _write_run(
        res_dir, "04-12-010000", conditions=conds, models=[_eval_rec("mmlu")]
    )
    for rid in ("04-12-020000", "04-12-030000"):
        _write_run(res_dir, rid, conditions=conds, failures=[failed_mmlu])

    res_bf = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res_bf["comparable"] is False
    assert "failed_record" in res_bf["divergences"]
    assert "missing_record" not in res_bf["divergences"]
    assert res_bf["failure_diffs"][0]["statuses"] == {
        "04-12-010000": "completed",
        "04-12-020000": "failed",
    }
    res_fb = mgr.compare_runs(["04-12-020000", "04-12-010000"])
    assert res_fb["comparable"] is False
    assert res_fb["failure_diffs"][0]["statuses"] == {
        "04-12-020000": "failed",
        "04-12-010000": "completed",
    }
    res_ff = mgr.compare_runs(["04-12-020000", "04-12-030000"])
    assert res_ff["comparable"] is False
    assert "failed_record" in res_ff["divergences"]
    assert res_ff["failure_diffs"][0]["statuses"] == {
        "04-12-020000": "failed",
        "04-12-030000": "failed",
    }

    # Failure in one model must stay isolated to that model
    m1, m2 = "google/gemma-4-E4B-it", "google/gemma-4-26B-A4B-it"
    conds_2m = [
        _cond("evals", "sc_eval_1", model=m1),
        _cond("evals", "sc_eval_1", model=m2),
    ]
    rec_m1 = {**_eval_rec("mmlu"), "model_name": m1, "model_short": "E4B"}
    rec_m2 = {**_eval_rec("mmlu"), "model_name": m2, "model_short": "26B"}
    fail_m2 = {
        **failed_mmlu,
        "model_name": m2,
        "model_short": "26B",
        "error": "oom on 26B",
    }
    _write_run(
        res_dir, "04-12-040000", conditions=conds_2m, models=[rec_m1, rec_m2]
    )
    _write_run(
        res_dir,
        "04-12-050000",
        conditions=conds_2m,
        models=[rec_m1],
        failures=[fail_m2],
    )
    res_mm = mgr.compare_runs(["04-12-040000", "04-12-050000"])
    assert res_mm["comparable"] is False
    assert "failed_record" in res_mm["divergences"]
    assert "missing_record" not in res_mm["divergences"]
    assert len(res_mm["failure_diffs"]) == 1
    assert res_mm["failure_diffs"][0]["model"] == "26B"
    assert res_mm["failure_diffs"][0]["statuses"] == {
        "04-12-040000": "completed",
        "04-12-050000": "failed",
    }

    # Unreadable/missing summary.json distinguished cleanly
    _write_run(res_dir, "04-12-060000", conditions=conds, write_summary=False)
    res_unreadable = mgr.compare_runs(["04-12-010000", "04-12-060000"])
    assert res_unreadable["comparable"] is False
    assert {"missing_summary", "missing_record"} <= set(
        res_unreadable["divergences"]
    )

    # Golden Set failing cases without failed=True remain valid scored records
    conds_g = [_cond("golden", "sc_gold_1")]
    golden_fail_cases = {
        "benchmark_type": "golden",
        "model_name": m1,
        "format": "hf",
        "golden_track": "all",
        "status": "failed",
        "accuracy_percent": 75.0,
        "scaffold_id": "sc_gold_1",
    }
    for rid in ("04-12-070000", "04-12-080000"):
        _write_run(
            res_dir, rid, conditions=conds_g, models=[golden_fail_cases]
        )
    res_golden = mgr.compare_runs(["04-12-070000", "04-12-080000"])
    assert res_golden["comparable"] is True
    assert res_golden["failure_diffs"] == []


def test_api_and_plugin_artifact_store_compare_compatibility(tmp_path):
    res_dir, mgr, client, hdrs = _api_client(tmp_path)
    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[_cond("evals", "sc_1", pinned={"decode": {"t": 0.0}})],
        models=[_eval_rec("mmlu", scaffold_id="sc_1")],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[_cond("evals", "sc_2", pinned={"decode": {"t": 0.3}})],
        models=[_eval_rec("mmlu", scaffold_id="sc_2")],
    )
    _write_run(
        res_dir,
        "04-12-030000",
        conditions=[_cond("evals", "sc_3", pinned={"decode": {"t": 0.8}})],
        failures=[_fail_rec("mmlu")],
    )

    with client:
        resp = client.get(
            "/api/runs/compare?run_ids=04-12-010000,04-12-020000,04-12-030000",
            headers=hdrs,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["comparable"] is False
        assert {"scaffold_id", "decode", "failed_record"} <= set(
            body["divergences"]
        )
        assert body["scaffold_diffs"][0]["values_by_run"]["decode"] == {
            "04-12-010000": {"t": 0.0},
            "04-12-020000": {"t": 0.3},
            "04-12-030000": {"t": 0.8},
        }
        assert body["failure_diffs"][0]["statuses"] == {
            "04-12-010000": "completed",
            "04-12-020000": "completed",
            "04-12-030000": "failed",
        }

    class _PluginArtifacts:
        def status(self) -> Dict[str, Any]:
            return {"enabled": False}

        def list_runs(self) -> List[Dict[str, Any]]:
            return mgr.list_runs()

        def get_run_detail(self, run_id: str) -> Optional[Dict[str, Any]]:
            return mgr.get_run_detail(run_id)

        def get_run_traces(
            self,
            run_id: str,
            suite: str,
            *,
            model: Optional[str] = None,
            offset: int = 0,
            limit: int = 50,
        ) -> Dict[str, Any]:
            return mgr.get_run_traces(
                run_id, suite, model=model, offset=offset, limit=limit
            )

        def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
            return mgr.compare_runs(run_ids)

        def sync_run(self, run_dir: Path, **kwargs: Any) -> Dict[str, Any]:
            return {"status": "skipped"}

        def open_artifact(self, run_id: str, rel_path: str) -> ArtifactStream:
            raise FileNotFoundError(rel_path)

    _, _, plugin_client, p_hdrs = _api_client(
        tmp_path, providers=ProviderBundle(artifacts=_PluginArtifacts())
    )
    with plugin_client:
        p_resp = plugin_client.get(
            "/api/runs/compare?run_ids=04-12-010000,04-12-020000",
            headers=p_hdrs,
        )
        assert p_resp.status_code == 200
        assert p_resp.json()["comparable"] is False
        assert "decode" in p_resp.json()["divergences"]


def test_multiple_failures_partial_formats_and_coarse_eval_crash(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    m1 = "google/gemma-4-E4B-it"
    conds = [
        _cond("evals", "sc_hf", model=m1, fmt="hf"),
        _cond("evals", "sc_gguf", model=m1, fmt="gguf"),
    ]
    ok_hf = _eval_rec("mmlu", scaffold_id="sc_hf")
    ok_gguf = {**_eval_rec("mmlu", scaffold_id="sc_gguf"), "format": "gguf"}
    fail_gguf = _fail_rec(
        "mmlu",
        format="gguf",
        status="skipped",
        failure_kind="infra_required",
        error=None,
        skip_reason="missing llama-server",
    )

    _write_run(
        res_dir, "04-12-010000", conditions=conds, models=[ok_hf, ok_gguf]
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=conds,
        models=[{**ok_hf, "run_shape": {"temperature": 0.2}}],
        failures=[fail_gguf],
    )
    res_fmt = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res_fmt["comparable"] is False
    assert {"failed_record", "temperature"} <= set(res_fmt["divergences"])
    assert len(res_fmt["failure_diffs"]) == 1
    fd = res_fmt["failure_diffs"][0]
    assert fd["format"] == "gguf"
    assert fd["statuses"] == {
        "04-12-010000": "completed",
        "04-12-020000": "failed",
    }
    assert fd["failures"]["04-12-020000"]["skip_reason"] == (
        "missing llama-server"
    )
    assert fd["failures"]["04-12-020000"]["format"] == "gguf"

    # Duplicate failure records on identical identity are preserved
    _write_run(
        res_dir,
        "04-12-030000",
        conditions=[_cond("evals", "sc_hf", model=m1, fmt="hf")],
        failures=[
            _fail_rec("mmlu", error="fail-1"),
            _fail_rec("mmlu", error="fail-2"),
        ],
    )
    res_dup = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_dup["comparable"] is False
    assert len(res_dup["failure_diffs"]) == 2

    # Coarse _failed_record omitting thinking matches completed thinking suite
    _write_run(
        res_dir,
        "04-12-040000",
        conditions=[_cond("evals", "sc_thk", model=m1, fmt="hf")],
        models=[_eval_rec("gpqa", thinking=True, scaffold_id="sc_thk")],
    )
    _write_run(
        res_dir,
        "04-12-050000",
        conditions=[_cond("evals", "sc_thk", model=m1, fmt="hf")],
        failures=[_fail_rec("gpqa", error="server crashed before start")],
    )
    res_coarse = mgr.compare_runs(["04-12-040000", "04-12-050000"])
    assert res_coarse["comparable"] is False
    assert "failed_record" in res_coarse["divergences"]
    assert res_coarse["failure_diffs"][0]["statuses"] == {
        "04-12-040000": "completed",
        "04-12-050000": "failed",
    }


def test_comparison_does_not_reuse_an_already_paired_result(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    first, second, third = "04-12-010000", "04-12-020000", "04-12-030000"
    common = _eval_rec("mmlu")
    other = {**common, "model_name": "second-model"}
    crash = _fail_rec("mmlu", model_name=other["model_name"])
    _write_run(res_dir, first, models=[common])
    _write_run(res_dir, second, models=[common], failures=[crash])
    _write_run(res_dir, third, models=[common, other])

    # The common result is already paired. It cannot also stand in for
    # second-model in the first run, even if the crash has no run shape.
    orders = ([first, second], [first, second, third], [third, second, first])
    for ids in orders:
        result = mgr.compare_runs(ids)
        (failure,) = result["failure_diffs"]
        assert failure["model"] == "second-model"
        assert failure["statuses"][first] == "missing"
        assert failure["statuses"][second] == "failed"
        if third in ids:
            assert failure["statuses"][third] == "completed"


def test_coarse_crash_matches_same_subject_in_either_order(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    first, second, third = "04-12-010000", "04-12-020000", "04-12-030000"
    _write_run(res_dir, first, models=[_eval_rec("mmlu")])
    _write_run(res_dir, second, models=[], failures=[_fail_rec("mmlu")])
    _write_run(res_dir, third, models=[_eval_rec("mmlu", thinking=True)])

    for ids in ([first, second, third], [second, first, third]):
        (failure,) = mgr.compare_runs(ids)["failure_diffs"]
        assert failure["statuses"] == {
            first: "completed",
            second: "failed",
            third: "completed",
        }


def test_duplicate_run_ids_cannot_certify_a_comparison(tmp_path):
    _write_run(tmp_path, "r1", models=[_eval_rec("mmlu")])
    mgr = GcsSyncManager(tmp_path)
    result = mgr.compare_runs(["r1", "r1"])
    assert result["comparable"] is False
    assert "duplicate_run_id" in result["divergences"]
    aliased = mgr.compare_runs(["r1", "r2"], entries=result["runs"])
    assert "duplicate_run_id" in aliased["divergences"]


@pytest.mark.parametrize("first_has_id", [True, False])
def test_each_suite_needs_scaffold_evidence(tmp_path, first_has_id):
    for rid in ("r1", "r2"):
        other = _eval_rec("gpqa")
        if rid == "r2" or not first_has_id:
            del other["scaffold_id"]
        _write_run(tmp_path, rid, models=[_eval_rec("mmlu"), other])
    result = GcsSyncManager(tmp_path).compare_runs(["r1", "r2"])
    assert result["comparable"] is False
    assert "missing_scaffold_id" in result["divergences"]
    assert len(result["runs"]) == 2


@pytest.mark.parametrize(
    "conditions",
    [
        [_cond("serving", "s")],
        [_cond("evals", "s", model="other/model")],
        [_cond("evals", "s", fmt="gguf")],
        [{**_cond("evals", "s"), "eval_name": "mmlu"}],
        [
            _cond(
                "evals", "s", pinned={"dataset_snapshot": {"evals": ["mmlu"]}}
            )
        ],
        [_cond("evals", "s"), _cond("evals", "other")],
    ],
)
def test_unrelated_or_ambiguous_conditions_cannot_cover_a_row(
    tmp_path, conditions
):
    record = _eval_rec("gpqa")
    del record["scaffold_id"]
    for rid in ("r1", "r2"):
        _write_run(tmp_path, rid, conditions=conditions, models=[record])
    result = GcsSyncManager(tmp_path).compare_runs(["r1", "r2"])
    assert result["comparable"] is False
    assert "missing_scaffold_id" in result["divergences"]


def test_aligned_conditions_fill_only_missing_record_ids(tmp_path):
    for rid in ("r1", "r2"):
        record = _eval_rec("gpqa")
        if rid == "r2":
            del record["scaffold_id"]
        _write_run(
            tmp_path,
            rid,
            models=[record],
            conditions=[_cond("evals", "sc_eval_1")],
        )
    result = GcsSyncManager(tmp_path).compare_runs(["r1", "r2"])
    assert result["comparable"] is True
    assert "scaffold_id" not in result["runs"][1]["summary"]["models"][0]


def test_each_aligned_condition_needs_its_own_scaffold(tmp_path):
    for rid in ("r1", "r2"):
        _write_run(
            tmp_path,
            rid,
            models=[],
            conditions=[_cond("serving", "s"), {"pillar": "golden"}],
        )
    result = GcsSyncManager(tmp_path).compare_runs(["r1", "r2"])
    assert result["comparable"] is False
    assert "missing_scaffold_id" in result["divergences"]


def test_blank_scaffolds_are_missing_even_with_matching_records(tmp_path):
    for rid in ("r1", "r2"):
        _write_run(tmp_path, rid, models=[_eval_rec("gpqa", scaffold_id=" ")])
    result = GcsSyncManager(tmp_path).compare_runs(["r1", "r2"])
    assert result["comparable"] is False
    assert result["divergences"] == ["missing_scaffold_id"]
