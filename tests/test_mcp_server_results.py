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

"""gbench-mcp's view of a results directory (gbench/mcp_server/results.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from gbench.mcp_server.results import Results


def _eval(name: str, accuracy: float | None, **extra: Any) -> Dict[str, Any]:
    return {
        "benchmark_type": "eval",
        "eval_name": name,
        "model_name": "org/model-a",
        "format": "hf",
        "thinking": False,
        "accuracy": accuracy,
        "status": "success",
        "scaffold_id": "sc_1",
        "run_shape": {"temperature": 0.0},
        **extra,
    }


def _failure(name: str) -> Dict[str, Any]:
    """What cli.py records for a suite that did not run."""
    return _eval(
        name,
        None,
        status="error",
        failed=True,
        error="[INFRA REQUIRED] no image",
        accuracy_withheld_reason="the suite did not run",
    )


def _write_run(root: Path, run_id: str, records, failures=(), **meta) -> None:
    run = root / run_id
    run.mkdir()
    metadata = {
        "timestamp": run_id,
        "models": ["org/model-a"],
        "gbench": {"commit": "sha-1"},
        **meta,
    }
    (run / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    summary = {"models": list(records), "failures": list(failures)}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


@pytest.fixture
def results(tmp_path: Path) -> Results:
    _write_run(tmp_path, "05-01-100000", [_eval("gsm8k", 71.0)])
    _write_run(
        tmp_path,
        "05-02-100000",
        [_eval("gsm8k", 74.0)],
        [_failure("bigcodebench")],
    )
    _write_run(
        tmp_path, "05-03-100000", [], [_failure("lcb")], models=["org/b"]
    )
    return Results(tmp_path)


def _ids(listing: Dict[str, Any]) -> list[str]:
    return [run["run_id"] for run in listing["runs"]]


def test_runs_are_listed_newest_first(results):
    listing = results.list_runs()
    assert _ids(listing) == ["05-03-100000", "05-02-100000", "05-01-100000"]
    assert listing["total"] == 3


def test_runs_are_paged(results):
    page = results.list_runs(limit=1, offset=1)
    assert _ids(page) == ["05-02-100000"]
    assert page["total"] == 3


def test_a_failed_suite_is_listed_apart_and_can_be_found(results):
    run = results.list_runs(suite="bigcodebench")["runs"][0]
    assert run["suites"] == ["gsm8k"]
    assert run["failed_suites"] == ["bigcodebench"]
    assert run["statuses"] == {"success": 1, "error": 1}


def test_runs_filter_by_part_of_a_model_name(results):
    assert _ids(results.list_runs(model="MODEL-A")) == [
        "05-02-100000",
        "05-01-100000",
    ]
    assert results.list_runs(model="nope")["total"] == 0


def test_a_missing_results_directory_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="does not exist") as exc:
        Results(tmp_path / "nope").list_runs()
    assert str(tmp_path) not in str(exc.value)


def test_malformed_run_files_are_ignored_or_reported_as_incomplete(tmp_path):
    run = tmp_path / "bad-json"
    run.mkdir()
    (run / "summary.json").write_text("not json", encoding="utf-8")
    [listed] = Results(tmp_path).list_runs()["runs"]
    assert listed["has_summary"] is False
    assert Results(tmp_path).get_run_summary("bad-json")["records"] == []


def test_malformed_nested_summary_and_metadata_are_safe(tmp_path):
    run = tmp_path / "bad-shape"
    run.mkdir()
    (run / "summary.json").write_text(
        json.dumps({"models": {"unexpected": "shape"}, "failures": None}),
        encoding="utf-8",
    )
    (run / "metadata.json").write_text(
        json.dumps({"conditions": {"unexpected": "shape"}}), encoding="utf-8"
    )
    summary = Results(tmp_path).get_run_summary("bad-shape")
    assert summary["records"] == []
    assert summary["conditions"] == []


@pytest.mark.parametrize(
    "metadata",
    [
        {"gbench": "unknown"},
        {"conditions": [{"scaffold": "unknown"}]},
        {"conditions": [{"subject": ["unknown"]}]},
    ],
)
def test_bad_provenance_does_not_hide_valid_results(tmp_path, metadata):
    _write_run(tmp_path, "mixed", [_eval("gsm8k", 71.0)], **metadata)
    summary = Results(tmp_path).get_run_summary("mixed")
    assert summary["gbench_dirty"] is None
    [record] = summary["records"]
    assert record["config"]["eval_name"] == "gsm8k"


def test_run_summary_and_comparison_agree_on_flat_condition_ids(tmp_path):
    condition = {
        "pillar": "serving",
        "scaffold_id": "sc_9",
        "subject_id": "sb_9",
    }
    record = {"benchmark_type": "serving", "batch_size": 1}
    for name in ("a", "b"):
        _write_run(tmp_path, name, [record], conditions=[condition])
    runs = Results(tmp_path)
    [actual] = runs.get_run_summary("a")["conditions"]
    assert runs.compare_runs(["a", "b"])["scaffold_ids"] == [
        actual["scaffold_id"]
    ]
    assert actual["subject_id"] == "sb_9"


def test_malformed_specdec_entries_do_not_hide_other_records(tmp_path):
    malformed = {
        "benchmark_type": "specdec",
        "eval_name": "malformed",
        "runs": [
            None,
            {"overall": ["not", "a", "mapping"]},
        ],
    }
    _write_run(tmp_path, "mixed", [malformed, _eval("gsm8k", 71.0)])
    [record] = Results(tmp_path).get_run_summary("mixed")["records"]
    assert record["config"]["eval_name"] == "gsm8k"


def test_metadata_and_summary_symlinks_outside_results_are_not_read(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / "metadata.json").write_text(
        json.dumps({"models": ["secret/model"], "gbench": {"commit": "x"}}),
        encoding="utf-8",
    )
    (outside / "summary.json").write_text(
        json.dumps({"models": [_eval("private-suite", 99.0)]}),
        encoding="utf-8",
    )
    run = tmp_path / "linked"
    run.mkdir()
    (run / "metadata.json").symlink_to(outside / "metadata.json")
    (run / "summary.json").symlink_to(outside / "summary.json")
    summary = Results(tmp_path).get_run_summary("linked")
    assert summary["models"] == []
    assert summary["records"] == []
    assert summary["gbench_commit"] is None


def test_a_run_without_a_summary_says_so(tmp_path):
    (tmp_path / "05-04-100000").mkdir()
    (tmp_path / "05-04-100000" / "metadata.json").write_text("{}")
    [run] = Results(tmp_path).list_runs()["runs"]
    assert run["has_summary"] is False


def test_a_run_summary_includes_its_failures(results):
    out = results.get_run_summary("05-02-100000")
    assert out["gbench_commit"] == "sha-1"
    ok, failed = out["records"]
    assert ok["metrics"][0]["value"] == 74.0
    assert failed["failed"] is True
    assert failed["config"]["eval_name"] == "bigcodebench"
    assert failed["metrics"][0]["value"] is None
    assert failed["reason"] == "[INFRA REQUIRED] no image"


def test_timeout_keeps_the_budget_and_the_withheld_score_reason(tmp_path):
    # The runner puts the budget and the retry hint in skip_reason.
    timeout = _eval(
        "gsm8k",
        None,
        status="timeout",
        failed=True,
        skip_reason="exceeded the 60s budget (raise --suite-timeout)",
        accuracy_withheld_reason="the suite hit its wall-clock budget",
    )
    _write_run(tmp_path, "a", [], [timeout])
    _write_run(tmp_path, "b", [_eval("gsm8k", 71.0)])
    results = Results(tmp_path)
    [record] = results.get_run_summary("a")["records"]
    [row] = results.compare_runs(["a", "b"])["rows"]
    for result in (record, row["cells"][0]):
        assert result["reason"] == timeout["skip_reason"]
        [score] = result["metrics"]
        assert score["value"] is None
        assert score["withheld_reason"] == timeout["accuracy_withheld_reason"]


def test_a_failed_golden_verdict_is_not_a_harness_failure(tmp_path):
    verdict = {
        "benchmark_type": "golden",
        "status": "failed",
        "accuracy_percent": 90.9,
        "model_name": "org/model-a",
    }
    _write_run(tmp_path, "golden", [verdict])
    [record] = Results(tmp_path).get_run_summary("golden")["records"]
    assert record["status"] == "failed"
    assert record["failed"] is False


def test_a_run_summary_gives_the_ids_its_conditions_hold(tmp_path):
    condition = {
        "pillar": "serving",
        "model": "org/model-a",
        "format": "hf",
        "scaffold": {"scaffold_id": "sc_9", "pinned": {"load": "big"}},
        "subject": {"subject_id": "sb_9", "covers": []},
    }
    record = {"benchmark_type": "serving", "batch_size": 1}
    _write_run(tmp_path, "a", [record], conditions=[condition])
    out = Results(tmp_path).get_run_summary("a")
    assert out["conditions"] == [
        {
            "pillar": "serving",
            "model": "org/model-a",
            "format": "hf",
            "scaffold_id": "sc_9",
            "subject_id": "sb_9",
        }
    ]


def test_a_run_summary_filters_by_suite_and_type(results):
    def names(**filters):
        out = results.get_run_summary("05-02-100000", **filters)
        return [r["config"]["eval_name"] for r in out["records"]]

    assert names(name="gsm8k") == ["gsm8k"]
    assert names(benchmark_type="eval") == ["gsm8k", "bigcodebench"]
    assert names(benchmark_type="serving") == []


@pytest.mark.parametrize("run_id", ["06-01-000000", "../etc", "a/b", ""])
def test_an_unknown_or_unsafe_run_id_is_an_error(results, run_id):
    with pytest.raises(ValueError):
        results.get_run_summary(run_id)


def _serving(batch: int, rate: float) -> Dict[str, Any]:
    return {
        "benchmark_type": "serving",
        "model_name": "org/model-a",
        "format": "hf",
        "batch_size": batch,
        "output_throughput": rate,
        "scaffold_id": "sc_1",
    }


def test_two_models_under_one_scaffold_share_a_row(tmp_path):
    _write_run(tmp_path, "a", [_eval("gsm8k", 71.0)])
    _write_run(tmp_path, "b", [_eval("gsm8k", 74.0, model_name="org/b")])
    out = Results(tmp_path).compare_runs(["a", "b"])
    assert out["comparable"] is True, out["divergences"]
    [row] = out["rows"]
    assert [
        (c["run_id"], c["subject"]["model"], c["metrics"][0]["value"])
        for c in row["cells"]
    ] == [("a", "org/model-a", 71.0), ("b", "org/b", 74.0)]


def test_all_models_for_one_suite_are_kept_in_comparison_rows(tmp_path):
    records_a = [
        _eval("mmlu", 71.0, model_name="org/a"),
        _eval("mmlu", 72.0, model_name="org/b"),
    ]
    records_b = [
        _eval("mmlu", 73.0, model_name="org/a"),
        _eval("mmlu", 74.0, model_name="org/b"),
    ]
    _write_run(tmp_path, "a", records_a)
    _write_run(tmp_path, "b", records_b)
    [row] = Results(tmp_path).compare_runs(["a", "b"])["rows"]
    assert [
        (cell["run_id"], cell["subject"]["model"], cell["metrics"][0]["value"])
        for cell in row["cells"]
    ] == [
        ("a", "org/a", 71.0),
        ("a", "org/b", 72.0),
        ("b", "org/a", 73.0),
        ("b", "org/b", 74.0),
    ]


def test_every_batch_size_and_format_keeps_its_result(tmp_path):
    for run_id, rate in (("a", 100.0), ("b", 110.0)):
        gguf = _eval("gsm8k", 60.0, format="gguf")
        records = [_serving(b, rate * b) for b in (1, 8, 32)]
        _write_run(tmp_path, run_id, [*records, _eval("gsm8k", 71.0), gguf])
    rows = Results(tmp_path).compare_runs(["a", "b"])["rows"]
    assert [r["config"].get("batch_size") for r in rows] == [
        "1",
        "8",
        "32",
        None,
    ]
    assert [c["subject"]["format"] for c in rows[3]["cells"]] == [
        "hf",
        "gguf",
        "hf",
        "gguf",
    ]


def test_another_scaffold_is_not_comparable(tmp_path):
    _write_run(tmp_path, "a", [_eval("gsm8k", 71.0)])
    _write_run(tmp_path, "b", [_eval("gsm8k", 74.0, scaffold_id="sc_2")])
    out = Results(tmp_path).compare_runs(["a", "b"])
    assert out["comparable"] is False
    assert "scaffold_id" in out["divergences"]


def test_the_filters_do_not_change_the_verdict(results):
    runs = ["05-01-100000", "05-02-100000"]
    out = results.compare_runs(runs, name="gsm8k")
    assert len(out["rows"]) == 1
    assert out["comparable"] is False, "bigcodebench failed in one run"


def test_compare_reads_the_results_index_once(results, monkeypatch):
    original = results._index.list_runs
    calls = 0

    def counted():
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(results._index, "list_runs", counted)
    results.compare_runs(["05-01-100000", "05-02-100000"])
    assert calls == 1


@pytest.mark.parametrize(
    "run_ids",
    [
        [],
        ["05-01-100000"],
        ["05-01-100000"] * 2,
        ["05-01-100000", "%30%35%2D%30%31%2D%31%30%30%30%30%30"],
    ],
)
def test_a_comparison_needs_two_different_runs(results, run_ids):
    with pytest.raises(ValueError, match="two or more different"):
        results.compare_runs(run_ids)


def test_filtered_comparison_checks_uncovered_suites(tmp_path):
    uncovered = _eval("gpqa", 60.0)
    del uncovered["scaffold_id"]
    for rid in ("a", "b"):
        _write_run(tmp_path, rid, [_eval("gsm8k", 72.0), uncovered])
    result = Results(tmp_path).compare_runs(["a", "b"], name="gsm8k")
    assert len(result["rows"]) == 1
    assert result["comparable"] is False
    assert "missing_scaffold_id" in result["divergences"]
