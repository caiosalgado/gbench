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

"""Unit tests for final report, console table, CSV, LogManager, and preflight clarity."""

import csv
import json
from pathlib import Path

from gbench import cli, smoke
from gbench.core.config import BenchmarkConfig
from gbench.runners.eval_suites import fleurs_asr, librispeech_asr
from gbench.utils.log_manager import LogManager


def test_eval_subtotal_uses_effective_n_for_excluded_harness_errors(capsys):
    res = {
        "benchmark_type": "eval",
        "eval_name": "wildguard",
        "model_short": "gemma-4-E2B-it",
        "format": "remote-endpoint",
        "thinking": False,
        "status": "completed_with_errors",
        "status_reason": "1 judge call failed; excluded from score",
        "total_questions": 5,
        "effective_n": 4,
        "correct_answers": 4,
        "accuracy": 100.0,
    }
    cli.print_results_summary([res], BenchmarkConfig())
    out = capsys.readouterr().out
    assert "status: completed_with_errors (1 judge call failed; excluded from score)" in out
    assert "Pillar Subtotal" in out
    subtotal_line = next(l for l in out.splitlines() if "Pillar Subtotal" in l)
    assert "4" in subtotal_line and "100.00%" in subtotal_line
    assert "80.00%" not in subtotal_line
    assert "All 1 configurations passed" not in out
    assert "Eval suite(s) completed with errors: wildguard" in out


def test_asr_category_accuracy_and_score_cell_preserve_lower_is_better_polarity(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(fleurs_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(
        fleurs_asr,
        "_load_fleurs_samples",
        lambda limit=None, **_kw: (
            [
                ([{"role": "user", "content": "a"}], "hello world", {"category": "en_us", "lang": "en_us"}),
                ([{"role": "user", "content": "b"}], "bonjour monde", {"category": "fr_fr", "lang": "fr_fr"}),
            ],
            {"en_us": 1, "fr_fr": 1},
        ),
    )
    monkeypatch.setattr(
        fleurs_asr,
        "run_eval_suite",
        lambda **kw: {
            "benchmark_type": "eval",
            "eval_name": "fleurs_asr",
            "model_name": "m",
            "model_short": "m",
            "format": "remote-endpoint",
            "status": "success",
            "total_questions": 2,
            "correct_answers": 1,
            "accuracy": 50.0,
            "category_accuracy": {
                "en_us": {"total": 1, "correct": 1, "accuracy": 100.0},
                "fr_fr": {"total": 1, "correct": 0, "accuracy": 0.0},
            },
            "sample_traces": [
                {"category": "en_us", "gold_answer": "hello world", "response_text": "hello world"},
                {"category": "fr_fr", "gold_answer": "bonjour monde", "response_text": "bonjour"},
            ],
        },
    )
    res = fleurs_asr.run_fleurs_asr("m", "http://127.0.0.1:8000/v1", concurrency=1)
    assert res["higher_is_better"] is False
    assert res["category_accuracy"]["en_us"]["accuracy"] == 0.0
    assert res["category_accuracy"]["fr_fr"]["accuracy"] == 50.0
    assert res["category_accuracy"]["en_us"]["higher_is_better"] is False
    assert cli._category_cells(res["category_accuracy"]["en_us"], res) == ("-", 0.0)
    assert "% er" in cli._score_cell(res["accuracy"], res)

    csv_path = cli._save_eval_summary_csv(tmp_path, [res], [], [], {})
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    overall = next(r for r in rows if r["Subcategory"] == "OVERALL")
    en_row = next(r for r in rows if r["Subcategory"] == "en_us")
    assert "lower=better" in overall["Metric"]
    assert "lower=better" in en_row["Metric"]
    assert en_row["Correct"] == "-"


def test_csv_scalar_category_inherits_metric_without_suite_counts(tmp_path):
    result = {
        "eval_name": "local_asr", "metric": "wer", "higher_is_better": False,
        "total_questions": 20, "accuracy": 15.0, "category_accuracy": {"short": 7.5},
    }
    path = cli._save_eval_summary_csv(tmp_path, [result], [], [], {})
    with path.open(encoding="utf-8") as f:
        overall, short = csv.DictReader(f)
    assert overall["Questions"] == "20"
    assert short["Accuracy (%)"] == "7.50"
    assert short["Metric"] == "wer (lower=better)"
    assert short["Questions"] == short["Effective N"] == short["Correct"] == "-"


def test_csv_boolean_category_is_not_a_numeric_score(tmp_path):
    result = {"eval_name": "local", "category_accuracy": {"a": True, "b": False}}
    path = cli._save_eval_summary_csv(tmp_path, [result], [], [], {})
    with path.open(encoding="utf-8") as f:
        _, a, b = csv.DictReader(f)
    assert a["Accuracy (%)"] == b["Accuracy (%)"] == "-"


def test_summary_mixes_scalar_and_counted_categories(capsys, tmp_path, monkeypatch):
    from gbench.runners.eval_suites import CUSTOM_PILLARS

    monkeypatch.setitem(CUSTOM_PILLARS, "local_suite", "Local")
    results = [{
        "benchmark_type": "eval", "eval_name": name, "model_short": "m",
        "format": "remote-endpoint", "status": "success", "total_questions": 8,
        "correct_answers": 2, "accuracy": 25.0,
        "category_accuracy": {
            "score_only": 0.0,
            "counted": {"total": 4, "correct": 2, "accuracy": 50.0},
        },
    } for name in ("mmlu", "local_suite")]
    cli.print_results_summary(results, BenchmarkConfig(results_dir=str(tmp_path)))
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert lines.count("- score_only - - 0.00%") == 2
    assert lines.count("- counted 4 2 50.00%") == 2


def test_librispeech_category_accuracy_uses_wer_not_exact_match(monkeypatch):
    monkeypatch.setattr(librispeech_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(
        librispeech_asr,
        "_load_librispeech_samples",
        lambda limit=None, **_kw: (
            [
                ([{"role": "user", "content": "a"}], "hello world", {"category": "test_clean", "split": "clean"}),
                ([{"role": "user", "content": "b"}], "foo bar", {"category": "test_other", "split": "other"}),
            ],
            {"clean": 1, "other": 1},
        ),
    )
    monkeypatch.setattr(
        librispeech_asr,
        "run_eval_suite",
        lambda **kw: {
            "benchmark_type": "eval",
            "eval_name": "librispeech_asr",
            "model_name": "m",
            "status": "success",
            "total_questions": 2,
            "correct_answers": 1,
            "accuracy": 50.0,
            "sample_traces": [
                {"category": "test_clean", "gold_answer": "hello world", "response_text": "hello world"},
                {"category": "test_other", "gold_answer": "foo bar", "response_text": "foo baz"},
            ],
        },
    )
    res = librispeech_asr.run_librispeech_asr("m", "http://127.0.0.1:8000/v1", concurrency=1)
    assert res["category_accuracy"]["test_clean"]["accuracy"] == 0.0
    assert res["category_accuracy"]["test_other"]["accuracy"] == 50.0
    assert res["category_accuracy"]["test_clean"]["higher_is_better"] is False


def test_csv_includes_reason_metric_and_attempts_columns(tmp_path):
    ok_res = {
        "eval_name": "gpqa",
        "model_short": "m",
        "format": "hf",
        "status": "success",
        "total_questions": 20,
        "effective_n": 2,
        "correct_answers": 10,
        "accuracy": 50.0,
        "eval_limit_plan": {"samples": 2, "attempts_per_sample": 10},
    }
    fail_res = {
        "eval_name": "cybergym",
        "model_short": "m",
        "format": "hf",
        "status": "error",
        "failed": True,
        "failure_kind": "infra_required",
        "error": "[INFRA REQUIRED] cybergym: docker image missing",
    }
    csv_path = cli._save_eval_summary_csv(tmp_path, [ok_res], [fail_res], [], {})
    rows = {r["Eval Suite"]: r for r in csv.DictReader(csv_path.open(encoding="utf-8"))}
    assert rows["GPQA"]["Attempts"] == "10"
    assert "higher=better" in rows["GPQA"]["Metric"]
    assert rows["CYBERGYM"]["Status"] == "infra_required"
    assert "docker image missing" in rows["CYBERGYM"]["Reason"]


def test_table_headers_units_format_width_na_text_and_run_summary_banner(capsys):
    serv = {
        "benchmark_type": "serving",
        "model_short": "m",
        "campaign": "chat-like",
        "input_length": 128,
        "ttft_p50_ms": 10.0,
        "tpot_p50_ms": 5.0,
        "itl_p50_ms": 5.0,
    }
    thr = {
        "benchmark_type": "throughput",
        "model_short": "m",
        "campaign": "chat-like",
        "input_length": 128,
        "output_length": 512,
        "output_tokens_per_second_mean": 500.0,
        "output_tokens_per_second_cv_percent": 1.2,
    }
    qual = {
        "benchmark_type": "quality",
        "model_short": "m",
        "format": "remote-endpoint",
        "gemmaclaw_commit": "abcdef1234",
        "passed_scenarios": 0,
        "total_scenarios": 0,
        "pass_rate": None,
        "status": "completed_with_errors",
    }
    golden = {
        "benchmark_type": "golden",
        "model_short": "m",
        "status": "passed",
        "passed_cases": 10,
        "applicable_tasks": 10,
        "total_tasks": 12,
        "not_applicable_cases": 2,
        "task_results": [
            {"task_id": "t1", "status": "not_applicable", "category": "reasoning"},
            {"task_id": "t2", "status": "not_applicable", "category": "reasoning"},
        ],
        "harness_errors": [],
    }
    cli.print_results_summary([serv, thr, qual, golden], BenchmarkConfig())
    out = capsys.readouterr().out
    assert "TTFT p50(ms)" in out and "TPOT p50(ms)" in out and "ITL p50(ms)" in out
    assert "Status" in out
    assert "remote-endpoint" in out
    assert "not applicable to this model's capabilities" in out
    assert "model lacks the required modality" not in out
    assert "STATISTICAL VALIDATION" in out
    assert "Quality benchmark had errors or withheld pass rate" in out
    assert "All 4 configurations passed" not in out

    # Non-perf run uses RUN SUMMARY instead of STATISTICAL VALIDATION
    cli.print_results_summary([golden], BenchmarkConfig())
    out2 = capsys.readouterr().out
    assert "RUN SUMMARY" in out2
    assert "STATISTICAL VALIDATION" not in out2


def test_log_manager_lists_top_level_result_files(tmp_path):
    lm = LogManager(base_dir=str(tmp_path))
    lm.results_dir.mkdir(parents=True, exist_ok=True)
    (lm.results_dir / "specdec_model.json").write_text("{}", encoding="utf-8")
    (lm.results_dir / "eval_gsm8k_model.json").write_text("{}", encoding="utf-8")
    (lm.results_dir / "golden_model.json").write_text("{}", encoding="utf-8")
    (lm.results_dir / "summary.json").write_text("{}", encoding="utf-8")
    summary = lm.get_summary()
    for name in ("specdec_model.json", "eval_gsm8k_model.json", "golden_model.json", "summary.json"):
        assert name in summary["result_files"]


def test_preflight_disk_check_uses_compact_name(tmp_path):
    deep = tmp_path / "a" / "very" / "deep" / "results" / "directory"
    deep.mkdir(parents=True)
    chk = smoke.check_disk(deep, 1.0)
    assert chk.name == "disk free"
    assert str(deep) in chk.reason


def test_throughput_mm_failure_label_golden_applicable_and_many_categories(capsys, tmp_path):
    thr_mm_fail = {
        "benchmark_type": "throughput_multimodal",
        "model": "org/m",
        "campaign": "chat-like",
        "input_length": 512,
        "output_length": 128,
        "failed": True,
        "error": "oom",
    }
    golden = {
        "benchmark_type": "golden",
        "model_short": "m",
        "status": "passed",
        "passed_cases": 2,
        "applicable_tasks": 2,
        "total_tasks": 3,
        "not_applicable_cases": 1,
        "task_results": [
            {"task_id": "a1", "status": "passed", "category": "multimodal"},
            {"task_id": "a2", "status": "not_applicable", "category": "multimodal"},
            {"task_id": "b1", "status": "passed", "category": "reasoning"},
        ],
        "harness_errors": [],
    }
    many_cats = {f"cat_{i:02d}": {"total": 2, "correct": 1, "accuracy": 50.0} for i in range(30)}
    eval_many = {
        "benchmark_type": "eval",
        "eval_name": "mmlu",
        "model_short": "m",
        "format": "remote-endpoint",
        "thinking": False,
        "total_questions": 60,
        "correct_answers": 30,
        "accuracy": 50.0,
        "category_accuracy": many_cats,
    }
    rows = cli.golden_category_breakdown(golden["task_results"])
    mm_row = next(r for r in rows if r["category"] == "multimodal")
    assert mm_row["applicable"] == 1 and mm_row["total"] == 2 and mm_row["na"] == 1

    cfg = BenchmarkConfig(results_dir=str(tmp_path))
    cli.print_results_summary([thr_mm_fail, golden, eval_many], cfg)
    out = capsys.readouterr().out
    assert "MM" in out and "FAILED" in out
    assert "- multimodal" in out
    # Category breakdown must show passed/applicable (1/1), not passed/total (1/2)
    mm_line = next(line for line in out.splitlines() if "- multimodal" in line)
    assert "1/1" in mm_line and "1/2" not in mm_line
    assert "(30 categories - see eval_summary.csv)" in out


def test_audio_runners_exported_in_eval_suites_all():
    from gbench.runners import eval_suites

    for sym in (
        "run_fleurs_asr",
        "run_librispeech_asr",
        "run_mmau",
        "run_spoken_squad",
    ):
        assert sym in eval_suites.__all__
        assert hasattr(eval_suites, sym)


def test_union_runs_propagates_metadata_and_cwe_count(tmp_path):
    from gbench.merge import union_runs

    s1 = tmp_path / "run1"
    s2 = tmp_path / "run2"
    out = tmp_path / "pool-out"
    s1.mkdir()
    s2.mkdir()
    (s1 / "metadata.json").write_text(
        json.dumps({
            "host": "eval-host-1",
            "models": ["google/gemma-4-E2B-it"],
            "tags": ["sweep", "safety"],
            "benchmark_mode": "evals only",
            "timestamp": "12-21-010000",
        }),
        encoding="utf-8",
    )
    (s2 / "metadata.json").write_text(
        json.dumps({
            "host": "eval-host-1",
            "models": ["google/gemma-4-E2B-it"],
            "tags": ["sweep", "safety"],
            "benchmark_mode": "evals only",
            "timestamp": "12-21-010005",
        }),
        encoding="utf-8",
    )
    (s1 / "eval_harmbench_gemma-4-E2B-it_remote-endpoint.json").write_text(
        json.dumps({
            "benchmark_type": "eval",
            "eval_name": "harmbench",
            "model_name": "google/gemma-4-E2B-it",
            "model_short": "gemma-4-E2B-it",
            "format": "remote-endpoint",
            "status": "success",
            "accuracy": 95.0,
            "correct_answers": 19,
            "total_questions": 20,
        }),
        encoding="utf-8",
    )
    (s2 / "eval_cimemories_gemma-4-E2B-it_remote-endpoint.json").write_text(
        json.dumps({
            "benchmark_type": "eval",
            "eval_name": "cimemories",
            "model_name": "google/gemma-4-E2B-it",
            "model_short": "gemma-4-E2B-it",
            "format": "remote-endpoint",
            "status": "completed_with_errors",
            "accuracy": 30.8,
            "correct_answers": 66,
            "total_questions": 100,
        }),
        encoding="utf-8",
    )
    union_runs([s1, s2], out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert summary["total_configurations"] == 2
    assert summary["successful_configurations"] == 2
    assert summary["failed_configurations"] == 0
    assert summary["completed_with_errors_configurations"] == 1
    assert meta["host"] == "eval-host-1"
    assert meta["models"] == ["google/gemma-4-E2B-it"]
    assert meta["tags"] == ["sweep", "safety"]
    assert meta["benchmark_mode"] == "evals only"
    assert meta["timestamp"] == "12-21-010000"


def test_union_runs_fallback_benchmark_mode_without_child_metadata(tmp_path):
    from gbench.merge import union_runs

    s1 = tmp_path / "run_no_meta"
    out = tmp_path / "pool-fallback"
    s1.mkdir()
    (s1 / "eval_harmbench_gemma-4-E2B-it_remote-endpoint.json").write_text(
        json.dumps({
            "benchmark_type": "eval",
            "eval_name": "harmbench",
            "model_name": "google/gemma-4-E2B-it",
            "model_short": "gemma-4-E2B-it",
            "format": "remote-endpoint",
            "status": "success",
            "accuracy": 95.0,
            "correct_answers": 19,
            "total_questions": 20,
        }),
        encoding="utf-8",
    )
    union_runs([s1], out)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["benchmark_mode"] == "evals only"
