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

"""gbench-mcp's headline metrics (gbench/mcp_server/metrics.py)."""

from __future__ import annotations

from gbench.mcp_server.metrics import record_metrics, specdec_metrics


def test_an_eval_score_defaults_to_higher_is_better():
    rec = {"benchmark_type": "eval", "eval_name": "gsm8k", "accuracy": 71.0}
    assert record_metrics(rec) == [
        {
            "name": "accuracy",
            "value": 71.0,
            "unit": "accuracy_pct",
            "higher_is_better": True,
        }
    ]


def test_an_error_rate_says_that_lower_is_better():
    rec = {
        "benchmark_type": "eval",
        "accuracy": 4.1,
        "metric": "wer_pct",
        "higher_is_better": False,
    }
    [metric] = record_metrics(rec)
    assert metric["unit"] == "wer_pct"
    assert metric["higher_is_better"] is False


def test_a_withheld_score_is_null_with_its_reason():
    rec = {
        "benchmark_type": "eval",
        "accuracy": None,
        "accuracy_withheld_reason": "the suite did not run",
        "error": "[INFRA REQUIRED] no image",
    }
    [metric] = record_metrics(rec)
    assert metric["value"] is None
    assert metric["withheld_reason"] == "the suite did not run"


def test_a_score_of_zero_is_not_withheld():
    [metric] = record_metrics({"benchmark_type": "quality", "pass_rate": 0.0})
    assert metric["value"] == 0.0
    assert "withheld_reason" not in metric


def test_the_golden_score_is_its_accuracy_percent():
    [metric] = record_metrics(
        {"benchmark_type": "golden", "accuracy_percent": 90.9}
    )
    assert (metric["name"], metric["value"]) == ("accuracy_percent", 90.9)


def _named(rec):
    return {m["name"]: m["value"] for m in record_metrics(rec)}


def test_serving_reports_throughput_and_latency():
    rec = {
        "benchmark_type": "serving",
        "output_throughput_mean": 700.0,
        "output_throughput": 699.0,
        "request_throughput": 5.5,
        "median_ttft_ms": 12.0,
        "median_tpot_ms": 4.0,
    }
    assert _named(rec) == {
        "output_throughput_mean": 700.0,
        "request_throughput": 5.5,
        "median_ttft_ms": 12.0,
        "median_tpot_ms": 4.0,
    }
    better = {m["name"]: m["higher_is_better"] for m in record_metrics(rec)}
    assert better["request_throughput"] is True
    assert better["median_ttft_ms"] is False


def test_throughput_reports_output_and_total_tokens():
    rec = {
        "benchmark_type": "throughput_multimodal",
        "output_tokens_per_second": 2000.0,
        "total_tokens_per_second": 9000.0,
    }
    assert _named(rec) == {
        "output_tokens_per_second": 2000.0,
        "total_tokens_per_second": 9000.0,
    }


def test_stress_leads_with_the_sustainable_rate():
    rec = {
        "benchmark_type": "stress_test",
        "max_sustainable_qps": 8.0,
        "p99_ttft_ms": 900.0,
        "slo_attainment": 0.99,
    }
    assert record_metrics(rec)[0]["name"] == "max_sustainable_qps"
    assert _named(rec)["slo_attainment"] == 0.99


def test_a_stress_rate_says_whether_it_is_certified():
    rec = {"benchmark_type": "stress_test", "max_sustainable_qps": 8.0}
    assert record_metrics(rec)[0]["certified"] is False
    rec["max_sustainable_qps_certified"] = True
    assert record_metrics(rec)[0]["certified"] is True


def test_a_stress_test_without_a_rate_says_why():
    rec = {
        "benchmark_type": "stress_test",
        "max_sustainable_qps": None,
        "no_rate_reason": "request failures",
    }
    assert record_metrics(rec)[0]["withheld_reason"] == "request failures"
    rec = {
        "benchmark_type": "stress_test",
        "max_sustainable_qps": None,
        "below_measurable_floor": 0.25,
    }
    assert "0.25 req/s" in record_metrics(rec)[0]["withheld_reason"]


def test_a_refuted_stress_rate_keeps_the_certification_reason():
    reason = (
        "certification probes failed at and below the sweep's pass, "
        "down to 0.25 req/s"
    )
    rec = {
        "benchmark_type": "stress_test",
        "max_sustainable_qps": None,
        "certification": {"outcome": "refuted", "reason": reason},
    }
    [rate] = record_metrics(rec)
    assert rate["value"] is None
    assert rate["withheld_reason"] == reason


def test_an_endpoint_that_streams_nothing_has_no_rate():
    rec = {
        "benchmark_type": "stress_test",
        "max_sustainable_qps": 0.0,
        "preflight_no_stream": True,
    }
    [metric] = record_metrics(rec)
    assert metric["value"] is None
    assert "no output tokens" in metric["withheld_reason"]


def test_a_withheld_performance_metric_is_null_with_its_reason():
    rec = {
        "benchmark_type": "serving",
        "median_ttft_ms": None,
        "median_ttft_ms_withheld_reason": "not enough completions",
    }
    [metric] = record_metrics(rec)
    assert metric["value"] is None
    assert metric["withheld_reason"] == "not enough completions"


def test_a_specdec_entry_leads_with_its_speedup():
    entry = {
        "overall": {"output_tok_s": 88.0, "tpot_p50_ms": 11.0},
        "speedup": {"output_tok_s_speedup": 1.7, "ttft_p50_ratio": 1.0},
    }
    assert [(m["name"], m["value"]) for m in specdec_metrics(entry)] == [
        ("output_tok_s_speedup", 1.7),
        ("output_tok_s", 88.0),
        ("tpot_p50_ms", 11.0),
    ]


def test_a_specdec_entry_without_a_baseline_has_no_speedup():
    entry = {"overall": {"output_tok_s": 88.0}, "speedup": None}
    assert [m["name"] for m in specdec_metrics(entry)] == ["output_tok_s"]


def test_a_withheld_specdec_metric_keeps_its_reason():
    entry = {
        "overall": {
            "output_tok_s": 88.0,
            "tpot_p50_ms": None,
            "status_reason": "completions were too short",
        }
    }
    metrics = specdec_metrics(entry)
    withheld = next(m for m in metrics if m["name"] == "tpot_p50_ms")
    assert withheld["value"] is None
    assert withheld["withheld_reason"] == "completions were too short"
