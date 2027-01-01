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

"""The headline metrics of a summary.json record, by pillar.

Every metric is named after the field gBench wrote it to and says which way is
better. A value of None is withheld, never 0, and carries the reason; a metric
the record does not have is left out.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

#: The field and unit of the one score of a pillar that judges the model.
_SCORES = {
    "eval": ("accuracy", "accuracy_pct"),
    "golden": ("accuracy_percent", "percent"),
    "quality": ("pass_rate", "percent"),
}

#: One performance metric: the fields that may hold it (the first with a number
#: is the one reported, as gbench-web picks it), its unit, higher is better.
_Perf = Tuple[Tuple[str, ...], str, bool]

_REQUESTS: _Perf = (
    ("request_throughput_mean", "request_throughput"),
    "req/s",
    True,
)
_SERVING: Tuple[_Perf, ...] = (
    (
        (
            "output_throughput_mean",
            "output_throughput",
            "output_token_throughput",
        ),
        "tok/s",
        True,
    ),
    _REQUESTS,
    (("median_ttft_ms", "median_ttft_ms_mean", "mean_ttft_ms"), "ms", False),
    (("p99_ttft_ms", "p99_ttft_ms_mean"), "ms", False),
    (("median_tpot_ms", "median_tpot_ms_mean", "mean_tpot_ms"), "ms", False),
)
_THROUGHPUT: Tuple[_Perf, ...] = (
    (
        ("output_tokens_per_second_mean", "output_tokens_per_second"),
        "tok/s",
        True,
    ),
    (
        ("total_tokens_per_second_mean", "total_tokens_per_second"),
        "tok/s",
        True,
    ),
    _REQUESTS,
)
_STRESS: Tuple[_Perf, ...] = (
    (("p99_ttft_ms",), "ms", False),
    (("p99_tpot_ms",), "ms", False),
    (("slo_attainment",), "fraction", True),
)
#: A SpecDec sweep entry's `overall` and, against its baseline, `speedup`.
_SPECDEC: Tuple[_Perf, ...] = (
    (("output_tok_s_speedup",), "ratio", True),
    (("tpot_p50_speedup",), "ratio", True),
    (("output_tok_s",), "tok/s", True),
    (("tpot_p50_ms",), "ms", False),
    (("ttft_p50_ms",), "ms", False),
)
_PERFORMANCE = {
    "serving": _SERVING,
    "serving_multimodal": _SERVING,
    "throughput": _THROUGHPUT,
    "throughput_multimodal": _THROUGHPUT,
    "stress_test": _STRESS,
    "stress_test_multimodal": _STRESS,
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _withheld_reason(rec: Dict[str, Any], field: str) -> str:
    for key in (f"{field}_withheld_reason", "status_reason", "error"):
        if rec.get(key):
            return str(rec[key])
    return f"no reason recorded (status: {rec.get('status')})"


def _score_metrics(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    field, unit = _SCORES[rec["benchmark_type"]]
    out = {
        "name": field,
        "value": rec.get(field),
        "unit": rec.get("metric") or unit,
        "higher_is_better": rec.get("higher_is_better") is not False,
    }
    if out["value"] is None:
        out["withheld_reason"] = _withheld_reason(rec, field)
    return [out]


def _perf_metrics(
    rec: Dict[str, Any],
    specs: Tuple[_Perf, ...],
    *,
    include_withheld: bool = True,
) -> List[Dict[str, Any]]:
    out = []
    for fields, unit, higher in specs:
        name = next((f for f in fields if _is_number(rec.get(f))), None)
        if name is None and include_withheld:
            name = next((f for f in fields if f in rec), None)
        if name is not None:
            metric = {
                "name": name,
                "value": rec[name],
                "unit": unit,
                "higher_is_better": higher,
            }
            if rec[name] is None:
                metric["withheld_reason"] = _withheld_reason(rec, name)
            out.append(metric)
    return out


def _stress_rate(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The highest rate the server sustained, and whether it is certified."""
    out = {
        "name": "max_sustainable_qps",
        "value": rec.get("max_sustainable_qps"),
        "unit": "req/s",
        "higher_is_better": True,
        "certified": rec.get("max_sustainable_qps_certified") is True,
    }
    if rec.get("preflight_no_stream"):
        # The record holds 0.0 here, but no rate was measured.
        out["value"] = None
        out["withheld_reason"] = "the endpoint streamed no output tokens"
        return out
    if out["value"] is None:
        cert = rec.get("certification")
        if (
            isinstance(cert, dict)
            and cert.get("outcome") == "refuted"
            and cert.get("reason")
        ):
            out["withheld_reason"] = str(cert["reason"])
            return out
        floor = rec.get("below_measurable_floor")
        out["withheld_reason"] = (
            f"below the measurable floor ({floor} req/s)"
            if floor
            else rec.get("no_rate_reason")
            or _withheld_reason(rec, "max_sustainable_qps")
        )
    return out


def specdec_metrics(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The metrics of one entry of a SpecDec record's `runs`."""
    fields = {**(entry.get("overall") or {}), **(entry.get("speedup") or {})}
    return _perf_metrics(fields, _SPECDEC, include_withheld=True)


def record_metrics(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The record's headline metrics, the primary one first."""
    btype = str(rec.get("benchmark_type") or "")
    if btype in _SCORES:
        return _score_metrics(rec)
    metrics = _perf_metrics(rec, _PERFORMANCE.get(btype, ()))
    if btype in ("stress_test", "stress_test_multimodal"):
        return [_stress_rate(rec), *metrics]
    return metrics
