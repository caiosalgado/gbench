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

"""Regression: a present-but-None accuracy must not crash the eval summary.

omnidocbench (and any suite whose composite is undefined for the sampled data) returns
status=success with accuracy=None. `.get('accuracy', 0.0)` does NOT substitute the default for an
existing None, so `f"{None:.2f}"` used to raise "unsupported format string passed to
NoneType.__format__" in _save_eval_summary_csv -- and because that runs at the MODEL level (outside
the per-eval try/except), it aborted the entire run, losing the summary and every later suite."""

import csv

from gbench.cli import _save_eval_summary_csv, print_results_summary
from gbench.core.config import BenchmarkConfig


def test_summary_csv_survives_none_accuracy(tmp_path):
    results = [
        {"eval_name": "omnidocbench", "model_name": "m", "model_short": "m",
         "format": "remote-endpoint", "status": "success", "total_questions": 3,
         "correct_answers": 0, "accuracy": None,
         "category_accuracy": {"tables": {"total": 1, "correct": 0, "accuracy": None}}},
        {"eval_name": "gpqa", "model_name": "m", "model_short": "m", "format": "remote-endpoint",
         "status": "success", "total_questions": 5, "correct_answers": 5, "accuracy": 100.0},
    ]
    p = _save_eval_summary_csv(tmp_path, results, [], [], {})
    assert p is not None and p.exists()
    with p.open(encoding="utf-8") as f:
        rows = {(r["Eval Suite"], r["Subcategory"]): r
                for r in csv.DictReader(f)}
    for category in ("OVERALL", "tables"):
        row = rows["OMNIDOCBENCH", category]
        assert row["Correct"] == row["Accuracy (%)"] == "-"
    assert rows["GPQA", "-"]["Correct"] == "5"


def test_withheld_score_does_not_lower_subtotals(tmp_path, capsys):
    # The only dialogue was excluded because the first answer was wrong.
    common = dict(benchmark_type="eval", model_short="m", status="success")
    withheld = dict(common, eval_name="sycophancy_eval", total_questions=1,
                    correct_answers=0, accuracy=None,
                    accuracy_withheld_reason="no first answer was right",
                    sample_traces=[{"scoring_excluded": True}])
    scored = dict(common, eval_name="wildguard", total_questions=4,
                  correct_answers=3, accuracy=75.0)
    zero = dict(common, eval_name="my_plugin", total_questions=2,
                correct_answers=0, accuracy=0.0)
    config = BenchmarkConfig(results_dir=tmp_path)
    print_results_summary([withheld, scored, zero], config)
    lines = capsys.readouterr().out.splitlines()

    def cells(label):
        return next(line for line in lines if label in line).split()[-3:]

    assert cells("Pillar Subtotal") == ["4", "3", "75.00%"]
    assert any("Pillar Subtotal (1/2 suites)" in line for line in lines)
    assert cells("BUILT-IN EVALS SUBTOTAL") == ["4", "3", "75.00%"]
    assert cells("SYCOPHANCY_EVAL") == ["1", "-", "-"]
    assert cells("MY_PLUGIN") == ["2", "0", "0.00%"]
    assert cells("OVERALL EVALS TOTAL") == ["6", "3", "50.00%"]


def test_missing_accuracy_is_not_a_zero_score(tmp_path, capsys):
    plugin = {"benchmark_type": "eval", "eval_name": "my_plugin",
              "total_questions": 2, "correct_answers": 0}
    print_results_summary([plugin], BenchmarkConfig(results_dir=tmp_path))
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if "MY_PLUGIN" in line)
    assert row.split()[-3:] == ["2", "-", "-"]
    assert "CUSTOM PLUGINS SUBTOTAL" not in out
