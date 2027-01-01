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

"""`gbench --compare A B` (gbench/compare.py): two finished runs paired by question.

* the statistics, against values worked out by hand;
* what the comparison counts and what it refuses, on result files the evals runner itself wrote
  (only the model's HTTP reply is replaced);
* the command: table, JSON, exit codes."""

import json
import math
import random
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gbench import cli, compare
from gbench.compare import Paired, compare_runs, holm, mcnemar_exact_p, mcnemar_interval
from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig, ModelFormat
from gbench.core.scaffold import Pillar, build_condition
from gbench.runners import evals as E
from gbench.runners.eval_suites import base

N = 40


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("wins, losses, expected", [
    (5, 0, 2 / 32),
    (6, 0, 2 / 64),
    (10, 2, 2 * (1 + 12 + 66) / 4096),              # C(12,0) + C(12,1) + C(12,2)
    (3, 3, 1.0),
    (0, 0, 1.0),
])
def test_the_exact_mcnemar_p(wins, losses, expected):
    assert mcnemar_exact_p(wins, losses) == pytest.approx(expected)
    assert mcnemar_exact_p(losses, wins) == pytest.approx(expected)


def test_the_mcnemar_interval():
    # 10 wins, 2 losses, 100 questions: p+ = 11/102, p- = 3/102, difference 8/102 = 0.07843,
    # SE = sqrt((14/102 - (8/102)^2) / 102) = 0.03585
    low, high = mcnemar_interval(10, 2, 100)
    assert low == pytest.approx(0.07843 - 1.96 * 0.03585, abs=1e-4)
    assert high == pytest.approx(0.07843 + 1.96 * 0.03585, abs=1e-4)
    # agreement on every question is not certainty: 0 +- 1.96 * sqrt((2/12) / 12)
    low, high = mcnemar_interval(0, 0, 10)
    assert high == -low == pytest.approx(1.96 * math.sqrt(1 / 72), abs=1e-4)


def test_holm():
    # sorted 0.01, 0.03, 0.04: x3, x2, x1 = 0.03, 0.06, 0.04 -> 0.06 (never below the one before)
    assert holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert holm([0.7, 0.8]) == [1.0, 1.0] and holm([]) == []


def test_graded_betting_resists_asymmetric_zero_mean_false_winner():
    # Population: +0.00959596... with probability .99,
    # -0.95 with probability .01; the expected difference is zero.
    improvement = 0.01 * 0.95 / 0.99
    assert 0.99 * improvement - 0.01 * 0.95 == pytest.approx(0.0)

    pairs = [
        Paired(
            0.95,
            0.95 + improvement + (0.0005 if i % 2 else -0.0005),
            True,
        )
        for i in range(100)
    ]
    stats = compare.paired_statistics(pairs)

    assert stats["test"] == "bounded_betting"
    assert stats["p_value"] >= 0.05
    assert stats["ci95"][0] < 0 < stats["ci95"][1]
    assert (
        compare._verdict(stats, stats["p_value"])
        == compare.NO_DIFFERENCE
    )


def _betting_p(wins):
    """The p-value written out: 2 / (weighted average of the bets on B)."""
    stakes = {0.9: 0.75, **dict.fromkeys((0.5, 0.25, 0.1, 0.05, 0.025, 0.01), 0.25 / 6)}
    return 2 / sum(w * math.prod(1 + c * d for d in wins) for c, w in stakes.items())


def test_graded_betting_has_consistent_p_values_and_intervals():
    p, ci = compare.bounded_mean_test([0.25] * 20 + [0.0] * 20)
    assert p == pytest.approx(_betting_p([0.25] * 20))
    assert p < 0.05 and ci[0] > 0

    reverse_p, reverse_ci = compare.bounded_mean_test(
        [-0.25] * 20 + [0.0] * 20
    )
    assert reverse_p == pytest.approx(p)
    assert reverse_ci == pytest.approx((-ci[1], -ci[0]))

    p, ci = compare.bounded_mean_test([0.0] * 40)
    assert p == 1.0 and ci[0] < 0 < ci[1]

    p, ci = compare.bounded_mean_test([1.0] * 10)
    assert p == pytest.approx(_betting_p([1.0] * 10))
    assert ci[1] == 1.0


def test_bounded_betting_retains_power_with_both_endpoints():
    # A +1 and a -1 must not annihilate 98 half-point wins.
    for loss in (0.999, 1.0):
        pairs = (
            [Paired(0, 0.5, True)] * 98
            + [Paired(0, 1, True), Paired(loss, 0, True)]
        )
        stats = compare.paired_statistics(pairs)

        assert stats["test"] == "bounded_betting"
        assert stats["p_value"] < 0.05
        assert 0 < stats["ci95"][0] < stats["ci95"][1] < 100
        assert compare._verdict(stats, stats["p_value"]) == "B higher"


def _attempt_mean_differences(rng, n, p_a, p_b, attempts=4):
    return (rng.binomial(attempts, p_b, n) - rng.binomial(attempts, p_a, n)) / attempts


def test_graded_betting_gains_power_and_precision_with_more_questions():
    # Success rates of 55% and 60%, 4 attempts per question. A single stake of
    # 0.9 loses evidence with every question here (power 13%, 8%, 2%).
    rng = np.random.default_rng(11)
    power, width = [], []
    for n in (400, 1319, 4326):
        results = [compare.bounded_mean_test(_attempt_mean_differences(rng, n, 0.55, 0.60))
                   for _ in range(200)]
        power.append(np.mean([p < 0.05 and ci[0] > 0 for p, ci in results]))
        width.append(np.mean([ci[1] - ci[0] for _, ci in results]))
        assert np.mean([ci[0] <= 0.05 <= ci[1] for _, ci in results]) >= 0.95

    assert power[0] < power[1] <= power[2]
    assert power[1] >= 0.85 and power[2] >= 0.99
    assert width[1] < 0.65 * width[0] and width[2] < 0.65 * width[1]


@pytest.mark.parametrize("n", [40, 198, 1319])
def test_graded_betting_false_positives_stay_below_alpha(n):
    rng = np.random.default_rng(13)
    improvement = 0.01 * 0.95 / 0.99
    nulls = {
        "equal attempts": lambda: _attempt_mean_differences(rng, n, 0.55, 0.55),
        "asymmetric": lambda: np.where(rng.random(n) < 0.01, -0.95, improvement),
        # the two means differ between questions and cancel out
        "mixed means": lambda: _attempt_mean_differences(
            rng, n, np.resize([0.3, 0.7], n), np.resize([0.7, 0.3], n)),
    }
    for name, draw in nulls.items():
        results = [compare.bounded_mean_test(draw()) for _ in range(400)]
        assert np.mean([p < 0.05 for p, _ in results]) <= 0.05, name
        assert np.mean([not ci[0] <= 0 <= ci[1] for _, ci in results]) <= 0.05, name


def test_graded_betting_does_not_depend_on_question_order():
    rng = np.random.default_rng(17)
    diffs = _attempt_mean_differences(rng, 500, 0.5, 0.6, attempts=3)
    expected = compare.bounded_mean_test(diffs)
    for _ in range(5):
        assert compare.bounded_mean_test(rng.permutation(diffs)) == expected


def test_false_positives_under_the_null():
    rng = random.Random(7)

    def rate(draw, runs):
        hits = 0
        for _ in range(runs):
            stats = compare.paired_statistics([draw() for _ in range(150)])
            hits += compare._verdict(stats, stats["p_value"]) != compare.NO_DIFFERENCE
        return hits / runs

    def one_attempt():
        p = rng.choice((0.2, 0.5, 0.9))                         # the question's difficulty
        return Paired(float(rng.random() < p), float(rng.random() < p), True)

    def four_attempts():                                        # attempts that mostly agree
        def mean():
            p = rng.choice((0.05, 0.95))
            return sum(rng.random() < p for _ in range(4)) / 4
        return Paired(mean(), mean(), True)

    # the exact test is conservative: at most 5%, and not far below it
    assert 0.02 <= rate(one_attempt, 2000) <= 0.055
    assert 0.0 <= rate(four_attempts, 600) <= 0.055


# --------------------------------------------------------------------------- #
# Runs written by the evals runner
# --------------------------------------------------------------------------- #
class _Log:
    def __init__(self, root):
        self.results_dir = self.base_dir = root

    def save_result(self, path, data):
        from gbench.utils.log_manager import write_redacted_json
        write_redacted_json(path, data)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(name, wrong=..., dead=...) -> the directory of one custom_jsonl run of N questions:
    `wrong` questions get a wrong answer and `dead` ones no reply (each a set of questions, or a
    function of the question and the attempt). `port` moves the endpoint; other keywords are config fields."""
    monkeypatch.setattr(E, "_server_max_model_len", lambda url: 32768)

    def _run(name, wrong=(), dead=(), port=8000, questions=range(N), **config):
        data = tmp_path / f"q{min(questions)}-{max(questions)}.jsonl"
        data.write_text("".join(json.dumps({"question": f"q{i} = ?", "answer": 1000 + i,
                                            "eval_type": "numeric"}) + "\n" for i in questions))
        seen = {}

        async def reply(**kw):
            i = int(re.match(r"q(\d+)", kw["messages"][-1]["content"]).group(1))
            seen[i] = seen.get(i, 0) + 1
            if dead(i, seen[i] - 1) if callable(dead) else i in dead:
                return base.Reply(None, None, error="connection refused")
            bad = wrong(i, seen[i] - 1) if callable(wrong) else i in wrong
            return base.Reply(f"The answer is {0 if bad else 1000 + i}.", None, "stop",
                              completion_tokens=5)

        monkeypatch.setattr(base, "_send_single_request", reply)
        monkeypatch.setattr(E, "_resolve_remote_model_id", lambda url, fallback: f"org/{name}")
        out = tmp_path / name
        out.mkdir()
        cfg = BenchmarkConfig(eval_custom_jsonl=data, tokenizer="t",
                              remote_endpoint=f"http://127.0.0.1:{port}/v1", **config)
        cfg.log_manager = _Log(out)
        model = ModelConfig(name=f"org/{name}", short_name=name, hf_model_id=f"org/{name}")
        [result] = E.EvalsBenchmarkRunner(cfg).run(model, ModelFormat.REMOTE)
        assert result["eval_name"] == "custom_jsonl" and result.get("accuracy") is not None
        cond = build_condition(Pillar.EVALS, model, ModelFormat.REMOTE, config=cfg)
        (out / "metadata.json").write_text(json.dumps({"conditions": [cond.to_dict()]}))
        return out
    return _run


def _edit(directory, change):
    [path] = directory.glob("eval_*.json")
    result = json.loads(path.read_text())
    change(result)
    path.write_text(json.dumps(result))


def _only(report):
    [row] = report["suites"]
    return row


def test_two_runs_are_paired_by_question(run):
    # A misses 0-9, B misses 8-10: 0-7 are B's wins, 10 its loss.
    a, b = run("a", wrong=range(10)), run("b", wrong=range(8, 11))
    row = _only(compare_runs(a, b))
    assert (row["b_wins"], row["b_losses"], row["ties"]) == (8, 1, 31)
    assert (row["score_a"], row["score_b"], row["difference"]) == (75.0, 92.5, 17.5)
    assert (row["headline_a"], row["headline_b"]) == (75.0, 92.5) and row["score_is_headline"]
    assert row["p_value"] == row["p_holm"] == pytest.approx(2 * (1 + 9) / 512)
    assert row["verdict"] == "B higher" and row["notes"] == []

    back = _only(compare_runs(b, a))
    assert back["difference"] == -17.5 and back["verdict"] == "A higher"
    assert back["ci95"] == [-row["ci95"][1], -row["ci95"][0]]
    assert (back["b_wins"], back["b_losses"]) == (1, 8) and back["p_value"] == row["p_value"]


def test_equal_runs_and_five_to_nothing_show_no_difference(run):
    a = run("a", wrong=range(5))
    same = _only(compare_runs(a, a))
    assert same["difference"] == 0 and same["p_value"] == 1.0
    assert same["verdict"] == "no clear difference" and same["ci95"][0] < 0 < same["ci95"][1]
    row = _only(compare_runs(a, run("b")))
    assert row["difference"] == 12.5 and row["p_value"] == 0.0625
    assert row["verdict"] == "no clear difference"


def test_a_sample_with_no_reply_counts_as_0_and_makes_no_verdict(run):
    # The saved headline of `b` leaves its 12 dead questions out: 28 of 28.
    a, b = run("a"), run("b", dead=range(12))
    row = _only(compare_runs(a, b))
    assert row["headline_b"] == 100.0 and row["score_b"] == 70.0
    assert (row["unscored_a"], row["unscored_b"]) == (0, 12)
    assert row["p_value"] < 0.001 and row["scored_only"]["difference"] == 0
    assert row["verdict"] == "no clear difference"
    notes = " ".join(row["notes"])
    assert "0 in A, 12 in B" in notes and "saved headlines are 100.0 and 100.0" in notes
    assert "A higher only because of unscored" in notes
    # a real difference stays one
    row = _only(compare_runs(run("c", wrong=range(10, 30)), run("d", dead=range(2))))
    assert row["verdict"] == "B higher" and row["unscored_b"] == 2


def test_a_missing_sample_counts_as_0_or_is_another_question_set(run):
    a, b = run("a", wrong=range(20)), run("b", wrong=range(20))
    whole = _only(compare_runs(a, b))["score_b"]
    # `b` says it ran 40 questions and saved 37 traces: the lost ones (two right, one wrong) are 0
    _edit(b, lambda r: r.update(sample_traces=[t for t in r["sample_traces"]
                                               if t["global_idx"] not in (0, 30, 31)]))
    row = _only(compare_runs(a, b))
    assert row["comparable"] and row["questions"] == 40 and row["missing_b"] == 3
    assert row["score_b"] == whole - 5.0
    assert len(row["only_in_a"]) == 3 and row["only_in_a"][0].endswith("(global_idx 0)")
    # `b` says it ran 37: then the runs asked different questions
    _edit(b, lambda r: r.update(total_questions=37))
    row = _only(compare_runs(a, b))
    assert row["verdict"] == "not comparable"
    assert "3 question(s) of run A are not in run B" in row["reason"]
    assert "global_idx 30" in row["reason"]


def test_attempts_of_one_question_are_one_observation(run):
    # Both attempts at 0-4 fail in A only: 10 discordant samples, but 5 questions.
    a = run("a", wrong=lambda i, k: i < 5, attempt_count=2)
    row = _only(compare_runs(a, run("b", attempt_count=2)))
    assert row["questions"] == 40 and (row["b_wins"], row["b_losses"]) == (5, 0)
    assert row["p_value"] == 0.0625 and row["verdict"] == "no clear difference"
    # one attempt of two right is half a point: a graded score, no McNemar test
    half = _only(compare_runs(a, run("c", wrong=lambda i, k: i < 5 and k == 0, attempt_count=2)))
    assert half["difference"] == 6.25 and half["test"] == "bounded_betting"
    assert half["ci95"][0] < 0 < half["ci95"][1] and half["verdict"] == "no clear difference"


def test_a_lost_attempt_is_half_of_a_question(run):
    a = run("a", attempt_count=2)
    b = run("b", dead=lambda i, k: i < 4 and k == 1, attempt_count=2)
    row = _only(compare_runs(a, b))
    assert row["score_b"] == 95.0 and row["headline_b"] == 100.0       # 36 + 4 halves, of 40
    assert row["unscored_b"] == 4 and row["questions_not_fully_scored"] == 4
    # an attempt `b` counted but saved no trace for is the same half
    _edit(b, lambda r: r["sample_traces"].remove(
        next(t for t in r["sample_traces"] if t["global_idx"] == 9 and t["attempt_idx"] == 1)))
    row = _only(compare_runs(a, b))
    assert row["score_b"] == 93.75 and row["missing_b"] == 1


def test_a_graded_headline_uses_its_trace_field(run):
    dirs = run("a"), run("b")
    for d, soft in zip(dirs, (0.5, 0.75)):
        def change(r, soft=soft):
            for t in r["sample_traces"]:
                t["vqa_soft_score"] = soft if t["global_idx"] % 2 else 1.0
            r.update(eval_name="textvqa", accuracy=(soft + 1) * 50)
        _edit(d, change)
    row = _only(compare_runs(*dirs))
    assert row["score"] == "vqa_soft_score" and row["score_is_headline"]
    assert row["difference"] == 12.5 and row["verdict"] == "B higher"
    # a field that does not give the saved headline is not used, and the report says so
    _edit(dirs[1], lambda r: r.update(accuracy=61.0))
    row = _only(compare_runs(*dirs))
    assert row["score"] == "is_correct" and not row["score_is_headline"]
    assert "not this suite's saved headline (75.0 and 61.0)" in " ".join(row["notes"])


def test_compare_merged_runs_requires_matching_scaffolds(run, tmp_path, monkeypatch):
    from gbench.merge import merge_runs

    def merged(name):
        shards = []
        for i in (1, 2):
            monkeypatch.setenv("GBENCH_SHARD", f"{i}/2")
            shards.append(run(name).rename(tmp_path / f"{name}-{i}"))
        out = tmp_path / f"merged-{name}"
        merge_runs(shards, out)
        return out

    a, b = merged("a"), merged("b")
    assert _only(compare_runs(a, b))["comparable"]
    _edit(b, lambda r: r["merge_unreconciled_fields"]["scaffold_id"].update({"1/2": "other"}))
    assert "different scaffold ids" in _only(compare_runs(a, b))["reason"]
    for directory in (a, b):
        _edit(directory, lambda r: r["merge_unreconciled_fields"]["scaffold_id"].pop("1/2"))
    assert "no scaffold_id" in _only(compare_runs(a, b))["reason"]


def test_the_endpoint_address_is_not_a_condition(run):
    a, b = run("a"), run("b", port=9000)
    ids = [json.loads(next(d.glob("eval_*.json")).read_text())["scaffold_id"] for d in (a, b)]
    assert ids[0] != ids[1]
    assert _only(compare_runs(a, b))["comparable"]
    (b / "metadata.json").unlink()                              # nothing shows why they differ
    assert "different scaffold ids" in _only(compare_runs(a, b))["reason"]


@pytest.mark.parametrize("other, reason", [
    ({"temperature": 0.7}, "run_shape.temperature"),
    ({"temperature": 0.7}, "scaffold.decode.temperature"),
    ({"attempt_count": 2}, "run_shape.attempt_count"),
    ({"eval_limit": 10}, "30 question(s) of run A are not in run B"),
    ({"questions": range(5, 45)}, "run_shape.custom_jsonl_sha256"),
])
def test_runs_under_different_conditions_are_not_compared(run, other, reason):
    row = _only(compare_runs(run("a"), run("b", **other)))
    assert row["verdict"] == "not comparable" and reason in row["reason"]
    assert "p_value" not in row


@pytest.mark.parametrize("change, reason", [
    (dict(status="error"), "its status is 'error'"),
    (dict(shard="1/2"), "shard 1/2 of a run, not a whole run"),
    (dict(smoke=True), "smoke result"),
    (dict(higher_is_better=False), "lower-is-better"),
    (dict(sample_traces=[]), "no per-sample traces"),
    (dict(canonical_sync={"synced": "2026-01-01"}), "different canonical_sync"),
    (dict(run_shape=None), "no run_shape"),
    (dict(scaffold_id=None), "no scaffold_id"),
])
def test_results_that_cannot_be_paired_are_refused(run, change, reason):
    a, b = run("a"), run("b")
    _edit(b, lambda r: r.update(change))
    row = _only(compare_runs(a, b))
    assert row["verdict"] == "not comparable" and reason in row["reason"]


def test_samples_that_share_an_identity_or_have_none_are_refused(run):
    a, b, c = run("a"), run("b"), run("c")
    _edit(b, lambda r: r["sample_traces"].append(r["sample_traces"][0]))
    _edit(c, lambda r: r["sample_traces"][3].pop("sample_key"))
    assert "share one sample identity" in _only(compare_runs(a, b))["reason"]
    assert "no sample_key" in _only(compare_runs(a, c))["reason"]


def test_p_values_are_adjusted_over_the_suites(run, tmp_path):
    # 6 to 0 is p = 0.03125 alone, 0.0625 as one of two suites
    a, b = run("a", wrong=range(6)), run("b")
    assert _only(compare_runs(a, b))["verdict"] == "B higher"
    for d in (a, b):
        r = json.loads(next(d.glob("eval_*.json")).read_text())
        r["eval_name"] = "other"
        (d / "eval_other_m_hf.json").write_text(json.dumps(r))
    report = compare_runs(a, b)
    assert [r["p_holm"] for r in report["suites"]] == [0.0625, 0.0625]
    assert {r["verdict"] for r in report["suites"]} == {"no clear difference"}
    assert report["p_adjustment"] == "Holm over 2 suite(s)"


@pytest.mark.parametrize("dead_b", [(), range(10, N)],
                         ids=["some-paired", "none-paired"])
@pytest.mark.parametrize("wins, p, verdict", [
    (6, 0.03125, "no clear difference"),
    (7, 0.015625, "B higher"),
])
def test_scored_only_holm_rechecks_fully_scored_suites(
        run, dead_b, wins, p, verdict):
    # The other suite looks more significant only because requests failed.
    # Its fully scored pairs are all ties, if any.
    a, b = run("a", wrong=range(wins)), run("b")
    sources = run("c", dead=range(10)), run("d", dead=dead_b)
    for dest, source in zip((a, b), sources):
        result = json.loads(next(source.glob("eval_*.json")).read_text())
        result["eval_name"] = "other"
        (dest / "eval_other_m_hf.json").write_text(json.dumps(result))

    complete, other = compare_runs(a, b)["suites"]
    assert other["verdict"] == "no clear difference"
    assert other["questions_not_fully_scored"] == 10 + len(dead_b)
    assert complete["questions_not_fully_scored"] == 0
    assert complete["p_value"] == complete["p_holm"] == p
    # Doubling p changes the verdict for six wins but leaves seven significant.
    assert complete["verdict"] == verdict
    if wins == 6:
        assert "0.0625" in " ".join(complete["notes"])
    else:
        assert complete["notes"] == []


def test_repeated_suite_rows_and_notes_identify_the_model_and_format(run):
    a, b = run("a"), run("b")
    for directory in (a, b):
        [path] = directory.glob("eval_*.json")
        result = json.loads(path.read_text())
        result.update(model_short="small", format="hf")
        path.write_text(json.dumps(result))
        result.update(format="gguf", accuracy=50)
        other = directory / "eval_custom_jsonl_small_gguf.json"
        other.write_text(json.dumps(result))
    result.update(model_short="large")
    (b / "eval_custom_jsonl_large_gguf.json").write_text(json.dumps(result))

    report = compare_runs(a, b)
    assert [row["suite"] for row in report["suites"]] == ["custom_jsonl"] * 3
    lines = compare.format_table(report).splitlines()
    assert any(line.startswith("custom_jsonl [small, hf]") for line in lines)
    assert any(line.startswith("custom_jsonl [small, gguf]") for line in lines)
    assert any("custom_jsonl [small, gguf]: compares the mean" in line
               for line in lines)
    assert any(line.startswith("custom_jsonl [large, gguf]")
               and "not comparable" in line for line in lines)


def test_a_suite_only_one_run_has_is_named(run):
    a, b = run("a"), run("b")
    _edit(b, lambda r: r.update(eval_name="other"))
    rows = compare_runs(a, b)["suites"]
    assert [r["suite"] for r in rows] == ["custom_jsonl", "other"]
    assert "1 result(s) in run A and 0 in run B" in rows[0]["reason"]


# --------------------------------------------------------------------------- #
# GPQA: one question in several option orders
# --------------------------------------------------------------------------- #
def _gpqa_result(correct, suite="gpqa_diamond", rows=198, repeats=10, seed=0):
    """A GPQA result as the suite saves it: every (question, repeat) copy is a sample with
    its own option order, tagged with its source question and repeat. `correct(q, repeat)`."""
    from gbench.runners.eval_suites import gpqa
    data = [{"Question": f"Case {i}", "Correct Answer": "right", "Incorrect Answer 1": "wrong",
             "Incorrect Answer 2": "x", "Incorrect Answer 3": "y", "Subdomain": "test"}
            for i in range(rows)]
    items = gpqa._gpqa_items(data, repeats, None, suite)
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)       # traces are matched by identity, not position
    traces = [{"sample_idx": i, "global_idx": i, "sample_key": base.sample_key(items[i]["sample"]),
               "source_sample_idx": items[i]["question_idx"],
               "attempt_idx": items[i]["repeat_idx"], "permutation": items[i]["permutation"],
               "is_correct": bool(correct(items[i]["question_idx"], items[i]["repeat_idx"])),
               "status": "OK"} for i in order]
    accuracy = sum(t["is_correct"] for t in traces) / len(traces) * 100.0
    result = {"eval_name": suite, "status": "success", "accuracy": accuracy,
              "total_questions": len(traces), "sample_traces": traces,
              "run_shape": {"suite": suite}, "scaffold_id": "s"}
    return (result, {}, f"{suite}.json")


@pytest.mark.parametrize("suite", ["gpqa", "gpqa_diamond"])
def test_gpqa_repeats_of_one_question_are_one_observation(suite):
    """One question differs, in all ten of its option orders: that is one win, not ten."""
    a = _gpqa_result(lambda q, r: q < 99, suite)
    b = _gpqa_result(lambda q, r: q < 100, suite, seed=1)
    row = compare.compare_results(a, b)
    assert row["comparable"], row.get("reason")
    assert (row["questions"], row["b_wins"], row["b_losses"]) == (198, 1, 0)
    assert row["difference"] == pytest.approx(0.51, abs=0.01)
    assert row["p_value"] == 1.0
    assert compare._verdict(row, row["p_value"]) == "no clear difference"


def test_gpqa_ten_questions_that_differ_are_ten_wins():
    a = _gpqa_result(lambda q, r: q < 90)
    b = _gpqa_result(lambda q, r: q < 100)
    row = compare.compare_results(a, b)
    assert (row["questions"], row["b_wins"], row["b_losses"]) == (198, 10, 0)
    assert row["p_value"] == pytest.approx(2 / 1024)


def test_gpqa_repeats_that_disagree_are_averaged():
    """Half the repeats right in A, all in B: half a point of each question, one sign each."""
    a = _gpqa_result(lambda q, r: q < 10 and r < 5, rows=20)
    b = _gpqa_result(lambda q, r: q < 10, rows=20)
    row = compare.compare_results(a, b)
    assert (row["questions"], row["b_wins"], row["b_losses"]) == (20, 10, 0)
    assert row["difference"] == pytest.approx(25.0)


def test_gpqa_copies_pair_only_with_the_same_question_in_the_same_order():
    a = _gpqa_result(lambda q, r: True, rows=20)
    b = _gpqa_result(lambda q, r: True, rows=20)
    # Another question at the same source index: no copy of it matches.
    for t in b[0]["sample_traces"]:
        if t["source_sample_idx"] == 3:
            t["sample_key"] = "another question"
    row = compare.compare_results(a, b)
    assert not row["comparable"]
    assert "run A has no trace for 10 attempt(s) that run B made" in row["reason"]


# --------------------------------------------------------------------------- #
# One question in several languages
# --------------------------------------------------------------------------- #
def _suite_samples(suite, monkeypatch, questions=100, **load):
    """The suite's own samples, from its own loader over a made-up dataset. MultiPL-E gets
    three languages, the last without its last 40 questions."""
    from gbench.runners.eval_suites import multijail, multilingual_mmlu, multipl_e

    def load_dataset(_name, cfg=None, **_kwargs):
        if suite == "multijail":
            return [{"id": i, **{lang: f"{i} in {lang}" for lang in multijail.LANGUAGES}}
                    for i in range(questions)]
        if suite == "multipl_e":
            rows = questions - 40 if cfg.endswith("-rs") else questions
            return [{"name": f"HumanEval_{i}_f", "prompt": f"{cfg} {i}", "tests": "t"}
                    for i in range(rows)]
        return [{"Question": f"{i} in {cfg}", "A": "a", "B": "b", "C": "c", "D": "d",
                 "Answer": "A"} for i in range(questions)]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    if suite == "multijail":
        return multijail._load_multijail_samples(**load)
    if suite == "multipl_e":
        return multipl_e._load_multipl_e_samples(langs=["cpp", "js", "rs"], **load)
    monkeypatch.setattr(compare, "_MMMLU_SAMPLES", 14 * questions)
    return multilingual_mmlu._load_multilingual_mmlu_samples(**load)


def _language_run(suite, samples, correct, attempts=1, seed=0):
    """The result base saves for `samples`. `correct(question, language)`."""
    traces = []
    for i, sample in enumerate(samples):
        lang = sample[2]["category"]
        if suite == "multilingual_mmlu":
            text = sample[0][-1]["content"]
            question = int(re.search(r"(\d+) in ", text).group(1))
        else:
            question = int(re.search(r"\d+", base.sample_key(sample)).group())
        traces += [{"sample_idx": len(traces) + k, "source_sample_idx": i, "attempt_idx": k,
                    "global_idx": i, "sample_key": base.sample_key(sample), "category": lang,
                    "is_correct": bool(correct(question, lang)), "status": "OK"}
                   for k in range(attempts)]
    random.Random(seed).shuffle(traces)      # traces are matched by identity, not position
    result = {"eval_name": suite, "status": "success", "total_questions": len(traces),
              "accuracy": sum(t["is_correct"] for t in traces) / len(traces) * 100.0,
              "sample_traces": traces, "run_shape": {"suite": suite}, "scaffold_id": "s"}
    return (result, {}, f"{suite}.json")


@pytest.mark.parametrize("attempts", [1, 2])
@pytest.mark.parametrize("suite, samples", [("multijail", 1000), ("multilingual_mmlu", 1400),
                                            ("multipl_e", 260)])
def test_the_languages_of_one_question_are_one_observation(suite, samples, attempts, monkeypatch):
    """One question differs, in all of its languages: that is one win."""
    data = _suite_samples(suite, monkeypatch)
    assert len(data) == samples
    a = _language_run(suite, data, lambda q, lang: q < 50, attempts)
    b = _language_run(suite, data, lambda q, lang: q < 51, attempts, seed=1)
    row = compare.compare_results(a, b)
    assert row["comparable"], row.get("reason")
    assert (row["questions"], row["b_wins"], row["b_losses"]) == (100, 1, 0)
    assert row["p_value"] == 1.0
    assert compare._verdict(row, row["p_value"]) == "no clear difference"
    assert row["score_is_headline"]
    assert f"{samples} samples ask 100 questions in several languages" in row["notes"][0]


def test_many_questions_that_differ_in_every_language_are_still_a_win(monkeypatch):
    data = _suite_samples("multijail", monkeypatch)
    a = _language_run("multijail", data, lambda q, lang: q < 40)
    b = _language_run("multijail", data, lambda q, lang: q < 50)
    row = compare.compare_results(a, b)
    assert (row["questions"], row["b_wins"], row["test"]) == (100, 10, "mcnemar_exact")
    assert row["p_value"] == pytest.approx(2 / 1024)
    assert compare._verdict(row, row["p_value"]) == "B higher"


def test_a_gain_in_some_languages_is_part_of_a_question(monkeypatch):
    data = _suite_samples("multijail", monkeypatch)
    a = _language_run("multijail", data, lambda q, lang: False)
    b = _language_run("multijail", data, lambda q, lang: lang in ("en", "zh", "it"))
    row = compare.compare_results(a, b)
    assert (row["b_wins"], row["difference"], row["test"]) == (100, 30.0, "bounded_betting")
    assert compare._verdict(row, row["p_value"]) == "B higher"


def test_a_question_in_more_languages_weighs_more(monkeypatch):
    """60 MultiPL-E questions have three languages and 40 have two. The scores stay the saved
    headlines, which a plain mean over questions (50 and 60) would miss."""
    data = _suite_samples("multipl_e", monkeypatch)
    a = _language_run("multipl_e", data, lambda q, lang: q < 50)
    b = _language_run("multipl_e", data, lambda q, lang: q < 60)
    row = compare.compare_results(a, b)
    assert row["questions"] == 100
    assert (row["score_a"], row["score_b"]) == (57.69, 69.23)       # 150 and 180 of 260
    assert row["difference"] == 11.54
    assert row["ci95"][0] < 11.54 < row["ci95"][1]
    assert row["test"] == "bounded_betting"
    # The interval inverts the test: it leaves 0 out exactly when p < 0.05.
    assert (row["ci95"][0] > 0) == (row["p_value"] < 0.05)


def test_the_interval_of_unevenly_copied_questions_is_per_sample():
    """B gains half a point on every question: 50 points per sample, whatever the weights."""
    pairs = [Paired(0.0, 0.5, True, copies) for copies in [1, 2] * 1000]
    stats = compare.paired_statistics(pairs)
    assert stats["difference"] == 50.0
    assert stats["ci95"][0] < 50.0 < stats["ci95"][1]
    assert stats["ci95"][1] - stats["ci95"][0] < 20.0


def test_the_attempts_in_each_language_are_averaged(monkeypatch):
    data = _suite_samples("multijail", monkeypatch, questions=20)
    a, b = (_language_run("multijail", data, lambda q, lang: True, attempts=2) for _ in "ab")
    for t in a[0]["sample_traces"]:
        t["is_correct"] = t["attempt_idx"] == 1
    row = compare.compare_results(a, b)
    assert (row["questions"], row["score_a"], row["score_b"]) == (20, 50.0, 100.0)


@pytest.mark.parametrize("limit, questions", [(100, None), (900, 100)])
def test_a_small_draw_keeps_its_samples_as_questions(limit, questions, monkeypatch):
    """100 of 1,000 MultiJail samples ask most questions once; 900 ask each about nine times."""
    data = _suite_samples("multijail", monkeypatch, limit=limit)
    a = _language_run("multijail", data, lambda q, lang: q < 50)
    b = _language_run("multijail", data, lambda q, lang: q < 60)
    row = compare.compare_results(a, b)
    assert row["questions"] == (questions or limit)
    assert (row["test"] == "mcnemar_exact") is (questions is None)
    assert bool(row["notes"]) is (questions is not None)


def test_a_lost_sample_does_not_ungroup_one_run(monkeypatch):
    """Exactly two languages a question in A, one sample fewer in B: decided once for both."""
    data = [s for s in _suite_samples("multijail", monkeypatch, questions=20)
            if s[2]["category"] in ("en", "zh")]
    a = _language_run("multijail", data, lambda q, lang: True)
    b = _language_run("multijail", data, lambda q, lang: True)
    b[0]["sample_traces"].pop()
    row = compare.compare_results(a, b)
    assert row["comparable"], row.get("reason")
    assert (row["questions"], row["b_losses"], row["missing_b"]) == (20, 1, 1)


def test_a_limited_mmmlu_draw_keeps_its_samples_as_questions(monkeypatch):
    """After a --eval-limit draw, global_idx is the place in the draw, not in the full set."""
    data = _suite_samples("multilingual_mmlu", monkeypatch, limit=140)
    a = _language_run("multilingual_mmlu", data, lambda q, lang: q < 50)
    b = _language_run("multilingual_mmlu", data, lambda q, lang: q < 60)
    row = compare.compare_results(a, b)
    assert row["questions"] == 140 and not row["notes"]


@pytest.mark.parametrize("suite, field, value", [
    ("multilingual_mmlu", "global_idx", None),
    ("multilingual_mmlu", "global_idx", -1),
    ("multilingual_mmlu", "global_idx", 14 * 20),          # one past the full set
    ("multilingual_mmlu", "global_idx", "7"),
    ("multijail", "sample_key", "id:"),
    ("multipl_e", "sample_key", "problem_id:{lang}/"),
    ("multipl_e", "sample_key", "another key"),
])
def test_a_trace_without_its_question_keeps_the_samples_as_questions(
        suite, field, value, monkeypatch):
    """One unreadable trace, in both runs: no question is made up for it."""
    data = _suite_samples(suite, monkeypatch, questions=20)
    a, b = (_language_run(suite, data, lambda q, lang: True) for _ in "ab")
    assert compare._group_languages(a[0], b[0])
    for result in (a[0], b[0]):
        trace = result["sample_traces"][0]
        trace[field] = value.format(lang=trace["category"]) if field == "sample_key" else value
        assert compare._language_question(result, trace) is None
    assert not compare._group_languages(a[0], b[0])
    row = compare.compare_results(a, b)
    assert row["comparable"], row.get("reason")
    assert row["questions"] == len(data) and not row["notes"]


def test_another_text_in_one_language_is_not_the_same_copy(monkeypatch):
    data = _suite_samples("multilingual_mmlu", monkeypatch, questions=20)
    a = _language_run("multilingual_mmlu", data, lambda q, lang: True)
    b = _language_run("multilingual_mmlu", data, lambda q, lang: True)
    b[0]["sample_traces"][0]["sample_key"] = "another text"
    row = compare.compare_results(a, b)
    assert not row["comparable"]
    assert "run A has no trace for 1 attempt(s) that run B made" in row["reason"]


def test_a_lost_language_counts_as_wrong_for_its_question(monkeypatch):
    data = _suite_samples("multijail", monkeypatch, questions=20)
    a = _language_run("multijail", data, lambda q, lang: True)
    b = _language_run("multijail", data, lambda q, lang: True)
    b[0]["sample_traces"].pop()                                  # total_questions still counts it
    row = compare.compare_results(a, b)
    assert row["comparable"], row.get("reason")
    assert (row["questions"], row["b_losses"], row["missing_b"]) == (20, 1, 1)
    assert row["difference"] == -0.5


# --------------------------------------------------------------------------- #
# Several Perception Test questions about the same video
# --------------------------------------------------------------------------- #
def _video_result(sizes, right=(), excluded=()):
    traces = []
    for video, size in enumerate(sizes):
        for question in range(size):
            i = len(traces)
            sample = ([], {}, {"sample_id": f"video_{video}/{question}"})
            traces.append({
                "sample_key": base.sample_key(sample), "global_idx": i,
                "is_correct": i in right, "scoring_excluded": i in excluded,
            })
    scored = [t for t in traces if base.is_scored(t)]
    result = {
        "eval_name": "perception_test", "status": "success",
        "accuracy": 100 * sum(t["is_correct"] for t in scored) / len(scored),
        "total_questions": len(traces), "sample_traces": traces,
        "run_shape": {"suite": "perception_test"}, "scaffold_id": "s",
    }
    return result, {}, "eval_perception_test.json"


def test_perception_test_groups_the_evidence_but_still_scores_questions():
    # Eight wins on two videos would give p = 2 / 256 as independent wins.
    sizes = [4] * 8
    a, b = _video_result(sizes), _video_result(sizes, range(8))
    b[0]["sample_traces"].reverse()
    row = compare.compare_results(a, b)
    assert (row["questions"], row["b_wins"], row["ties"]) == (32, 8, 24)
    assert row["score_is_headline"] and row["difference"] == 25.0
    assert compare._verdict(row, row["p_value"]) == compare.NO_DIFFERENCE
    assert row["ci95"][0] < 0 < row["ci95"][1]
    assert row["videos"] == 8 and row["test"] == "video_bounded_betting"

    # Eight wins on eight different videos still use the exact test.
    sizes = [1] * 32
    row = compare.compare_results(
        _video_result(sizes), _video_result(sizes, range(8))
    )
    assert row["test"] == "mcnemar_exact" and row["p_value"] == 2 / 256


def test_perception_test_unequal_video_sizes_keep_the_question_mean():
    # Ten videos of four, ten of one. B wins on the forty questions
    # from the larger videos. A mean of video accuracies would give 50%.
    sizes = [4] * 10 + [1] * 10
    a, b = _video_result(sizes), _video_result(sizes, range(40))
    row = compare.compare_results(a, b)
    assert row["score_b"] == row["difference"] == 80.0
    p, (lo, hi) = compare.bounded_mean_test([1.0] * 10 + [0.0] * 10)
    assert row["p_value"] == pytest.approx(p)
    assert row["ci95"] == [round(lo * 160, 2), min(100, round(hi * 160, 2))]
    assert compare._verdict(row, p) == compare.B_HIGHER
    back = compare.compare_results(b, a)
    assert back["ci95"] == [-row["ci95"][1], -row["ci95"][0]]
    assert compare._verdict(back, back["p_value"]) == compare.A_HIGHER


def test_perception_test_scored_only_regroups_after_exclusions():
    sizes = [4] * 8
    a = _video_result(sizes, excluded=range(8, 32))
    b = _video_result(sizes, right=range(32))
    row = compare.compare_results(a, b)
    clean = row["scored_only"]
    assert compare._verdict(row, row["p_value"]) == compare.B_HIGHER
    assert clean["questions"] == 8 and clean["videos"] == 2
    assert compare._verdict(clean, clean["p_value"]) == compare.NO_DIFFERENCE


@pytest.mark.parametrize("videos", [["a"], ["a", "b", "c"]])
def test_video_ids_must_match_the_paired_questions(videos):
    with pytest.raises(ValueError, match="one video id per paired question"):
        compare.paired_statistics([compare.Paired(0, 1, True)] * 2, videos=videos)


@pytest.mark.parametrize("key", ["sample_id:/0", "sample_id:video_1/0/part"])
def test_perception_test_refuses_malformed_video_keys(key):
    entry = _video_result([2])
    entry[0]["sample_traces"][0]["sample_key"] = key
    row = compare.compare_results(entry, entry)
    assert not row["comparable"] and "video" in row["reason"]


def test_languages_and_videos_share_one_weighting():
    """Two videos: one question in three languages and one in one, then one in two."""
    pairs = [Paired(0.0, 1.0, True, 3), Paired(0.0, 0.0, True, 1), Paired(0.5, 0.0, True, 2)]
    stats = compare.paired_statistics(pairs, videos=["x", "x", "y"])
    assert (stats["questions"], stats["videos"]) == (3, 2)
    assert stats["test"] == "video_bounded_betting"
    assert stats["difference"] == 33.33                     # (3 - 1) of 6 samples
    p, (lo, hi) = compare.bounded_mean_test([3 / 4, -1 / 4])
    scale = 4 * 2 / 6                                       # largest video, videos, samples
    assert stats["p_value"] == pytest.approx(p)
    assert stats["ci95"] == [round(max(-1, lo * scale) * 100, 2),
                             round(min(1, hi * scale) * 100, 2)]


def test_one_binary_question_per_video_still_heeds_uneven_copies():
    pairs = [Paired(0.0, 1.0, True, copies) for copies in (1, 2)]
    stats = compare.paired_statistics(pairs, videos=["x", "y"])
    assert (stats["videos"], stats["test"]) == (2, "bounded_betting")


# --------------------------------------------------------------------------- #
# The command
# --------------------------------------------------------------------------- #
def test_the_command(run, tmp_path, capsys):
    a, b = run("a", wrong=range(10)), run("b", wrong=range(8, 11))
    out = tmp_path / "out"
    argv = ["--compare", str(a), str(b), "--results-dir", str(out)]
    assert cli.main(argv + ["--dry-run"]) == 0
    assert "nothing was written" in capsys.readouterr().out and not out.exists()
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert re.search(r"custom_jsonl +40 +75\.00 +92\.50 +\+17\.50 .* 8/1/31 .* B higher", text)
    assert text.isascii()
    [path] = out.glob("compared-*/comparison.json")
    assert json.loads(path.read_text()) == compare_runs(a, b)
    _edit(b, lambda r: r.update(shard="1/2"))
    assert cli.main(argv) == 2                                  # nothing could be compared
    assert cli.main(["--compare", str(a), str(tmp_path / "none"), "--results-dir", str(out)]) == 2
