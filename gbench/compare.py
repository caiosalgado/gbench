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

"""Do two eval runs really differ? (`gbench --compare A B --results-dir OUT`)

Reads the saved results of two finished runs, pairs the samples of each suite
by the identity `--merge` uses (merge._trace_identity: sample_key, global_idx,
attempt) and reports, per suite, both scores, the paired difference with a 95%
interval, wins / losses / ties, a p-value and a verdict. Nothing is re-scored
and no saved headline is changed.

* The unit is the question. The attempts of one question (--attempt-count) are
  averaged first: they are not independent samples. So are GPQA's repeats, one
  copy of the question per option order (PERMUTED_REPEATS), and the languages
  one question is asked in (_group_languages).
* A sample left unscored (base.is_scored) or lost by a run counts as 0
  (docs/evals_roadmap.md, rule 6) and is counted in the report. Saved headlines
  leave unscored samples out, so a note says when the two numbers differ.
* Every question 0 or 1 in both runs, and of equal weight: the exact two-sided
  McNemar test and the Bonett-Price interval. Otherwise: a finite-sample
  bounded-mean betting test and interval, assuming independent question-level
  paired score differences.
* Perception Test questions can share a video. In that case, use one
  bounded difference per video for inference and score each question as usual.
* p-values are Holm-adjusted over the suites compared. "A higher" / "B higher"
  needs an adjusted p below 0.05 and an interval (if there is one) without 0,
  also with the unscored samples left out. "no clear difference" is not proof
  of equality: the interval says which differences the data still allow.
* Suites measured under different conditions, or on different questions, are
  reported as not comparable, with the reason.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .merge import (
    MergeError,
    _evals_condition,
    _trace_identity,
    load_shard_results,
)

ALPHA = 0.05
# Betting stakes and their weights, fixed before observing scores. The large
# stake finds big differences in few questions; the small ones find small
# differences in many, where the large stake alone loses evidence.
_BETTING_STAKES = np.array([0.9, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01])
_LOG_STAKE_WEIGHTS = np.log([0.75] + [0.25 / 6] * 6)
_Z95 = 1.959963984540054
_NAMED = 5  # sample names quoted in a reason (the JSON lists them all)

A_HIGHER, B_HIGHER = "A higher", "B higher"
NO_DIFFERENCE, NOT_COMPARABLE = "no clear difference", "not comparable"

#: Suites whose headline is the plain mean of a graded 0..1 trace field. The
#: field is used only when it reproduces both saved headlines (_score_path);
#: every other suite is compared on `is_correct`.
GRADED_FIELDS: Dict[str, Tuple[str, ...]] = {
    "graphwalks": ("graphwalks_metrics", "f1"),
    "spoken_squad": ("token_f1",),
    "textvqa": ("vqa_soft_score",),
}

Result = Dict[str, Any]
Entry = Tuple[Result, Dict[str, Any], Path]
Question = Tuple[str, Optional[int]]


class CompareError(ValueError):
    """The two directories cannot be compared at all."""


class Paired(NamedTuple):
    """One question: its mean score in each run, whether every attempt was
    scored in both, and how many samples it stands for (its languages)."""

    a: float
    b: float
    scored: bool
    copies: int = 1


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def mcnemar_exact_p(wins: int, losses: int) -> float:
    """Exact two-sided McNemar p: twice the smaller Binomial(n, 1/2) tail over
    the n = wins + losses questions the runs disagree on, at most 1."""
    n = wins + losses
    term, tail = 1, 1
    for k in range(min(wins, losses)):
        term = term * (n - k) // (k + 1)
        tail += term
    return min(1.0, 2 * tail / 2**n)


def mcnemar_interval(wins: int, losses: int, n: int) -> Tuple[float, float]:
    """95% Bonett-Price (2012) interval of a paired difference of proportions:
    a Wald interval with one question added to each discordant cell, so it
    keeps a width when the runs agree on every question."""
    up, down = (wins + 1) / (n + 2), (losses + 1) / (n + 2)
    half = _Z95 * math.sqrt((up + down - (up - down) ** 2) / (n + 2))
    return max(-1.0, up - down - half), min(1.0, up - down + half)


def bounded_mean_test(
    diffs: Sequence[float],
) -> Tuple[float, Tuple[float, float]]:
    """Finite-sample test and 95% CI for independent bounded paired means.

    For a fixed stake c, products of (1+c*d)/(1+c*m) and (1-c*d)/(1-c*m)
    are positive mean-one martingales under a common conditional mean m, and
    so is their average over _BETTING_STAKES with fixed weights. Invert the
    Markov bounds, spending ALPHA/2 per tail. c < 1 prevents endpoint collapse.
    """
    d = np.asarray(diffs, dtype=float)
    if not d.size or not np.isfinite(d).all() or np.any(np.abs(d) > 1 + 1e-12):
        raise ValueError(
            "Paired score differences must be finite and in [-1, 1]"
        )

    # Sorted, so that rounding does not depend on the order of the questions.
    d = np.sort(np.clip(d, -1.0, 1.0))
    log_up = np.array([np.log1p(c * d).sum() for c in _BETTING_STAKES])
    log_down = np.array([np.log1p(-c * d).sum() for c in _BETTING_STAKES])

    def evidence(logs: np.ndarray, m: float = 0.0) -> float:
        """Log of the weighted average of the bets against a mean of m."""
        return float(np.logaddexp.reduce(
            logs - d.size * np.log1p(_BETTING_STAKES * m) + _LOG_STAKE_WEIGHTS
        ))

    strongest = max(evidence(log_up), evidence(log_down))
    p_value = (
        min(1.0, 2.0 * math.exp(-strongest))
        if strongest > math.log(2.0) else 1.0
    )

    threshold = math.log(2.0 / ALPHA)

    def lower_bound(logs: np.ndarray) -> float:
        # The evidence falls as m grows: bisect for the largest rejected mean.
        rejected, kept = -1.0, 1.0
        for _ in range(60):
            m = (rejected + kept) / 2
            if evidence(logs, m) >= threshold:
                rejected = m
            else:
                kept = m
        return rejected

    return p_value, (lower_bound(log_up), -lower_bound(log_down))


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the order given."""
    out = [0.0] * len(p_values)
    running = 0.0
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        out[i] = running
    return out


def _cluster_test(
    totals: Sequence[float], sizes: Sequence[int],
) -> Tuple[float, Tuple[float, float]]:
    """Test and 95% interval for the mean difference per sample, when samples
    come in independent groups: `totals` are their summed differences, `sizes`
    their sample counts. Any dependence within a group is allowed."""
    # Use a common bound so every sample keeps the same weight.
    # At the true mean the expected factors for each product average to
    # one. Independence across groups and AM-GM bound the expected product
    # by one even if individual groups have different means.
    largest = max(sizes)
    p_value, (low, high) = bounded_mean_test([t / largest for t in totals])
    # Convert the mean of the bounded totals back to a mean per sample.
    scale = largest * len(sizes) / sum(sizes)
    return p_value, (max(-1.0, low * scale), min(1.0, high * scale))


def paired_statistics(
    pairs: Sequence[Paired], *, videos: Sequence[str] = (),
) -> Dict[str, Any]:
    """The paired comparison of B with A over `pairs` (at least one), scores
    and differences in points out of 100.

    A question asked in more languages counts for more, as in the saved score.
    The independent unit is the question, or the video when questions share
    one; `_cluster_test` weighs each unit by its samples."""
    diffs = [p.b - p.a for p in pairs]
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    n = len(pairs)
    samples = sum(p.copies for p in pairs)
    even = samples == n * max(p.copies for p in pairs)
    interval: Optional[Tuple[float, float]]
    if videos and len(videos) != n:
        raise ValueError("Expected one video id per paired question")
    video_count = len(set(videos))
    shared = 0 < video_count < n
    if even and not shared and all(
        x in (0.0, 1.0) for p in pairs for x in (p.a, p.b)
    ):
        test, p_value = "mcnemar_exact", mcnemar_exact_p(wins, losses)
        interval = mcnemar_interval(wins, losses, n)
    else:
        test = "video_bounded_betting" if shared else "bounded_betting"
        units: Dict[Any, List[Paired]] = {}
        for unit, pair in zip(videos if shared else range(n), pairs):
            units.setdefault(unit, []).append(pair)
        p_value, interval = _cluster_test(
            [sum((p.b - p.a) * p.copies for p in u) for u in units.values()],
            [sum(p.copies for p in u) for u in units.values()],
        )
    return {
        "questions": n,
        **({"videos": video_count} if videos else {}),
        "score_a": round(
            sum(p.a * p.copies for p in pairs) / samples * 100.0, 2
        ),
        "score_b": round(
            sum(p.b * p.copies for p in pairs) / samples * 100.0, 2
        ),
        "difference": round(
            sum(d * p.copies for d, p in zip(diffs, pairs)) / samples * 100.0,
            2,
        ),
        "ci95": [round(x * 100.0, 2) for x in interval] if interval else None,
        "b_wins": wins,
        "b_losses": losses,
        "ties": n - wins - losses,
        "test": test,
        "p_value": p_value,
    }


def _verdict(stats: Dict[str, Any], p_adjusted: float) -> str:
    ci = stats["ci95"]
    if p_adjusted >= ALPHA or (ci and ci[0] <= 0 <= ci[1]):
        return NO_DIFFERENCE
    return B_HIGHER if stats["difference"] > 0 else A_HIGHER


# --------------------------------------------------------------------------- #
# May the two results be compared?
# --------------------------------------------------------------------------- #
def _differing(a: Any, b: Any, prefix: str) -> List[str]:
    """Dotted names of the fields in which two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [
            name
            for key in sorted(set(a) | set(b))
            for name in _differing(a.get(key), b.get(key), f"{prefix}.{key}")
        ]
    return [] if a == b else [prefix]


def _pinned(entry: Entry) -> Optional[Dict[str, Any]]:
    """What the run's evals scaffold pinned, without the endpoint address
    (where the server listened is not how the model was asked). None when
    metadata.json does not hold the condition the result names."""
    result, metadata, _path = entry
    names = (
        str(result.get("model_name")),
        str(result.get("model_short")),
    )
    cond = _evals_condition(metadata, names, str(result.get("format")))
    scaffold = (cond or {}).get("scaffold") or {}
    pinned = scaffold.get("pinned")
    if scaffold.get("scaffold_id") != result.get("scaffold_id") or not (
        isinstance(pinned, dict)
    ):
        return None
    pinned = copy.deepcopy(pinned)
    if isinstance(pinned.get("serving_environment"), dict):
        pinned["serving_environment"].pop("endpoint", None)
    return pinned


def _result_problem(result: Result) -> Optional[str]:
    """Why one result cannot be compared sample by sample, or None."""
    from .runners.evals import REUSABLE_STATUSES

    status = result.get("status")
    if result.get("failed") or status not in REUSABLE_STATUSES:
        return f"its status is {status!r}"
    if result.get("smoke"):
        return "it is a smoke result, never a score"
    if result.get("shard"):
        return f"it is shard {result['shard']} of a run, not a whole run"
    if result.get("higher_is_better") is False:
        return "its headline is a lower-is-better corpus metric"
    traces = result.get("sample_traces")
    if not isinstance(traces, list) or not traces:
        return "it saved no per-sample traces"
    if not all(
        isinstance(t, dict) and t.get("sample_key") and "is_correct" in t
        for t in traces
    ):
        return "its traces carry no sample_key or no is_correct"
    if len({_trace_identity(t) for t in traces}) != len(traces):
        return "several of its traces share one sample identity"
    return None


def _merged_scaffold_ids(result: Result) -> Optional[Dict[str, str]]:
    """Sharding changes the scaffold id, so --merge keeps one id per shard."""
    if "scaffold_id" in result:
        return None
    n = result.get("merged_shards")
    fields = result.get("merge_unreconciled_fields")
    if not isinstance(n, int) or n < 2 or not isinstance(fields, dict):
        return None
    ids = fields.get("scaffold_id")
    if not isinstance(ids, dict) or len(ids) != n:
        return None
    for i in range(1, n + 1):
        sid = ids.get(f"{i}/{n}")
        if not isinstance(sid, str) or not sid.strip():
            return None
    return ids


def _condition_problems(a: Entry, b: Entry) -> List[str]:
    """The conditions in which the two results differ (empty: comparable). As
    in the web run comparison, the served model id is not one of them."""
    problems = []
    shapes = [e[0].get("run_shape") for e in (a, b)]
    if not all(isinstance(s, dict) for s in shapes):
        problems.append("a result records no run_shape")
    else:
        fields = _differing(shapes[0], shapes[1], "run_shape")
        fields = [f for f in fields if f != "run_shape.served_model_id"]
        if fields:
            problems.append("different " + ", ".join(fields))
    if a[0].get("canonical_sync") != b[0].get("canonical_sync"):
        problems.append("different canonical_sync (the suite's code or data)")
    ids = [e[0].get("scaffold_id") for e in (a, b)]
    if not all(ids):
        shards = [_merged_scaffold_ids(e[0]) for e in (a, b)]
        if not all(shards):
            problems.append("a result records no scaffold_id")
        elif shards[0] != shards[1]:
            problems.append("different scaffold ids across shards")
    elif ids[0] != ids[1]:
        pinned = [_pinned(e) for e in (a, b)]
        fields = (
            ["scaffold_id"]
            if None in pinned
            else _differing(pinned[0], pinned[1], "scaffold")
        )
        if fields:
            problems.append(
                f"different scaffold ids ({ids[0]}, {ids[1]}): "
                + ", ".join(fields)
            )
    return problems


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #
def _trace_score(trace: Dict[str, Any], path: Tuple[str, ...]) -> Any:
    value: Any = trace
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _recount(result: Result, path: Tuple[str, ...]) -> Optional[float]:
    """The mean of `path` over the scored traces, in points; None when a value
    is not in 0..1 or nothing was scored."""
    from .runners.eval_suites.base import is_scored

    values = [
        _trace_score(t, path) for t in result["sample_traces"] if is_scored(t)
    ]
    if not values or not all(
        isinstance(v, (bool, int, float)) and 0 <= v <= 1 for v in values
    ):
        return None
    return sum(values) / len(values) * 100.0


def _is_headline(result: Result, path: Tuple[str, ...]) -> bool:
    """Whether the mean of `path` is the saved headline (merge's tolerance)."""
    mine, saved = _recount(result, path), result.get("accuracy")
    return (
        mine is not None
        and isinstance(saved, (int, float))
        and abs(mine - saved) <= 0.011
    )


def _score_path(a: Result, b: Result) -> Tuple[str, ...]:
    path = GRADED_FIELDS.get(str(a.get("eval_name")))
    if path and _is_headline(a, path) and _is_headline(b, path):
        return path
    return ("is_correct",)


#: Suites whose repeats are copies of one question, each with its own option
#: order (simple-evals' GPQA): every copy is a distinct prompt, so a copy is an
#: attempt at its source question (source_sample_idx), not a question.
PERMUTED_REPEATS = frozenset({"gpqa", "gpqa_diamond"})

#: Suites that ask one question in several languages, each a sample of its own,
#: and the start of its sample_key: the question's id follows it. `{lang}` is
#: the trace's category.
LANGUAGE_COPIES: Dict[str, str] = {
    "multijail": "id:",
    "multipl_e": "problem_id:{lang}/",
}

#: Multilingual MMLU saves no question id, but its full set is row 0 in each of
#: its languages, then row 1, ...: there global_idx gives the row. A
#: --eval-limit draw loses that position, and its samples stay questions.
_MMMLU, _MMMLU_LANGUAGES, _MMMLU_SAMPLES = "multilingual_mmlu", 14, 14 * 14042

#: Languages are grouped when the runs ask a question in at least this many on
#: average. A small --eval-limit draw asks most questions once: its samples are
#: close to independent, and grouping the few pairs would only cost power.
_MIN_LANGUAGES = 2


class LanguageCopy(NamedTuple):
    """One attempt at a question in one of its languages. The sample_key keeps
    a copy from pairing with other text at the same place."""

    attempt: Any
    language: Any
    sample_key: str


def _language_question(result: Result, trace: Dict[str, Any]) -> Optional[str]:
    """The question a trace asks in one of several languages, or None."""
    suite = str(result.get("eval_name"))
    key, position, _attempt = _trace_identity(trace)
    if suite == _MMMLU:
        if type(position) is not int or not 0 <= position < _MMMLU_SAMPLES:
            return None
        return str(position // _MMMLU_LANGUAGES)
    start = LANGUAGE_COPIES.get(suite)
    if start is None:
        return None
    start = start.format(lang=trace.get("category"))
    return (key[len(start):] or None) if key.startswith(start) else None


def _is_full_mmmlu(result: Result) -> bool:
    attempts = {t.get("attempt_idx") or 0 for t in result["sample_traces"]}
    return result.get("total_questions") == len(attempts) * _MMMLU_SAMPLES


def _group_languages(a: Result, b: Result) -> bool:
    """Whether the runs ask their questions in several languages each. Decided
    for both runs at once, and without looking at a score."""
    suite = str(a.get("eval_name"))
    if suite == _MMMLU:
        if not (_is_full_mmmlu(a) and _is_full_mmmlu(b)):
            return False
    elif suite not in LANGUAGE_COPIES:
        return False
    copies = {
        (_language_question(r, t), t.get("category"))
        for r in (a, b) for t in r["sample_traces"]
    }
    questions = {question for question, _language in copies}
    if None in questions:
        return False
    return suite == _MMMLU or len(copies) >= _MIN_LANGUAGES * len(questions)


def _by_question(
    result: Result, path: Tuple[str, ...], languages: bool = False
) -> Dict[Question, Dict[Any, Optional[float]]]:
    """{question: {attempt: score, None when it was left unscored}}."""
    from .runners.eval_suites.base import is_scored

    permuted = str(result.get("eval_name")) in PERMUTED_REPEATS
    out: Dict[Question, Dict[Any, Optional[float]]] = {}
    for t in result["sample_traces"]:
        key, position, attempt = _trace_identity(t)
        source = t.get("source_sample_idx")
        if permuted and isinstance(source, int):
            # The copy's sample_key holds the question and its option order, so
            # the runs pair a copy only with the same question asked the same way.
            attempt = (t.get("attempt_idx", 0), key)
            key, position = f"source question {source}", None
        elif languages:
            question = _language_question(result, t)
            attempt = LanguageCopy(attempt, t.get("category"), key)
            key, position = f"question {question}", None
        score = float(_trace_score(t, path) or 0.0) if is_scored(t) else None
        out.setdefault((key, position), {})[attempt] = score
    return out


def _label(question: Question) -> str:
    key, position = question
    return key if position is None else f"{key} (global_idx {position})"


def _lost(result: Result) -> int:
    """Samples the run counts in total_questions but saved no trace for."""
    total = result.get("total_questions")
    count = len(result["sample_traces"])
    return max(0, total - count) if isinstance(total, int) else 0


def compare_results(a: Entry, b: Entry) -> Dict[str, Any]:
    """The comparison of one suite's two results (no verdict yet: that needs
    the p-values of every suite, see compare_runs)."""
    ra, rb = a[0], b[0]
    row: Dict[str, Any] = {
        "suite": ra.get("eval_name"),
        "model_a": ra.get("model_name"),
        "model_b": rb.get("model_name"),
        "file_a": str(a[2]),
        "file_b": str(b[2]),
        "headline_a": ra.get("accuracy"),
        "headline_b": rb.get("accuracy"),
        "notes": [],
    }
    problems = [
        f"run {side}: {problem}"
        for side, result in (("A", ra), ("B", rb))
        if (problem := _result_problem(result))
    ]
    if problems:
        return _refuse(row, problems + _condition_problems(a, b))

    path = _score_path(ra, rb)
    grouped = _group_languages(ra, rb)
    sides = {
        "a": _by_question(ra, path, grouped),
        "b": _by_question(rb, path, grouped),
    }
    questions = sorted(
        set(sides["a"]) | set(sides["b"]),
        key=lambda q: (q[1] is None, q[1] or 0, q[0]),
    )
    pairs, unscored, missing = [], {"a": 0, "b": 0}, {"a": 0, "b": 0}
    for q in questions:
        attempts = sorted(
            set(sides["a"].get(q, {})) | set(sides["b"].get(q, {})), key=str
        )
        means = {}
        scored = True
        for side, by_question in sides.items():
            have = by_question.get(q, {})
            missing[side] += sum(k not in have for k in attempts)
            unscored[side] += sum(v is None for v in have.values())
            values = [have.get(k) for k in attempts]
            scored = scored and None not in values
            means[side] = sum(v or 0.0 for v in values) / len(attempts)
        languages = {k[1:] for k in attempts if isinstance(k, LanguageCopy)}
        pairs.append(
            Paired(means["a"], means["b"], scored, max(1, len(languages)))
        )

    # A sample without a trace counts as 0 only where the run itself says it
    # lost samples; otherwise the runs drew different questions.
    problems += _condition_problems(a, b)
    for side, other, result in (("a", "b", ra), ("b", "a", rb)):
        only = [_label(q) for q in questions if q not in sides[side]]
        row[f"only_in_{other}"] = only
        if missing[side] <= _lost(result):
            continue
        if only:
            named = ", ".join(only[:_NAMED] + ["..."] * (len(only) > _NAMED))
            problems.append(
                f"different question sets: {len(only)} question(s) of run "
                f"{other.upper()} are not in run {side.upper()} ({named})"
            )
        else:
            problems.append(
                f"run {side.upper()} has no trace for {missing[side]} "
                f"attempt(s) that run {other.upper()} made"
            )
    if problems:
        return _refuse(row, problems)

    videos = []
    if ra.get("eval_name") == "perception_test":
        # The loader saves sample_id:<video>/<question>. Keep pairing by
        # question and attempt above, including when a run lost a trace.
        for key, _ in questions:
            video, _, question = key.removeprefix("sample_id:").rpartition("/")
            if (not key.startswith("sample_id:") or "/" in video
                    or not video or not question):
                return _refuse(row, ["invalid video or question id in sample_key"])
            videos.append(video)
        count = len(set(videos))
        if count < len(videos):
            row["notes"].append(
                f"Inference groups {len(videos)} questions by {count} videos. "
                "Scores and win counts are per question."
            )

    row.update(
        comparable=True,
        score=".".join(path),
        score_is_headline=_is_headline(ra, path) and _is_headline(rb, path),
        unscored_a=unscored["a"],
        unscored_b=unscored["b"],
        missing_a=missing["a"],
        missing_b=missing["b"],
        **paired_statistics(pairs, videos=videos),
    )
    clean = [p for p in pairs if p.scored]
    row["scored_only"] = (
        None
        if len(clean) == len(pairs) or not clean
        else paired_statistics(
            clean, videos=[v for v, p in zip(videos, pairs) if p.scored]
        )
    )
    copies = sum(p.copies for p in pairs)
    if copies > len(pairs):
        row["notes"].append(
            f"{copies} samples ask {len(pairs)} questions in several "
            "languages: each question is one observation"
        )
    _add_notes(row, ra, rb, len(pairs) - len(clean))
    return row


def _refuse(row: Dict[str, Any], problems: List[str]) -> Dict[str, Any]:
    row.update(
        comparable=False, verdict=NOT_COMPARABLE, reason="; ".join(problems)
    )
    return row


def _add_notes(row: Dict[str, Any], ra: Result, rb: Result, n: int) -> None:
    row["questions_not_fully_scored"] = n
    if not row["score_is_headline"]:
        row["notes"].append(
            f"compares the mean of {row['score']}, which is not this suite's "
            f"saved headline ({row['headline_a']} and {row['headline_b']}): "
            "the verdict is not about the headline"
        )
    if n:
        lost = [
            row[f"unscored_{side}"] + row[f"missing_{side}"] for side in "ab"
        ]
        row["notes"].append(
            f"unscored or missing samples count as 0 here ({lost[0]} in A, "
            f"{lost[1]} in B); the saved headlines are {row['headline_a']} "
            f"and {row['headline_b']}"
        )
    commits = [(r.get("gbench") or {}).get("commit") for r in (ra, rb)]
    if commits[0] != commits[1]:
        row["notes"].append(
            "the runs used different gbench commits (same canonical_sync)"
        )


# --------------------------------------------------------------------------- #
# Two run directories
# --------------------------------------------------------------------------- #
def _compare_suites(a: List[Entry], b: List[Entry]) -> List[Dict[str, Any]]:
    """Compare a suite directly if each run has just one result for it.
    Otherwise, pair and label its results by model and format."""
    rows, refused = [], []
    names = sorted({str(e[0].get("eval_name")) for e in a + b})
    for name in names:
        sides = [
            [e for e in run if str(e[0].get("eval_name")) == name]
            for run in (a, b)
        ]
        if len(sides[0]) == len(sides[1]) == 1:
            rows.append(compare_results(sides[0][0], sides[1][0]))
            continue
        keys = [
            [(e[0].get("model_short"), e[0].get("format")) for e in side]
            for side in sides
        ]
        matches = set(keys[0] + keys[1])
        for key in sorted(matches, key=str):
            # Keep the pairing key when the suite name alone is ambiguous.
            label = (
                {"model_short": key[0], "format": key[1]}
                if len(matches) > 1 else {}
            )
            if keys[0].count(key) == keys[1].count(key) == 1:
                row = compare_results(
                    sides[0][keys[0].index(key)],
                    sides[1][keys[1].index(key)],
                )
                row.update(label)
                rows.append(row)
                continue
            refused.append(
                _refuse(
                    {"suite": name, "notes": [], **label},
                    [
                        f"{key[0]} ({key[1]}) has {keys[0].count(key)} "
                        f"result(s) in run A and {keys[1].count(key)} in run B"
                    ],
                )
            )
    return rows + refused


def compare_runs(dir_a: Path, dir_b: Path) -> Dict[str, Any]:
    """The report for two run directories (see the module docstring)."""
    try:
        found = [load_shard_results([Path(d)]) for d in (dir_a, dir_b)]
    except MergeError as e:
        raise CompareError(str(e)) from e
    for directory, entries in zip((dir_a, dir_b), found):
        if not entries:
            raise CompareError(f"no eval result files under {directory}")
    rows = _compare_suites(found[0], found[1])
    tested = [r for r in rows if r["comparable"]]
    adjusted = holm([r["p_value"] for r in tested])
    # Leaving out unscored questions can change the Holm rank of even a
    # fully scored suite. Keep the same family of tests, using p = 1 for
    # a suite with no fully scored pairs left.
    scored = [
        r["scored_only"] if r["questions_not_fully_scored"] else r
        for r in tested
    ]
    strict = holm([s["p_value"] if s is not None else 1.0 for s in scored])
    for row, p, only, p_strict in zip(tested, adjusted, scored, strict):
        row["p_holm"] = p
        row["verdict"] = _verdict(row, p)
        if row["verdict"] == NO_DIFFERENCE:
            continue
        if only is not None and _verdict(only, p_strict) == row["verdict"]:
            continue
        if row["questions_not_fully_scored"]:
            row["notes"].append(
                f"{row['verdict']} only because of unscored or missing "
                "samples: not so on the questions both runs scored"
            )
        else:
            row["notes"].append(
                f"p Holm rises to {_p_text(p_strict)} when unscored or "
                "missing samples in other suites are left out"
            )
        row["verdict"] = NO_DIFFERENCE
    return {
        "run_a": str(dir_a),
        "run_b": str(dir_b),
        "alpha": ALPHA,
        "p_adjustment": f"Holm over {len(tested)} suite(s)",
        "suites": sorted(rows, key=lambda r: str(r["suite"])),
    }


def _p_text(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def format_table(report: Dict[str, Any]) -> str:
    """The report as a short plain-text table, its notes below it."""
    header = ["Suite", "N", "A", "B", "B-A", "95% CI", "W/L/T", "p", "p Holm"]
    lines, below = [header + ["Verdict"]], []
    for r in report["suites"]:
        label = str(r["suite"])
        if "model_short" in r:
            label += f" [{r['model_short']}, {r['format']}]"
        if not r["comparable"]:
            lines.append([label] + ["-"] * 8 + [r["verdict"]])
            below.append(f"{label}: not comparable: {r['reason']}")
            continue
        ci = r["ci95"]
        lines.append(
            [
                label,
                str(r["questions"]),
                f"{r['score_a']:.2f}",
                f"{r['score_b']:.2f}",
                f"{r['difference']:+.2f}",
                f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "-",
                f"{r['b_wins']}/{r['b_losses']}/{r['ties']}",
                _p_text(r["p_value"]),
                _p_text(r["p_holm"]),
                r["verdict"],
            ]
        )
        below += [f"{label}: {note}" for note in r["notes"]]
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    text = [
        "  ".join([c.ljust(w) for c, w in zip(line, widths)] + [line[-1]])
        for line in lines
    ]
    text.insert(1, "-" * max(len(t) for t in text))
    return "\n".join(
        [f"A = {report['run_a']}", f"B = {report['run_b']}", ""]
        + text
        + [
            "",
            "N: questions paired; W/L/T: questions where B scores higher / "
            "lower / the same.",
            f"Verdicts use p Holm < {report['alpha']} "
            f"({report['p_adjustment']}); intervals are per suite, "
            "not adjusted.",
            "'no clear difference' does not show the runs are equal: read "
            "the interval.",
        ]
        + [f"  - {note}" for note in below]
    )


def write_report(report: Dict[str, Any], out_dir: Path) -> Path:
    """Write comparison.json into a new directory of its own (`out_dir`, else
    <name>-2, ...) and return its path."""
    from .utils.log_manager import create_unique_dir, write_redacted_json

    directory = create_unique_dir(Path(out_dir).parent, Path(out_dir).name)
    path = directory / "comparison.json"
    write_redacted_json(path, json.loads(json.dumps(report, default=str)))
    return path
