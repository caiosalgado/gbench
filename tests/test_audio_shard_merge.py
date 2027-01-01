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

"""Shard-merge tests for the non-count audio eval suites.

`librispeech_asr`, `fleurs_asr`, and `spoken_squad` support `--shard I/N` but
report corpus WER, macro WER/CER, and mean Token F1 rather than a count of
right replies. Their `merge_shards` hooks delegate to `merge.merge_and_finish`
so merging N shards produces the same score, breakdowns, and comparability
fields as a single unsharded run.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import pytest

from gbench import merge
from gbench.runners.eval_suites import base, fleurs_asr, librispeech_asr, spoken_squad
from gbench.runners.evals import MIXED_REPLIES_REASON


def _figures(result: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        k: v
        for k, v in result.items()
        if k not in merge.SHARD_FIELDS
        and k
        not in (
            "sample_traces",
            "status_reason",
            "duration_s",
            "duration_s_by_shard",
            "attempts",
            "run_shape",
            "started_at",
            "finished_at",
        )
    }
    return out


def _fake_audio_part(_audio: Any) -> Dict[str, Any]:
    return {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}


def _make_fake_run(suite_name: str, replies: Dict[str, Tuple[str, bool]]):
    """Return a fake `base.run_eval_suite` that scores using `replies`."""

    def _run(**kwargs):
        samples = kwargs["samples"]
        eval_fn = kwargs["eval_fn"]
        traces = []
        correct = 0
        failed = 0
        idx = 0
        for entry in samples:
            if entry is None:
                continue
            _msgs, gold, meta = entry
            key = meta["sample_key"]
            text, ok = replies[key]
            if not ok:
                failed += 1
                traces.append(
                    {
                        "sample_idx": idx,
                        "global_idx": meta["global_idx"],
                        "sample_key": key,
                        "category": meta["category"],
                        "gold_answer": gold,
                        "response_text": None,
                        "is_correct": False,
                        "status": "FAILED",
                        "error": "endpoint error",
                        "scoring_excluded": True,
                    }
                )
                idx += 1
                continue
            is_right = bool(eval_fn(text, gold))
            if is_right:
                correct += 1
            traces.append(
                {
                    "sample_idx": idx,
                    "global_idx": meta["global_idx"],
                    "sample_key": key,
                    "category": meta["category"],
                    "gold_answer": gold,
                    "response_text": text,
                    "is_correct": is_right,
                    "status": "OK",
                    "error": None,
                }
            )
            idx += 1
        scored = len(traces) - failed
        acc = round(correct / scored * 100.0, 2) if scored else None
        cats: Dict[str, Dict[str, int]] = {}
        for t in traces:
            if t.get("scoring_excluded"):
                continue
            c = t.get("category") or "default"
            slot = cats.setdefault(c, {"correct": 0, "total": 0})
            slot["total"] += 1
            if t.get("is_correct"):
                slot["correct"] += 1
        category_accuracy = {
            c: {
                "correct": s["correct"],
                "total": s["total"],
                "accuracy": round(s["correct"] / s["total"] * 100.0, 2) if s["total"] else None,
            }
            for c, s in cats.items()
        }
        status = "completed_with_errors" if failed else "success"
        result = {
            "benchmark_type": "eval",
            "eval_name": suite_name,
            "model_name": kwargs["model_name"],
            "total_questions": len(traces),
            "correct_answers": correct,
            "failed_requests": failed,
            "scoring_excluded": failed,
            "effective_n": scored,
            "accuracy": acc,
            "category_accuracy": category_accuracy,
            "status": status,
            "status_reason": f"{failed} failed" if failed else None,
            "duration_s": 0.1,
            "sample_traces": traces,
        }
        return base.finalize_shard_fields(result)

    return _run


def _librispeech_fixture(monkeypatch):
    rows = []
    for sp, texts in (
        ("clean", ["the quick brown fox", "hello world today", "one two three four"]),
        ("other", ["she sells sea shells", "a stitch in time", "good morning everyone"]),
    ):
        for i, text in enumerate(texts):
            rows.append((sp, f"{sp}_{i}", text))

    def _loader(limit=None):
        all_rows = [
            {
                "row_idx": idx,
                "sample_id": sid,
                "split": sp,
                "text": text,
            }
            for idx, (sp, sid, text) in enumerate(rows)
        ]
        sharded, _ = base.apply_shard(all_rows, eval_name="librispeech_asr")
        samples = []
        per_setting = {"clean": 0, "other": 0}
        for r in sharded:
            per_setting[r["split"]] += 1
            samples.append(
                (
                    [{"role": "user", "content": [_fake_audio_part(None)]}],
                    r["text"],
                    {
                        "category": f"test_{r['split']}",
                        "split": r["split"],
                        "sample_id": r["sample_id"],
                        "sample_key": f"{r['split']}:{r['sample_id']}",
                        "global_idx": r["row_idx"],
                    },
                )
            )
        return samples, per_setting

    replies = {
        "clean:clean_0": ("the quick brown fox", True),
        "clean:clean_1": ("hello there today", True),
        "clean:clean_2": ("one two", True),
        "other:other_0": ("she sells shells", True),
        "other:other_1": ("a stitch in time saves nine", True),
        "other:other_2": ("", False),
    }
    monkeypatch.setattr(librispeech_asr, "check_normalizer", lambda: (True, ""))
    monkeypatch.setattr(librispeech_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(librispeech_asr, "_load_librispeech_samples", _loader)
    monkeypatch.setattr(librispeech_asr, "run_eval_suite", _make_fake_run("librispeech_asr", replies))
    try:
        import more_itertools  # noqa: F401
    except ImportError:
        monkeypatch.setattr(librispeech_asr, "normalize_english_text", lambda s: s.lower().strip())
    return librispeech_asr.run_librispeech_asr, "librispeech_asr"


def _fleurs_fixture(monkeypatch):
    rows = [
        ("en_us", "en_0", "the weather is nice today"),
        ("en_us", "en_1", "open source models are useful"),
        ("cmn_hans_cn", "zh_0", "今天天气很好"),
        ("cmn_hans_cn", "zh_1", "人工智能发展很快"),
        ("fr_fr", "fr_0", "bonjour tout le monde"),
        ("fr_fr", "fr_1", "il fait beau aujourd'hui"),
    ]

    def _loader(limit=None):
        all_rows = [
            {"row_idx": idx, "lang": lang, "sample_id": sid, "text": text}
            for idx, (lang, sid, text) in enumerate(rows)
        ]
        sharded, _ = base.apply_shard(all_rows, eval_name="fleurs_asr")
        samples = []
        per_setting: Dict[str, int] = {}
        for r in sharded:
            per_setting[r["lang"]] = per_setting.get(r["lang"], 0) + 1
            samples.append(
                (
                    [{"role": "user", "content": [_fake_audio_part(None)]}],
                    r["text"],
                    {
                        "category": r["lang"],
                        "lang": r["lang"],
                        "sample_id": r["sample_id"],
                        "sample_key": f"{r['lang']}:{r['sample_id']}",
                        "global_idx": r["row_idx"],
                    },
                )
            )
        return samples, per_setting

    replies = {
        "en_us:en_0": ("the weather is nice today", True),
        "en_us:en_1": ("open source model are useful", True),
        "cmn_hans_cn:zh_0": ("今天天气很好", True),
        "cmn_hans_cn:zh_1": ("人工智能非常快", True),
        "fr_fr:fr_0": ("bonjour le monde", True),
        "fr_fr:fr_1": ("il fait beau aujourd'hui", True),
    }
    monkeypatch.setattr(fleurs_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(fleurs_asr, "_load_fleurs_samples", _loader)
    monkeypatch.setattr(fleurs_asr, "run_eval_suite", _make_fake_run("fleurs_asr", replies))
    return fleurs_asr.run_fleurs_asr, "fleurs_asr"


def _spoken_squad_fixture(monkeypatch):
    rows = [
        ("sq_0", ["the red fox"]),
        ("sq_1", ["paris france"]),
        ("sq_2", ["forty two"]),
        ("sq_3", ["new york city"]),
        ("sq_4", ["alan turing"]),
        ("sq_5", ["mount everest"]),
    ]

    def _loader(limit=None):
        all_rows = [
            {"row_idx": idx, "sample_id": sid, "answers": ans}
            for idx, (sid, ans) in enumerate(rows)
        ]
        sharded, _ = base.apply_shard(all_rows, eval_name="spoken_squad")
        return [
            (
                [{"role": "user", "content": [_fake_audio_part(None)]}],
                r["answers"],
                {
                    "category": "spoken_qa",
                    "sample_id": r["sample_id"],
                    "sample_key": r["sample_id"],
                    "global_idx": r["row_idx"],
                },
            )
            for r in sharded
        ]

    replies = {
        "sq_0": ("the red fox", True),
        "sq_1": ("paris", True),
        "sq_2": ("forty", True),
        "sq_3": ("boston", True),
        "sq_4": ("alan turing", True),
        "sq_5": ("mount", True),
    }
    monkeypatch.setattr(spoken_squad, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(spoken_squad, "_load_spoken_squad_samples", _loader)
    monkeypatch.setattr(spoken_squad, "run_eval_suite", _make_fake_run("spoken_squad", replies))
    return spoken_squad.run_spoken_squad, "spoken_squad"


FIXTURES = [_librispeech_fixture, _fleurs_fixture, _spoken_squad_fixture]


def _run_whole_and_shards(monkeypatch, fixture_fn, n_shards: int):
    runner, suite_name = fixture_fn(monkeypatch)
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    whole = json.loads(json.dumps(runner("test-model", "http://127.0.0.1:8000/v1")))

    shards: List[Dict[str, Any]] = []
    for i in range(1, n_shards + 1):
        monkeypatch.setenv("GBENCH_SHARD", f"{i}/{n_shards}")
        shard = runner("test-model", "http://127.0.0.1:8000/v1")
        shards.append(json.loads(json.dumps(shard)))
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    return suite_name, whole, shards


@pytest.mark.parametrize("fixture_fn", FIXTURES)
@pytest.mark.parametrize("n_shards", [2, 3])
def test_audio_suites_merge_shards_matches_whole_run(monkeypatch, fixture_fn, n_shards):
    suite_name, whole, shards = _run_whole_and_shards(monkeypatch, fixture_fn, n_shards)
    merged = json.loads(json.dumps(merge.merge_suite(suite_name, shards)))

    assert _figures(merged) == _figures(whole)
    assert len(merged["sample_traces"]) == len(whole["sample_traces"])


@pytest.mark.parametrize("fixture_fn", FIXTURES)
def test_audio_merge_refuses_tampered_shard_score(monkeypatch, fixture_fn):
    suite_name, _whole, shards = _run_whole_and_shards(monkeypatch, fixture_fn, 2)
    shards[1]["accuracy"] = (shards[1]["accuracy"] or 0.0) + 5.0
    with pytest.raises(merge.MergeError, match=f"{suite_name}: the traces of shard 2/2 give the score"):
        merge.merge_suite(suite_name, shards)


@pytest.mark.parametrize("fixture_fn", FIXTURES)
def test_audio_merge_preserves_mixed_replies_and_ignores_host_shard(monkeypatch, fixture_fn):
    suite_name, whole, shards = _run_whole_and_shards(monkeypatch, fixture_fn, 2)
    base.add_comparability_reason(shards[1], MIXED_REPLIES_REASON)
    monkeypatch.setenv("GBENCH_SHARD", "2/2")
    merged = merge.merge_suite(suite_name, shards)
    assert os.environ["GBENCH_SHARD"] == "2/2"
    assert merged["leaderboard_comparable"] is False
    assert MIXED_REPLIES_REASON in str(merged["leaderboard_comparable_reason"])
    assert merged["accuracy"] == whole["accuracy"]


@pytest.mark.parametrize("fixture_fn", FIXTURES)
@pytest.mark.parametrize("run_cap,merge_cap", [("5", ""), ("", "5")])
def test_audio_merge_reports_the_audio_cap_of_the_run(monkeypatch, fixture_fn, run_cap, merge_cap):
    monkeypatch.setenv("GBENCH_AUDIO_MAX_DURATION_S", run_cap)
    suite_name, whole, shards = _run_whole_and_shards(monkeypatch, fixture_fn, 2)
    monkeypatch.setenv("GBENCH_AUDIO_MAX_DURATION_S", merge_cap)
    merged = json.loads(json.dumps(merge.merge_suite(suite_name, shards)))

    reason = merged["leaderboard_comparable_reason"] or ""
    assert ("audio clips capped at 5 s" in reason) is bool(run_cap)
    assert _figures(merged) == _figures(whole)
