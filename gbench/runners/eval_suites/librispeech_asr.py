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

"""LibriSpeech ASR evaluation suite (test-clean and test-other).

Evaluates automatic speech recognition on `openslr/librispeech_asr` (`clean`
and `other` configs, `test` split) by corpus WER (%) after Whisper's English
text normalizer, as Whisper's paper, Qwen2-Audio's evaluation code and
lmms-eval do. Lower is better (`higher_is_better=False`).

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_LIBRISPEECH_ASR_TEMPERATURE).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from .audio_common import (
    AudioPrerequisiteError,
    audio_infra_required_result,
    audio_input_part,
    corpus_wer_pct,
    flag_audio_cap,
    normalize_english_text,
    probe_audio_capability,
)
from .base import OfficialSampling, apply_shard, is_scored, run_eval_suite
from .dataset_utils import load_hub_parquet
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import allocate_limit, parse_shard, presharded_for_base, stratified_sample

logger = logging.getLogger(__name__)

PILLAR = "Audio & Speech Understanding"
DOCS_URL = "docs/evals/librispeech_asr.md"

DATASET_ID = "openslr/librispeech_asr"
DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
SPLITS = ("clean", "other")

OFFICIAL_SAMPLING = OfficialSampling(
    reference="openslr/librispeech_asr (test-clean, test-other)",
    send_temperature=False,
    send_max_tokens=False,
)

TRANSCRIBE_PROMPT = (
    "Transcribe the speech in the audio verbatim. "
    "Output only the transcript with no commentary or formatting."
)


def _load_librispeech_split_rows(cfg_name: str) -> List[Dict[str, Any]]:
    from datasets import Audio

    ds = load_hub_parquet(
        DATASET_ID, f"{cfg_name}/test/*.parquet", revision=DATASET_REVISION)
    ds = ds.cast_column("audio", Audio(decode=False))
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(ds):
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        rows.append({
            "row_idx": idx,
            "split": cfg_name,
            "sample_id": str(item.get("id") or f"{cfg_name}_{idx}"),
            "text": text,
            "audio": item["audio"],
        })
    return rows


def _load_librispeech_samples(
    limit: Optional[int] = None,
) -> Tuple[List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]], Dict[str, int]]:
    splits = list(SPLITS)
    limited = limit is not None and limit > 0
    sharded_by_split: Dict[str, List[Dict[str, Any]]] = {}

    if limited:
        # Phase 1: pre-allocate without downloading zero-share splits; fall back to
        # full available counts only if any selected split fell short after sharding.
        pre_shares = allocate_limit(limit, splits, seed="librispeech_asr")
        active_splits = [sp for sp in splits if (pre_shares.get(sp) or 0) > 0]
        for cfg_name in active_splits:
            sharded_by_split[cfg_name], _ = apply_shard(
                _load_librispeech_split_rows(cfg_name), eval_name=f"librispeech_asr:{cfg_name}"
            )
        if all(len(sharded_by_split[sp]) >= int(pre_shares[sp] or 0) for sp in active_splits):
            shares = pre_shares
            for cfg_name in splits:
                sharded_by_split.setdefault(cfg_name, [])
        else:
            for cfg_name in splits:
                if cfg_name not in sharded_by_split:
                    sharded_by_split[cfg_name], _ = apply_shard(
                        _load_librispeech_split_rows(cfg_name),
                        eval_name=f"librispeech_asr:{cfg_name}",
                    )
            shares = allocate_limit(
                limit,
                splits,
                available={k: len(v) for k, v in sharded_by_split.items()},
                seed="librispeech_asr",
            )
    else:
        for cfg_name in splits:
            sharded_by_split[cfg_name], _ = apply_shard(
                _load_librispeech_split_rows(cfg_name), eval_name=f"librispeech_asr:{cfg_name}"
            )
        shares = {cfg_name: None for cfg_name in splits}

    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    per_setting: Dict[str, int] = {}
    for cfg_name in splits:
        rows = sharded_by_split[cfg_name]
        take = shares.get(cfg_name)
        if limited:
            if not take:
                # 0 share: never call stratified_sample(..., 0) where 0 means "no limit".
                per_setting[f"test_{cfg_name}"] = 0
                continue
            if take < len(rows):
                rows = stratified_sample(rows, take, key_fn=lambda r: r["split"], seed=f"libri_{cfg_name}")
        per_setting[f"test_{cfg_name}"] = len(rows)
        for row in rows:
            part = audio_input_part(row["audio"])
            messages = [
                {
                    "role": "user",
                    "content": [
                        part,
                        {"type": "text", "text": TRANSCRIBE_PROMPT},
                    ],
                }
            ]
            meta = {
                "category": f"test_{cfg_name}",
                "split": cfg_name,
                "sample_id": row["sample_id"],
                "sample_key": f"{cfg_name}:{row['sample_id']}",
                "global_idx": row["row_idx"],
            }
            samples.append((messages, row["text"], meta))

    return samples, per_setting


def _score_utterance(response_text: str, gold_text: str) -> bool:
    """Exact normalized match flag per utterance (headline uses corpus WER)."""
    return (normalize_english_text(response_text)
            == normalize_english_text(gold_text))


def check_normalizer() -> Tuple[bool, str]:
    """(False, reason) if a package that the normalizer imports is missing."""
    try:
        normalize_english_text("")
    except ImportError as e:
        return False, (f"[INFRA REQUIRED] Whisper's text normalizer: {e} "
                       "(pip install -e '.[evals]')")
    return True, ""


def run_librispeech_asr(
    model_name: str,
    base_url: str,
    concurrency: int = 8,
    limit: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run LibriSpeech ASR (test-clean and test-other) and score corpus WER (%)."""
    ok, reason = check_normalizer()
    if ok:
        ok, reason = probe_audio_capability(base_url, model_name)
    if not ok:
        return audio_infra_required_result(
            "librispeech_asr",
            PILLAR,
            reason,
            higher_is_better=False,
            metric="wer_pct",
        )

    try:
        samples, per_setting = _load_librispeech_samples(limit=limit)
    except AudioPrerequisiteError as exc:
        return audio_infra_required_result(
            "librispeech_asr",
            PILLAR,
            str(exc),
            higher_is_better=False,
            metric="wer_pct",
        )

    if not samples and not parse_shard(os.environ.get("GBENCH_SHARD")):
        return audio_infra_required_result(
            "librispeech_asr",
            PILLAR,
            "LibriSpeech dataset yielded 0 samples.",
            higher_is_better=False,
            metric="wer_pct",
        )

    eval_plan = eval_limit_plan(
        "librispeech_asr",
        limit,
        len(samples),
        per_setting=per_setting,
        attempts=base_attempts(),
        unit="generations",
    )
    res = run_eval_suite(
        eval_name="librispeech_asr",
        model_name=model_name,
        base_url=base_url,
        samples=presharded_for_base(samples),
        eval_fn=_score_utterance,
        concurrency=concurrency,
        official_sampling=OFFICIAL_SAMPLING,
        thinking=bool(kwargs.get("enable_thinking", False)),
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
    )
    res["eval_limit_plan"] = eval_plan
    flag_audio_cap(res)
    return _finish(res)


def _finish(res: Dict[str, Any]) -> Dict[str, Any]:
    """Compute LibriSpeech corpus WER headline, breakdowns, and comparability reasons.

    Shared by single runs and `merge_shards` (via `merge.merge_and_finish`) so N merged
    shards produce the same result as one unsharded run.
    """
    from .base import add_comparability_reason, finalize_shard_fields

    traces = res.get("sample_traces") or []
    split_pairs: Dict[str, Tuple[List[str], List[str]]] = {
        "clean": ([], []),
        "other": ([], []),
    }
    for t in traces:
        if not is_scored(t) or t.get("response_text") is None:
            continue
        cat = str(t.get("category") or (t.get("meta") or {}).get("split") or "test_clean")
        sp = cat.removeprefix("test_")
        if sp not in split_pairs:
            split_pairs[sp] = ([], [])
        split_pairs[sp][0].append(str(t.get("gold_answer") or ""))
        split_pairs[sp][1].append(str(t.get("response_text") or ""))

    headline: Dict[str, float] = {}
    split_wers: List[float] = []
    cat_acc: Dict[str, Dict[str, Any]] = {}
    for sp in SPLITS:
        refs, hyps = split_pairs[sp]
        if refs:
            wer = corpus_wer_pct(refs, hyps, normalize_english_text)
            headline[f"test_{sp}_wer_pct"] = wer
            split_wers.append(wer)
            cat_acc[f"test_{sp}"] = {
                "total": len(refs),
                "correct": 0,
                "accuracy": wer,
                "metric": "wer_pct",
                "higher_is_better": False,
            }

    avg_wer = round(sum(split_wers) / len(split_wers), 4) if split_wers else None
    headline["avg_wer_pct"] = avg_wer if avg_wer is not None else 0.0
    res["accuracy"] = avg_wer
    res["higher_is_better"] = False
    res["metric"] = "wer_pct"
    res["headline_metrics"] = headline
    res["category_accuracy"] = cat_acc

    # flag_audio_cap's reason stays: a merge may run where the variable is not set
    capped = [r for r in str(res.get("leaderboard_comparable_reason")).split("; ")
              if r.startswith("audio clips capped at ")]
    res["leaderboard_comparable"] = not capped
    res["leaderboard_comparable_reason"] = "; ".join(capped) or None
    limit = (res.get("eval_limit_plan") or {}).get("limit")
    if limit:
        add_comparability_reason(res, f"subset run (--eval-limit {limit})")
    if res.get("status") != "success":
        add_comparability_reason(res, f"status={res.get('status')}")
    return finalize_shard_fields(res)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: recompute corpus WER over the union of shard traces."""
    from ...merge import merge_and_finish

    return merge_and_finish("librispeech_asr", results, _finish)
