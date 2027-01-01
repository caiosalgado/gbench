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

"""FLEURS multilingual ASR evaluation suite.

Evaluates multilingual speech recognition on `google/fleurs` (`test` split)
across a default set of 10 languages spanning Latin, CJK, Devanagari, and
Arabic scripts (configurable via `GBENCH_FLEURS_LANGS`). Uses CER (%) for
CJK/Thai/Lao languages and WER (%) for space-delimited languages, reported as
the macro average across languages (`higher_is_better=False`).

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_FLEURS_ASR_TEMPERATURE).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from .audio_common import (
    CER_LANGUAGES,
    AudioPrerequisiteError,
    audio_infra_required_result,
    audio_input_part,
    corpus_cer_pct,
    corpus_wer_pct,
    flag_audio_cap,
    normalize_asr_text,
    probe_audio_capability,
)
from .base import OfficialSampling, apply_shard, is_scored, run_eval_suite
from .dataset_utils import load_hub_parquet
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import allocate_limit, parse_shard, presharded_for_base, stratified_sample

logger = logging.getLogger(__name__)

PILLAR = "Audio & Speech Understanding"
DOCS_URL = "docs/evals/fleurs_asr.md"

DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DEFAULT_FLEURS_LANGS = (
    "en_us",
    "es_419",
    "fr_fr",
    "de_de",
    "pt_br",
    "cmn_hans_cn",
    "ja_jp",
    "ko_kr",
    "hi_in",
    "ar_eg",
)

OFFICIAL_SAMPLING = OfficialSampling(
    reference="google/fleurs (Conneau et al., 2022)",
    send_temperature=False,
    send_max_tokens=False,
)


def _selected_langs() -> List[str]:
    raw = os.environ.get("GBENCH_FLEURS_LANGS", "").strip()
    if not raw:
        return list(DEFAULT_FLEURS_LANGS)
    langs = list(dict.fromkeys(x.strip().lower() for x in raw.split(",") if x.strip()))
    return langs or list(DEFAULT_FLEURS_LANGS)


def _load_fleurs_lang_rows(lang: str) -> List[Dict[str, Any]]:
    from datasets import Audio

    ds = load_hub_parquet(
        DATASET_ID, f"parquet-data/{lang}/test-*.parquet",
        revision=DATASET_REVISION)
    ds = ds.cast_column("audio", Audio(decode=False))
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(ds):
        text = str(item.get("raw_transcription") or item.get("transcription") or "").strip()
        if not text:
            continue
        rows.append({
            "row_idx": idx,
            "lang": lang,
            "sample_id": str(item.get("id") or f"{lang}_{idx}"),
            "text": text,
            "audio": item["audio"],
        })
    return rows


def _load_fleurs_samples(
    limit: Optional[int] = None,
) -> Tuple[List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]], Dict[str, int]]:
    langs = _selected_langs()
    limited = limit is not None and limit > 0
    sharded_by_lang: Dict[str, List[Dict[str, Any]]] = {}

    if limited:
        # Phase 1: pre-allocate without downloading zero-share languages; fall back to
        # full available counts only if any selected language fell short after sharding.
        pre_shares = allocate_limit(limit, langs, seed="fleurs_asr")
        active_langs = [lang for lang in langs if (pre_shares.get(lang) or 0) > 0]
        for lang in active_langs:
            sharded_by_lang[lang], _ = apply_shard(
                _load_fleurs_lang_rows(lang), eval_name=f"fleurs_asr:{lang}"
            )
        if all(len(sharded_by_lang[lang]) >= int(pre_shares[lang] or 0) for lang in active_langs):
            shares = pre_shares
            for lang in langs:
                sharded_by_lang.setdefault(lang, [])
        else:
            for lang in langs:
                if lang not in sharded_by_lang:
                    sharded_by_lang[lang], _ = apply_shard(
                        _load_fleurs_lang_rows(lang), eval_name=f"fleurs_asr:{lang}"
                    )
            shares = allocate_limit(
                limit,
                langs,
                available={k: len(v) for k, v in sharded_by_lang.items()},
                seed="fleurs_asr",
            )
    else:
        for lang in langs:
            sharded_by_lang[lang], _ = apply_shard(
                _load_fleurs_lang_rows(lang), eval_name=f"fleurs_asr:{lang}"
            )
        shares = {lang: None for lang in langs}

    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    per_setting: Dict[str, int] = {}
    for lang in langs:
        rows = sharded_by_lang[lang]
        take = shares.get(lang)
        if limited:
            if not take:
                # 0 share: never call stratified_sample(..., 0) where 0 means "no limit".
                per_setting[lang] = 0
                continue
            if take < len(rows):
                rows = stratified_sample(rows, take, key_fn=lambda r: r["lang"], seed=f"fleurs_{lang}")
        per_setting[lang] = len(rows)
        prompt_text = (
            f"Transcribe the spoken audio in language code '{lang}' verbatim. "
            "Output only the transcript."
        )
        for row in rows:
            part = audio_input_part(row["audio"])
            messages = [
                {
                    "role": "user",
                    "content": [
                        part,
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            meta = {
                "category": lang,
                "lang": lang,
                "sample_id": row["sample_id"],
                "sample_key": f"{lang}:{row['sample_id']}",
                "global_idx": row["row_idx"],
            }
            samples.append((messages, row["text"], meta))

    return samples, per_setting


def _score_utterance(response_text: str, gold_text: str) -> bool:
    return normalize_asr_text(response_text) == normalize_asr_text(gold_text)


def run_fleurs_asr(
    model_name: str,
    base_url: str,
    concurrency: int = 8,
    limit: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run FLEURS multilingual ASR and report macro-averaged WER/CER (%)."""
    ok, reason = probe_audio_capability(base_url, model_name)
    if not ok:
        return audio_infra_required_result(
            "fleurs_asr",
            PILLAR,
            reason,
            higher_is_better=False,
            metric="wer_cer_pct",
        )

    try:
        samples, per_setting = _load_fleurs_samples(limit=limit)
    except AudioPrerequisiteError as exc:
        return audio_infra_required_result(
            "fleurs_asr",
            PILLAR,
            str(exc),
            higher_is_better=False,
            metric="wer_cer_pct",
        )

    if not samples and not parse_shard(os.environ.get("GBENCH_SHARD")):
        return audio_infra_required_result(
            "fleurs_asr",
            PILLAR,
            "FLEURS dataset yielded 0 samples.",
            higher_is_better=False,
            metric="wer_cer_pct",
        )

    eval_plan = eval_limit_plan(
        "fleurs_asr",
        limit,
        len(samples),
        per_setting=per_setting,
        attempts=base_attempts(),
        unit="generations",
    )
    res = run_eval_suite(
        eval_name="fleurs_asr",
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
    """Compute FLEURS macro WER/CER headline, per-language scores, and comparability reasons.

    Shared by single runs and `merge_shards` (via `merge.merge_and_finish`) so N merged
    shards produce the same result as one unsharded run.
    """
    from .base import add_comparability_reason, finalize_shard_fields

    by_lang: Dict[str, Tuple[List[str], List[str]]] = {}
    for t in res.get("sample_traces") or []:
        if not is_scored(t) or t.get("response_text") is None:
            continue
        lang = str(t.get("category") or (t.get("meta") or {}).get("lang") or "en_us")
        by_lang.setdefault(lang, ([], []))
        by_lang[lang][0].append(str(t.get("gold_answer") or ""))
        by_lang[lang][1].append(str(t.get("response_text") or ""))

    headline: Dict[str, float] = {}
    lang_scores: List[float] = []
    cat_acc: Dict[str, Dict[str, Any]] = {}
    for lang, (refs, hyps) in sorted(by_lang.items()):
        if not refs:
            continue
        if lang in CER_LANGUAGES:
            err = corpus_cer_pct(refs, hyps)
            headline[f"{lang}_cer_pct"] = err
            cat_metric = "cer_pct"
        else:
            err = corpus_wer_pct(refs, hyps)
            headline[f"{lang}_wer_pct"] = err
            cat_metric = "wer_pct"
        lang_scores.append(err)
        cat_acc[lang] = {
            "total": len(refs),
            "correct": 0,
            "accuracy": err,
            "metric": cat_metric,
            "higher_is_better": False,
        }

    macro_err = round(sum(lang_scores) / len(lang_scores), 4) if lang_scores else None
    headline["macro_wer_cer_pct"] = macro_err if macro_err is not None else 0.0
    res["accuracy"] = macro_err
    res["higher_is_better"] = False
    res["metric"] = "wer_cer_pct"
    res["headline_metrics"] = headline
    res["category_accuracy"] = cat_acc

    # flag_audio_cap's reason stays: a merge may run where the variable is not set
    capped = [r for r in str(res.get("leaderboard_comparable_reason")).split("; ")
              if r.startswith("audio clips capped at ")]
    res["leaderboard_comparable"] = not capped
    res["leaderboard_comparable_reason"] = "; ".join(capped) or None
    if len(cat_acc) < 102:
        add_comparability_reason(
            res,
            f"language subset ({len(cat_acc)} of 102 FLEURS languages)",
        )
    limit = (res.get("eval_limit_plan") or {}).get("limit")
    if limit:
        add_comparability_reason(res, f"subset run (--eval-limit {limit})")
    if res.get("status") != "success":
        add_comparability_reason(res, f"status={res.get('status')}")
    return finalize_shard_fields(res)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: recompute macro WER/CER over the union of shard traces."""
    from ...merge import merge_and_finish

    return merge_and_finish("fleurs_asr", results, _finish)
