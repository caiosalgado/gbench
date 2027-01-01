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

"""Spoken-SQuAD spoken question-answering evaluation suite.

Evaluates `AudioLLMs/spoken_squad_test` (`test` split), where the context
passage is delivered as speech audio (`context` column) and the question is
text (`instruction` column). Reports SQuAD Token F1 (%) as the headline metric
alongside Exact Match (%) (`higher_is_better=True`).

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_SPOKEN_SQUAD_TEMPERATURE).
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from .audio_common import (
    AudioPrerequisiteError,
    audio_infra_required_result,
    audio_input_part,
    flag_audio_cap,
    probe_audio_capability,
    squad_exact_match,
    squad_token_f1,
)
from .base import OfficialSampling, apply_shard, is_scored, run_eval_suite
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import parse_shard, presharded_for_base, stratified_sample

logger = logging.getLogger(__name__)

PILLAR = "Audio & Speech Understanding"
DOCS_URL = "docs/evals/spoken_squad.md"

DATASET_ID = "AudioLLMs/spoken_squad_test"
DATASET_REVISION = "b55aab98726d0eab95eeef1ee9992a0532b3226e"

OFFICIAL_SAMPLING = OfficialSampling(
    reference="AudioLLMs/spoken_squad_test (Li et al., 2018)",
    send_temperature=False,
    send_max_tokens=False,
)


def _normalize_gold_list(raw_answer: Any) -> List[str]:
    if isinstance(raw_answer, (list, tuple)):
        return [str(a).strip() for a in raw_answer if str(a).strip()]
    if isinstance(raw_answer, dict) and "text" in raw_answer:
        return _normalize_gold_list(raw_answer["text"])
    text = str(raw_answer or "").strip()
    return [text] if text else []


def _load_spoken_squad_samples(
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    from datasets import Audio, load_dataset

    ds = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION)
    audio_col = "context" if "context" in ds.column_names else "audio"
    ds = ds.cast_column(audio_col, Audio(decode=False))

    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(ds):
        question = str(item.get("instruction") or item.get("question") or "").strip()
        answers = _normalize_gold_list(item.get("answer") or item.get("answers"))
        if not question or not answers:
            continue
        rows.append({
            "row_idx": idx,
            "sample_id": str(item.get("id") or f"spoken_squad_{idx}"),
            "question": question,
            "answers": answers,
        })

    rows, _ = apply_shard(rows, eval_name="spoken_squad")
    if limit is not None and limit > 0 and limit < len(rows):
        rows = stratified_sample(rows, limit, key_fn=lambda _: "spoken_squad", seed="spoken_squad")

    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    # The 5,351 questions share 1,896 passages: encode each one once, not once per question.
    parts: Dict[bytes, Dict[str, Any]] = {}
    for row in rows:
        audio = ds[row["row_idx"]][audio_col]
        raw = audio.get("bytes") if isinstance(audio, dict) else None
        if isinstance(raw, bytes):
            key = hashlib.sha256(raw).digest()
            if key not in parts:
                parts[key] = audio_input_part(audio)
            part = parts[key]
        else:  # Only a path, so there is nothing to compare without reading the file.
            part = audio_input_part(audio)
        prompt = (
            f"Listen to the spoken passage and answer the question concisely "
            f"using only the answer phrase.\n\nQuestion: {row['question']}"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    part,
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        meta = {
            "category": "spoken_qa",
            "sample_id": row["sample_id"],
            "sample_key": row["sample_id"],
            "global_idx": row["row_idx"],
        }
        samples.append((messages, row["answers"], meta))
    return samples


def _score_exact_match(response_text: str, gold_answers: List[str]) -> bool:
    return squad_exact_match(response_text, gold_answers) >= 1.0


def run_spoken_squad(
    model_name: str,
    base_url: str,
    concurrency: int = 8,
    limit: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run Spoken-SQuAD audio QA evaluation and report Token F1 (%) + Exact Match (%)."""
    ok, reason = probe_audio_capability(base_url, model_name)
    if not ok:
        return audio_infra_required_result(
            "spoken_squad",
            PILLAR,
            reason,
            higher_is_better=True,
            metric="token_f1_pct",
        )

    try:
        samples = _load_spoken_squad_samples(limit=limit)
    except AudioPrerequisiteError as exc:
        return audio_infra_required_result(
            "spoken_squad",
            PILLAR,
            str(exc),
            higher_is_better=True,
            metric="token_f1_pct",
        )

    if not samples and not parse_shard(os.environ.get("GBENCH_SHARD")):
        return audio_infra_required_result(
            "spoken_squad",
            PILLAR,
            "Spoken-SQuAD dataset yielded 0 samples.",
            higher_is_better=True,
            metric="token_f1_pct",
        )

    eval_plan = eval_limit_plan(
        "spoken_squad",
        limit,
        len(samples),
        attempts=base_attempts(kwargs),
        unit="generations",
    )
    res = run_eval_suite(
        eval_name="spoken_squad",
        model_name=model_name,
        base_url=base_url,
        samples=presharded_for_base(samples),
        eval_fn=_score_exact_match,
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
    """Compute Spoken-SQuAD Token F1 headline, Exact Match, and comparability reasons.

    Shared by single runs and `merge_shards` (via `merge.merge_and_finish`) so N merged
    shards produce the same result as one unsharded run.
    """
    from .base import add_comparability_reason, finalize_shard_fields

    f1_scores: List[float] = []
    em_scores: List[float] = []
    for t in res.get("sample_traces") or []:
        if not is_scored(t) or t.get("response_text") is None:
            continue
        gold = _normalize_gold_list(t.get("gold_answer"))
        pred = str(t.get("response_text") or "")
        f1 = squad_token_f1(pred, gold)
        em = squad_exact_match(pred, gold)
        t["token_f1"] = round(f1, 4)
        f1_scores.append(f1)
        em_scores.append(em)

    mean_f1 = round(100.0 * sum(f1_scores) / len(f1_scores), 2) if f1_scores else None
    mean_em = round(100.0 * sum(em_scores) / len(em_scores), 2) if em_scores else None
    res["accuracy"] = mean_f1
    res["higher_is_better"] = True
    res["metric"] = "token_f1_pct"
    res["headline_metrics"] = {
        "token_f1_pct": mean_f1 if mean_f1 is not None else 0.0,
        "exact_match_pct": mean_em if mean_em is not None else 0.0,
    }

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
    """gbench --merge: recompute mean Token F1 and Exact Match over the union of shard traces."""
    from ...merge import merge_and_finish

    return merge_and_finish("spoken_squad", results, _finish)
