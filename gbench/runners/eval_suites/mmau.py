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

"""MMAU (Massive Multi-Task Audio Understanding) evaluation suite.

Evaluates `lmms-lab/MMAU` (`test_mini` split, 1,000 audio multiple-choice
reasoning questions across `speech`, `sound`, and `music` tasks). Reports
overall accuracy (%) and per-task breakdowns (`higher_is_better=True`).

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_MMAU_TEMPERATURE).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from .audio_common import (
    AudioPrerequisiteError,
    audio_infra_required_result,
    audio_input_part,
    flag_audio_cap,
    normalize_asr_text,
    probe_audio_capability,
)
from .base import OfficialSampling, apply_shard, is_scored, run_eval_suite
from .dataset_utils import load_hub_parquet
from .limit_plan import base_attempts, eval_limit_plan
from .option_letters import extract_letter
from .sampling import presharded_for_base, stratified_sample

logger = logging.getLogger(__name__)

PILLAR = "Audio & Speech Understanding"
DOCS_URL = "docs/evals/mmau.md"

DATASET_ID = "lmms-lab/MMAU"
DATASET_REVISION = "bd09999670e77f5452c23a09435ee437bd0e1406"

OFFICIAL_SAMPLING = OfficialSampling(
    reference="lmms-lab/MMAU (Sakshi et al., 2024)",
    send_temperature=False,
    send_max_tokens=False,
)

_CHOICE_LETTERS = "ABCDEFGHIJ"


def _parse_choices(raw_choices: Any) -> List[str]:
    if isinstance(raw_choices, (list, tuple)):
        return [str(c).strip() for c in raw_choices if str(c).strip()]
    if isinstance(raw_choices, str):
        text = raw_choices.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(c).strip() for c in parsed if str(c).strip()]
            except json.JSONDecodeError:
                pass
    return []


def _load_mmau_samples(
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    from datasets import Audio

    ds = load_hub_parquet(
        DATASET_ID, "data/test_mini-*.parquet", revision=DATASET_REVISION)
    ds = ds.cast_column("audio", Audio(decode=False))
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(ds):
        question = str(item.get("question") or "").strip()
        choices = _parse_choices(item.get("choices"))
        answer = str(item.get("answer") or "").strip()
        if not question or not choices or not answer:
            continue
        rows.append({
            "row_idx": idx,
            "sample_id": str(item.get("id") or f"mmau_{idx}"),
            "task": str(item.get("task") or "unknown").strip().lower(),
            "question": question,
            "choices": choices,
            "answer": answer,
            "audio": item["audio"],
        })

    rows, _ = apply_shard(rows, eval_name="mmau")
    if limit is not None and limit > 0 and limit < len(rows):
        rows = stratified_sample(rows, limit, key_fn=lambda r: r["task"], seed="mmau")

    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    for row in rows:
        choices = row["choices"]
        gold_letter = ""
        norm_answer = normalize_asr_text(row["answer"])
        for i, ch in enumerate(choices):
            if i < len(_CHOICE_LETTERS) and normalize_asr_text(ch) == norm_answer:
                gold_letter = _CHOICE_LETTERS[i]
                break
        choice_lines = "\n".join(
            f"{_CHOICE_LETTERS[i]}. {ch}"
            for i, ch in enumerate(choices)
            if i < len(_CHOICE_LETTERS)
        )
        prompt = (
            f"Listen to the audio and answer the multiple-choice question.\n\n"
            f"Question: {row['question']}\n\n"
            f"Options:\n{choice_lines}\n\n"
            f"Respond with the single option letter (for example, A)."
        )
        part = audio_input_part(row["audio"])
        messages = [
            {
                "role": "user",
                "content": [
                    part,
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        gold = {"letter": gold_letter, "answer": row["answer"], "choices": choices}
        meta = {
            "category": row["task"],
            "task": row["task"],
            "sample_id": row["sample_id"],
            "sample_key": row["sample_id"],
            "global_idx": row["row_idx"],
        }
        samples.append((messages, gold, meta))
    return samples


def score_mmau_response(response_text: str, gold: Dict[str, Any]) -> bool:
    """Score an MMAU multiple-choice reply by option letter or exact option text."""
    text = str(response_text or "").strip()
    if not text:
        return False
    gold_letter = str(gold.get("letter") or "").upper()
    gold_answer = str(gold.get("answer") or "")

    # Match explicit option letter first.
    choices = gold.get("choices") or []
    valid_letters = _CHOICE_LETTERS[: len(choices)] if choices else _CHOICE_LETTERS
    letter = extract_letter(text, valid_letters)
    if letter and gold_letter:
        return letter == gold_letter

    # Fallback: check normalized answer text match.
    norm_resp = normalize_asr_text(text)
    norm_gold = normalize_asr_text(gold_answer)
    if norm_gold and norm_resp == norm_gold:
        return True
    return False


def run_mmau(
    model_name: str,
    base_url: str,
    concurrency: int = 8,
    limit: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run MMAU audio understanding evaluation."""
    ok, reason = probe_audio_capability(base_url, model_name)
    if not ok:
        return audio_infra_required_result(
            "mmau",
            PILLAR,
            reason,
            higher_is_better=True,
            metric="accuracy",
        )

    try:
        samples = _load_mmau_samples(limit=limit)
    except AudioPrerequisiteError as exc:
        return audio_infra_required_result(
            "mmau",
            PILLAR,
            str(exc),
            higher_is_better=True,
            metric="accuracy",
        )

    if not samples:
        return audio_infra_required_result(
            "mmau",
            PILLAR,
            "MMAU dataset yielded 0 samples.",
            higher_is_better=True,
            metric="accuracy",
        )

    eval_plan = eval_limit_plan(
        "mmau",
        limit,
        len(samples),
        attempts=base_attempts(kwargs),
        unit="generations",
    )
    res = run_eval_suite(
        eval_name="mmau",
        model_name=model_name,
        base_url=base_url,
        samples=presharded_for_base(samples),
        eval_fn=score_mmau_response,
        concurrency=concurrency,
        official_sampling=OFFICIAL_SAMPLING,
        thinking=bool(kwargs.get("enable_thinking", False)),
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
    )
    res["eval_limit_plan"] = eval_plan

    by_task: Dict[str, List[bool]] = {}
    for t in res.get("sample_traces") or []:
        if not is_scored(t) or t.get("response_text") is None:
            continue
        task = str(t.get("category") or (t.get("meta") or {}).get("task") or "unknown")
        by_task.setdefault(task, []).append(bool(t.get("is_correct")))

    headline: Dict[str, float] = {}
    for task, vals in sorted(by_task.items()):
        if vals:
            headline[f"{task}_accuracy_pct"] = round(100.0 * sum(vals) / len(vals), 2)
    if res.get("accuracy") is not None:
        headline["overall_accuracy_pct"] = round(float(res["accuracy"]), 2)
    res["higher_is_better"] = True
    res["metric"] = "accuracy"
    res["headline_metrics"] = headline
    from .base import add_comparability_reason, get_run_knob

    res.setdefault("leaderboard_comparable", True)
    if limit:
        add_comparability_reason(res, f"subset run (--eval-limit {limit})")
    shard = kwargs.get("shard") or get_run_knob("shard")
    if shard:
        add_comparability_reason(res, f"sharded run (--shard {shard})")
    flag_audio_cap(res)
    if res.get("status") != "success":
        add_comparability_reason(res, f"status={res.get('status')}")
    return res
