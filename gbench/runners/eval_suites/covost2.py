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

"""CoVoST 2 speech translation evaluation suite: speech in, English text out.

Evaluates the test split of CoVoST 2 (https://arxiv.org/abs/2007.10310) for a
default set of 7 source languages (configurable via `GBENCH_COVOST2_LANGS`).
The model transcribes a clip and then translates it, with the prompt that the
Gemma 4 model card gives for speech translation. Each language gets the
paper's metric, corpus BLEU from sacreBLEU with its default options, and the
headline is the mean over the languages.

Sampling: follows gbench's temperature policy (override globally with
--temperature or per suite with GBENCH_COVOST2_TEMPERATURE).
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .audio_common import (
    audio_infra_required_result,
    normalize_asr_text,
    probe_audio_capability,
)
from .base import (
    OfficialSampling,
    apply_shard,
    finalize_shard_fields,
    is_scored,
    run_eval_suite,
)
from .dataset_utils import load_hub_parquet
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .sampling import presharded_for_base, stratified_sample
from .swebench_common import infra_required

PILLAR = "Audio & Speech Understanding"
DOCS_URL = "docs/evals/covost2.md"

DATASET_ID = "fixie-ai/covost2"
DATASET_REVISION = "17c8c81e331e7a6929118121771a58c7ef7331d8"

#: Every language that CoVoST 2 translates into English.
LANGUAGES = {
    "ar": "Arabic",
    "ca": "Catalan",
    "cy": "Welsh",
    "de": "German",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fr": "French",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "lv": "Latvian",
    "mn": "Mongolian",
    "nl": "Dutch",
    "pt": "Portuguese",
    "ru": "Russian",
    "sl": "Slovenian",
    "sv-SE": "Swedish",
    "ta": "Tamil",
    "tr": "Turkish",
    "zh-CN": "Chinese",
}
#: The languages of the Gemma 4 report (arXiv 2607.02770, table 7).
DEFAULT_LANGS = ("de", "es", "fr", "it", "ja", "ru", "zh-CN")

#: "Automatic Speech Translation" in the Gemma 4 model card, verbatim.
_PROMPT = (
    "Transcribe the following speech segment in {SOURCE_LANGUAGE}, then translate it into "
    "{TARGET_LANGUAGE}.\nWhen formatting the answer, first output the transcription in "
    "{SOURCE_LANGUAGE}, then one newline, then output the string '{TARGET_LANGUAGE}: ', then the "
    "translation in {TARGET_LANGUAGE}."
)

OFFICIAL_SAMPLING = OfficialSampling(
    reference="CoVoST 2 (arXiv 2007.10310)",
    send_temperature=False,
    send_max_tokens=False,
)


def _languages() -> List[str]:
    """The languages of GBENCH_COVOST2_LANGS, else the default ones."""
    names = os.environ.get("GBENCH_COVOST2_LANGS", "").split(",")
    langs = list(dict.fromkeys(name.strip() for name in names if name.strip()))
    unknown = [lang for lang in langs if lang not in LANGUAGES]
    if unknown:
        raise ValueError(
            f"GBENCH_COVOST2_LANGS: {', '.join(unknown)} is not one of {', '.join(LANGUAGES)}")
    return langs or list(DEFAULT_LANGS)


def _require_sacrebleu() -> Any:
    try:
        import sacrebleu
    except ImportError:
        raise infra_required(
            "covost2", "the BLEU scores come from sacrebleu; install it "
            "(pip install -e '.[evals]')", DOCS_URL)
    return sacrebleu


def _load_samples(
    limit: Optional[int] = None,
) -> Tuple[List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]], Dict[str, int]]:
    """This node's samples and how many of them each language has."""
    from datasets import Audio

    langs = _languages()
    clips = {lang: load_hub_parquet(
        DATASET_ID, f"{lang}_en/test-*.parquet", revision=DATASET_REVISION,
    ).cast_column("audio", Audio(decode=False)) for lang in langs}
    rows = [(lang, i) for lang in langs for i in range(len(clips[lang]))]
    rows, _ = apply_shard(rows, eval_name="covost2")
    rows = stratified_sample(rows, limit, key_fn=lambda row: row[0], seed="covost2")

    samples = []
    for lang, i in rows:
        clip = clips[lang][i]
        prompt = _PROMPT.format(SOURCE_LANGUAGE=LANGUAGES[lang], TARGET_LANGUAGE="English")
        # The clip goes out as the MP3 file it is. As 16 kHz WAV, the 7 languages' 103 hours
        # would take 16 GB of memory instead of 4.
        data = clip["audio"]["bytes"]
        if data is None:
            data = Path(clip["audio"]["path"]).read_bytes()
        audio = base64.b64encode(data).decode("ascii")
        samples.append((
            [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": audio, "format": "mp3"}},
            ]}],
            clip["translation"],
            {"category": lang, "sample_id": clip["id"], "sample_key": f"{lang}:{clip['id']}"},
        ))
    return samples, {lang: sum(row[0] == lang for row in rows) for lang in langs}


def _translation(reply: str) -> str:
    """What follows "English:" in a reply, or all of a reply that doesn't have it."""
    return reply.rsplit("English:", 1)[-1].strip()


def _is_reference(reply: str, reference: str) -> bool:
    return normalize_asr_text(_translation(reply)) == normalize_asr_text(reference)


def run_covost2(
    model_name: str,
    base_url: str,
    concurrency: int = 8,
    limit: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run CoVoST 2 speech translation into English and report the mean BLEU."""
    _require_sacrebleu()
    ok, reason = probe_audio_capability(base_url, model_name, audio_format="mp3")
    if not ok:
        return audio_infra_required_result("covost2", PILLAR, reason, metric="bleu")

    samples, per_setting = _load_samples(limit)
    plan = eval_limit_plan(
        "covost2",
        limit,
        len(samples),
        per_setting=per_setting,
        setting_noun="language",
        attempts=base_attempts(),
    )
    result = run_eval_suite(
        eval_name="covost2",
        model_name=model_name,
        base_url=base_url,
        samples=presharded_for_base(samples),
        eval_fn=_is_reference,
        concurrency=concurrency,
        official_sampling=OFFICIAL_SAMPLING,
        thinking=bool(kwargs.get("enable_thinking", False)),
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
    )
    result["eval_limit_plan"] = plan
    return _finish(result)


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The suite's result from base's, or from the merged shards' (merge_shards)."""
    by_lang: Dict[str, Tuple[List[str], List[str]]] = {}
    for trace in result.get("sample_traces") or []:
        if is_scored(trace) and trace.get("response_text") is not None:
            hypotheses, references = by_lang.setdefault(trace["category"], ([], []))
            hypotheses.append(_translation(trace["response_text"]))
            references.append(trace["gold_answer"])

    bleu = _require_sacrebleu().metrics.BLEU()
    scores = {lang: bleu.corpus_score(hypotheses, [references]).score
              for lang, (hypotheses, references) in sorted(by_lang.items())}
    mean = round(sum(scores.values()) / len(scores), 2) if scores else None
    result["accuracy"] = mean
    result["higher_is_better"] = True
    result["metric"] = "bleu"
    result["headline_metrics"] = {
        **{f"{lang}_en_bleu": round(score, 2) for lang, score in scores.items()},
        "bleu_mean": mean,
    }
    result["category_accuracy"] = {lang: {
        "total": len(by_lang[lang][0]),
        "correct": 0,
        "accuracy": round(score, 2),
        "metric": "bleu",
        "higher_is_better": True,
    } for lang, score in scores.items()}
    result["bleu_signature"] = str(bleu.get_signature()) if scores else None

    reasons = []
    if set(scores) != set(DEFAULT_LANGS):
        reasons.append(f"the mean is over {', '.join(scores) or 'no language'}, not over the "
                       f"default languages ({', '.join(DEFAULT_LANGS)})")
    limit = result["eval_limit_plan"]["limit"]
    if limit:
        reasons.append(f"subset run (--eval-limit {limit})")
    if result["temperature"]:
        reasons.append(f"temperature {result['temperature']}, not greedy")
    if result.get("decoding_penalties"):
        reasons.append(f"decoding penalties {result['decoding_penalties']}")
    cut = record_budget_cutoffs(result)
    if cut:
        reasons.append(cut)
    if result.get("status") != "success":
        reasons.append(f"status={result.get('status')}")
    result["leaderboard_comparable"] = not reasons
    result["leaderboard_comparable_reason"] = "; ".join(reasons) or None
    return finalize_shard_fields(result)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the run's own figures and reasons, over the union."""
    from ...merge import merge_and_finish
    return merge_and_finish("covost2", results, _finish)
