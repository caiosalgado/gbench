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

# Evaluation Suite: mtob
# Description: MTOB (translation of Kalamang with one grammar book)

"""gbench native built-in runner for mtob (Long Context & Retrieval).

MTOB, Machine Translation from One Book (https://arxiv.org/abs/2309.16575):
50 sentences to translate from English into Kalamang, and 50 from Kalamang into
English. Fewer than 200 people speak Kalamang, and the web has almost no text
in it, so a model has to learn the language from the prompt.

- The prompt is that of the Gemini 1.5 report (arXiv 2403.05530, section
  12.16.13). It has a grammar book, a word list and 375 translated sentences.
- The book is the authors' version of about 100,000 tokens, with the chapters
  they found most important, or the whole one with GBENCH_MTOB_BOOK=full.
- Each direction gets corpus chrF from sacreBLEU with its default options. They
  give the authors' human translations the paper's scores. The headline is the
  mean of the two directions.

Sampling: follows gbench's temperature policy (override globally with
--temperature or per suite with GBENCH_MTOB_TEMPERATURE).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tempfile
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    OfficialSampling,
    clamp_to_context,
    download,
    effective_chat_template_kwargs,
    finalize_shard_fields,
    gbench_cache_dir,
    is_scored,
    run_eval_suite,
    strip_thinking_tags,
)
from .metrics import record_budget_cutoffs
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Long Context & Retrieval"
DOCS_URL = "docs/evals/mtob.md"

DATA_REPO = "lukemelas/mtob"
DATA_COMMIT = "0f5c939dc4e7ba7b2092eb115811941b32325667"
#: Encrypted, so that the data stays out of training sets. The password is in
#: the file's name and in the authors' README.
ARCHIVE = "dataset-encrypted-with-password-kalamang.zip"
ARCHIVE_SHA256 = "42db4e4cc5d478206ee01bf447bd3e3fa044b76fb6d83193fc46b05abbeba015"
_PASSWORD = b"kalamang"
_DOWNLOAD_TIMEOUT_S = 60

#: GBENCH_MTOB_BOOK -> the authors' file with this much of the grammar book.
#: They gave the shorter one to Claude 2, whose window had 100,000 tokens.
BOOKS = {
    "half": "resources/grammar_book_for_claude_long.txt",
    "full": "resources/grammar_book.txt",
}
#: Direction -> the letters in the names of its files, source and target
DIRECTIONS = {
    "eng_kgv": ("ek", "English", "Kalamang"),
    "kgv_eng": ("ke", "Kalamang", "English"),
}
_FULL_SIZE = 100

OFFICIAL_SAMPLING = OfficialSampling(
    reference="Gemini 1.5 report (arXiv 2403.05530), section 12.16.13: one reply "
              "with the model's default sampling parameters",
    send_temperature=False,
    send_max_tokens=False,
)


def _book() -> str:
    """The key of the book in BOOKS, from GBENCH_MTOB_BOOK."""
    book = os.environ.get("GBENCH_MTOB_BOOK", "").strip().lower() or "half"
    if book not in BOOKS:
        raise ValueError(f"GBENCH_MTOB_BOOK: {book!r} is not one of {', '.join(BOOKS)}")
    return book


def _require_sacrebleu() -> Any:
    try:
        import sacrebleu
    except ImportError:
        raise infra_required(
            "mtob", "the chrF scores come from sacrebleu; install it "
            "(pip install -e '.[evals]')", DOCS_URL)
    return sacrebleu


def _archive() -> bytes:
    """The authors' encrypted archive, from the cache or GitHub."""
    path = os.path.join(gbench_cache_dir(), "mtob", ARCHIVE)
    try:
        with open(path, "rb") as file:
            data = file.read()
    except OSError:
        data = b""
    if hashlib.sha256(data).hexdigest() == ARCHIVE_SHA256:
        return data
    url = f"https://raw.githubusercontent.com/{DATA_REPO}/{DATA_COMMIT}/{ARCHIVE}"
    try:
        data = download(url, timeout=_DOWNLOAD_TIMEOUT_S)
    except Exception as e:
        raise infra_required(
            "mtob", f"could not download {url} ({e}). Allow access to "
            f"raw.githubusercontent.com or put the file at {path}.", DOCS_URL) from e
    digest = hashlib.sha256(data).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise infra_required(
            "mtob", f"{url} has the sha256 {digest}, not {ARCHIVE_SHA256}.", DOCS_URL)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, part = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".part")
        with os.fdopen(fd, "wb") as file:
            file.write(data)
        os.replace(part, path)
    except OSError as e:
        logger.warning("[mtob] could not cache %s: %s", path, e)
    return data


def _prompt(source: str, target: str, sentence: str, book: str, words: str,
            pairs: str) -> str:
    """The prompt of the Gemini 1.5 report, section 12.16.13."""
    task = f'translating the following sentence from {source} to {target}: "{sentence}"'
    return (
        f"You are tasked with {task}.\n"
        "You will be given a field linguistics grammar book, a bilingual word list, and a "
        f"collection of parallel {source}/{target} sentences to aid you.\n"
        f'Here is the book, "A grammar of Kalamang": START OF GRAMMAR BOOK\n{book}\n'
        "END OF GRAMMAR BOOK The grammar book is now over. Remember that you are tasked with "
        f"{task}.\n"
        f"Now here is the bilingual word list: START OF WORD LIST\n{words}\n"
        "END OF WORD LIST The bilingual word list is now over. Remember that you are tasked with "
        f"{task}. You will use the same style as the parallel sentences immediately below.\n"
        "Now here is the collection of parallel sentences: START OF PARALLEL SENTENCES\n"
        f"{pairs}\n"
        "END OF PARALLEL SENTENCES The collection of parallel sentences is now over.\n"
        f"Now translate the following sentence from {source} to {target}, using the style from "
        f'the parallel sentences immediately above. Translate: "{sentence}".\n'
        "I understand that you may not be familiar enough with Kalamang to make a confident "
        "translation, but please give your best guess. Respond with only the translation and no "
        "other text."
    )


def _load_mtob_samples(
    book: str = "half",
) -> List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]]:
    with zipfile.ZipFile(io.BytesIO(_archive())) as archive:
        # Each file has BIG-bench's canary: the books as their first line, the
        # others as an entry of its own.
        def text(name: str) -> str:
            return archive.read(name, pwd=_PASSWORD).decode("utf-8")

        def sentences(name: str) -> List[Dict[str, Any]]:
            return [row for row in json.loads(text(f"splits/{name}.json")) if "original" in row]

        grammar = text(BOOKS[book]).split("\n", 1)[1].strip()
        words = json.loads(text("resources/wordlist.json"))
        train = sentences("train_examples")
        tests = {key: sentences(f"test_examples_{key}") for key, *_ in DIRECTIONS.values()}

    word_list = {
        "ek": "\n".join(f"{meaning}: {word}" for meaning, word in words["ek"].items()),
        "ke": "\n".join(f"{word} ({part_of_speech}): {meaning}"
                        for word, (part_of_speech, meaning) in words["ke"].items()),
    }
    samples = []
    for direction, (key, source, target) in DIRECTIONS.items():
        # In the training sentences, `original` is always the English one.
        pairs = "\n".join(
            "{}: {}\n{}: {}".format(source, row["original" if key == "ek" else "translation"],
                                    target, row["translation" if key == "ek" else "original"])
            for row in train)
        for row in tests[key]:
            samples.append((
                [{"role": "user", "content": _prompt(
                    source, target, row["original"], grammar, word_list[key], pairs)}],
                row["ground_truth"],
                {"category": direction, "sample_id": f"{direction}:{row['original_id']}"}))
    return samples


def _require_window(samples: List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]],
                    thinking: bool, extra_payload: Optional[Dict[str, Any]]) -> None:
    """Stop before the first request if a prompt doesn't fit the served window."""
    template = effective_chat_template_kwargs(
        (extra_payload or {}).get("chat_template_kwargs"), thinking)
    for direction in DIRECTIONS:
        longest = max((messages for messages, _gold, meta in samples
                       if meta["category"] == direction),
                      key=lambda messages: len(messages[0]["content"]))
        _max_tokens, refused = clamp_to_context(longest, None, chat_template_kwargs=template)
        if refused:
            raise infra_required(
                "mtob", f"{refused}. The half book needs a window of about 128,000 tokens, the "
                "full one (GBENCH_MTOB_BOOK=full) one of about 256,000.", DOCS_URL)


def _is_reference(reply: str, reference: str) -> bool:
    return strip_thinking_tags(reply).strip() == reference.strip()


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The suite's result from base's, or from the merged shards' (merge_shards)."""
    by_direction: Dict[str, Tuple[List[str], List[str]]] = {}
    for trace in result["sample_traces"]:
        if is_scored(trace):
            replies, references = by_direction.setdefault(trace["category"], ([], []))
            replies.append(strip_thinking_tags(trace.get("response_text") or ""))
            references.append(trace["gold_answer"])

    chrf = _require_sacrebleu().metrics.CHRF()
    scores = {direction: chrf.corpus_score(replies, [references]).score
              for direction, (replies, references) in sorted(by_direction.items())}
    mean = round(sum(scores.values()) / len(scores), 2) if scores else None
    result["accuracy"] = mean
    result["metric"] = "chrf"
    result["higher_is_better"] = True
    result["dataset"] = f"{DATA_REPO}@{DATA_COMMIT}"
    result["headline_metrics"] = {
        **{f"{direction}_chrf": round(score, 2) for direction, score in scores.items()},
        "chrf_mean": mean,
    }
    result["category_accuracy"] = {direction: {
        "total": len(by_direction[direction][0]),
        "correct": 0,
        "accuracy": round(score, 2),
        "metric": "chrf",
        "higher_is_better": True,
    } for direction, score in scores.items()}
    result["chrf_signature"] = str(chrf.get_signature()) if scores else None

    reasons = []
    plan = result["eval_limit_plan"]
    if plan["limit"] and plan["samples"] < _FULL_SIZE:
        reasons.append(f"--eval-limit subset ({plan['samples']} of {_FULL_SIZE} sentences)")
    if result["temperature"]:
        reasons.append(f"temperature {result['temperature']}, not greedy")
    if result.get("decoding_penalties"):
        reasons.append(f"decoding penalties {result['decoding_penalties']}")
    # A request without a reply is not scored, an empty reply counts.
    lost = result.get("empty_responses", 0) + sum(
        bool(trace.get("harness_error")) for trace in result["sample_traces"])
    if lost:
        reasons.append(f"{lost} request(s) failed or came back empty")
    if result["status"] != "success":
        reasons.append(f"status={result['status']}")
    cut = record_budget_cutoffs(result)
    if cut:
        reasons.append(cut)
    result["leaderboard_comparable"] = not reasons
    result["leaderboard_comparable_reason"] = "; ".join(reasons) or None
    return finalize_shard_fields(result)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the scores and the reasons over the union."""
    from ...merge import merge_and_finish
    return merge_and_finish("mtob", results, _finish)


def run_mtob(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute mtob native built-in evaluation suite."""
    _require_sacrebleu()
    book = _book()
    samples = _load_mtob_samples(book)
    extra_payload = kwargs.get("extra_payload")
    _require_window(samples, enable_thinking, extra_payload)
    result = run_eval_suite(
        eval_name="mtob",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=samples,
        eval_fn=_is_reference,
        thinking=enable_thinking,
        extra_payload=extra_payload,
        limit=kwargs.get("limit"),
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    )
    result["book"] = book
    return _finish(result)
