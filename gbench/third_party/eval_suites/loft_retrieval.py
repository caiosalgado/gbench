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


# Evaluation Suite: loft_retrieval
# Description: LOFT text retrieval over a corpus of 128k tokens (13 datasets)

"""gbench native built-in runner for loft_retrieval (Long Context & Retrieval).

LOFT's text retrieval (https://arxiv.org/abs/2406.13121): the prompt has a whole corpus of
about 128,000 tokens, and the model names the passages that answer a query. This suite runs all
13 datasets, `loft_scifact` only one of them.

- The prompts are the ones of LOFT's registry (`retrieval_<dataset>_128k_test:few_shot_with_cot`).
- TopiOCQA has conversations. Each turn is a request of its own, after the model's replies to the
  turns before it.
- Each dataset has the paper's metric: Recall@1, or MRecall@k where a query can have several gold
  passages. The headline is the mean over the datasets.
- LOFT leaves out the texts of four datasets. They come from the BEIR archives that LOFT's
  preprocess.py takes.

Sampling: top_p 1.0 and no max_tokens, as in LOFT. The temperature follows gbench's policy
(override globally with --temperature or per suite with GBENCH_LOFT_RETRIEVAL_TEMPERATURE).
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import logging
import os
import tempfile
import zipfile
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional, Tuple

from . import base
from .base import run_eval_suite
from .loft_scifact import (
    _CORPUS_FORMAT,
    _CORPUS_INSTRUCTION as _SCIFACT_INSTRUCTION,
    _DEFAULT_TITLE,
    _FEW_SHOT_COT_FORMAT,
    _FEW_SHOT_SEPARATOR,
    _FINAL_ANSWER_FORMAT,
    _FORMATTING_INSTRUCTION,
    _QUERY_FORMAT_SIMPLE as _SCIFACT_QUERY_FORMAT,
    _TEST_QUERY_SEPARATOR,
    OFFICIAL_SAMPLING,
    _cache_dir,
    _chunk,
    _clean,
    _extract_prediction,
    _sha256,
)
from .metrics import record_budget_cutoffs
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Long Context & Retrieval"
EVAL_NAME = "loft_retrieval"
DOCS_URL = f"docs/evals/{EVAL_NAME}.md"

_LOFT_URL = "https://storage.googleapis.com/loft-bench/retrieval/{}.zip"
_BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"

#: Dataset -> (k of its metric, the dataset whose prompt it has (PROMPT_MAPPER), sha256 of LOFT's
#: archive). With one gold passage and k = 1, MRecall@k is Recall@1.
DATASETS = {
    "arguana": (1, "arguana",
                "eca61a98262434a1d258afc68819edc44a3f8c4e38f0a0fd24ad5f5ce79d892b"),
    "fever": (1, "scifact",
              "ec2ef993dd9acee1910451762fbd2ad16aa2960201678f69c7b7e16fd2e5a19a"),
    "fiqa": (1, "fiqa",
             "97860c113a24946c89b05ba0a9b23911d39f57796b3ebf9dafca233ea64299a2"),
    "msmarco": (1, "fiqa",
                "cd542686d872ce305c7cfc529d34790443e715f0a8768130ad666c767c0709df"),
    "nq": (1, "nq",
           "2cb6b3143642c63ecdf2b63e54d5486bc5ad30d813c5e5f0a0f05f24e9d8e104"),
    "quora": (1, "quora",
              "8325fdf477135a3e260e11e4620f1295b4f1b71b8f598bcdf2983ae503bf6f08"),
    "scifact": (1, "scifact",
                "f7ef0719c1edb7adc343f3b5411c17868602421db1683fddb5e85aa4dda84a91"),
    "webis_touche2020": (1, "webis_touche2020",
                         "cad0b92775f34766e0136af77a427d2ad940ead0a727036e85a9f303fdd83b69"),
    "topiocqa": (1, "nq",
                 "704ad69f88da4a5358d86be7c8bcf17e3d1cd73e51137259d90928ef61d20ffa"),
    "hotpotqa": (2, "hotpotqa",
                 "61d51c15c0bb823a2491a365c7b172b4e6f670729beb7ea5191cf871a612313a"),
    "musique": (5, "hotpotqa",
                "3c3b38c3ab7c1264835be7d647e281d9361d6ece35c31aeecc10dab7be87d038"),
    "qampari": (5, "hotpotqa",
                "cd60f0d6e8de1eb53df36384ff6564ab2b4799c9df609ffdd36e594cee92a348"),
    "quest": (3, "hotpotqa",
              "fbbfec9dedbc128ffc498a108c7d98895f568e14e00419b2eabac473c8b73449"),
}
#: The datasets without texts in LOFT's archive -> (BEIR's archive, sha256 of _beir_texts()'s file)
_BEIR = {
    "fiqa": ("fiqa", "c8f83577a09cd900990671717c4ac9fcec4576f0b5a4eb7acec51ff186dc72d1"),
    "msmarco": ("msmarco", "db47edfd44688319cb5aece9adb9febf0ceb190848c49398d598dcc3fc298906"),
    "quora": ("quora", "c3b1598c6200b28edba44c8311b8c8efe7e71c4d4b7a4b353e0c38af974714a9"),
    "webis_touche2020": (
        "webis-touche2020", "aec9ac9b751ab765c036c3ec224806707b490e852b60af4d3e494ae4dd55e66f"),
}
_FULL_SIZE = 1144  # queries, a conversation counted once

# --- LOFT prompt constants, verbatim (google-deepmind/loft @ 219f68e,
# prompts/constants/retrieval.py) ------------------------------------------------------------ #
_CORPUS_INSTRUCTION = {
    "arguana": """
You will be given a list of statements. You need to read carefully and understand all of them. Then you will be given a claim, and your goal is to find all statements from the list that can counterargue the claim.
""".strip(),
    "fiqa": """
You will be given a list of documents. You need to read carefully and understand all of them. Then you will be given a query, and your goal is to find all documents from the list that can help answer the query. Print out the ID and CONTENT of each document.
""".strip(),
    "hotpotqa": """
You will be given a list of documents. You need to read carefully and understand all of them. Then you will be given a query that may require you to use 1 or more documents to find the answer. Your goal is to find all documents from the list that can help answer the query. Print out the ID and TITLE of each document.
""".strip(),
    "nq": """
You will be given a list of documents. You need to read carefully and understand all of them. Then you will be given a query, and your goal is to find all documents from the list that can help answer the query. Print out the ID and TITLE of each document.
""".strip(),
    "quora": """
You will be given a list of questions. You need to read carefully and understand all of them. Then you will be given a new question, and your goal is to find all questions from the list that are near duplicates of the new question. Print out the ID and CONTENT of each question.
""".strip(),
    "scifact": _SCIFACT_INSTRUCTION,
    "webis_touche2020": """
You will be given a list of arguments. You need to read carefully and understand all of them. Then you will be given a controversial debating topic, and your goal is to find arguments from the list that's relevant to the topic. Print out the ID and TITLE of each argument.
""".strip(),
}
_QUERY_FORMAT_SIMPLE = {
    "arguana": """
Given a claim, which statements provide a counterargument? Print out the ID and CONTENT of each statement. Then format the IDs into a list.
If there is no perfect answer output the closest one. Do not give an empty final answer.
claim: {query}
The following statements can counterargue the claim:
""".strip(),
    "fiqa": """
Which document is most relevant to answering the query? Print out the ID and CONTENT of the document. Then format the IDs into a list.
If there is no perfect answer output the closest one. Do not give an empty final answer.
query: {query}
The following documents can answer the query:
""".strip(),
    "hotpotqa": """
Which documents can help answer the query? Print out the ID and TITLE of each document. Then format the IDs into a list.
If there is no perfect answer output the closest one. Do not give an empty final answer.
query: {query}
The following documents can help answer the query:
""".strip(),
    "nq": """
Which document is most relevant to answer the query? Print out the ID and TITLE of the document. Then format the IDs into a list.
If there is no perfect answer output the closest one. Do not give an empty final answer.
query: {query}
The following documents can help answer the query:
""".strip(),
    "quora": """
Given the following query, which existing question is most similar to it? Print out the ID and CONTENT of the question. Then format the IDs into a list.
If there is no perfect answer output the closest one. Do not give an empty final answer.
query: {query}
The following existing questions are most similar to the given query:
""".strip(),
    "scifact": _SCIFACT_QUERY_FORMAT,
    "webis_touche2020": """
Which argument is most relevant to the query? Print out the ID and TITLE of the argument. Then format the IDs into a list.
If there is no perfect answer output the closest one. Do not give an empty final answer.
query: {query}
The following argument is most relevant to the query:
""".strip(),
}
# CORPUS_FORMAT_ECHO and FEW_SHOT_EXAMPLE_COT_FORMAT_SIMPLE_REVERSE of the datasets whose
# passages have no title, and Touche-2020's few-shot examples also print the content.
_WITHOUT_TITLE = ("arguana", "fiqa", "quora")
_CORPUS_FORMAT_NOTITLE = "ID: {pid} | CONTENT: {passage} | END ID: {pid}"
_CONTENT_IN_EXAMPLES = ("arguana", "fiqa", "quora", "webis_touche2020")
_FEW_SHOT_COT_FORMAT_NOTITLE = "CONTENT: {passage} | ID: {pid}"


@contextlib.contextmanager
def _downloaded(url: str) -> Iterator[str]:
    """The path of a temporary copy of `url` in the cache directory."""
    os.makedirs(_cache_dir(), exist_ok=True)
    fd, path = tempfile.mkstemp(dir=_cache_dir(), suffix=".part")
    os.close(fd)
    try:
        try:
            base.download(url, timeout=60, path=path)
        except Exception as e:
            raise infra_required(EVAL_NAME, f"could not download {url} ({e}).", DOCS_URL) from e
        yield path
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def _keep(new: str, path: str, sha256: str, url: str) -> None:
    """Move the file `new` to `path` in the cache if it is the pinned one."""
    got = _sha256(new)
    if got != sha256:
        raise infra_required(
            EVAL_NAME, f"what {url} gives has the sha256 {got}, not {sha256}.", DOCS_URL)
    os.replace(new, path)


def _loft_archive(dataset: str) -> str:
    """The path of LOFT's archive of a dataset."""
    path = os.path.join(_cache_dir(), f"{dataset}.zip")
    sha256 = DATASETS[dataset][2]
    if not os.path.exists(path) or _sha256(path) != sha256:
        url = _LOFT_URL.format(dataset)
        with _downloaded(url) as new:
            _keep(new, path, sha256, url)
    return path


def _beir_texts(dataset: str, rows: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """The queries and passages in `rows` as BEIR's archive has them.

    The archive has up to 1.1 GB (MS MARCO). Only these texts stay in the cache.
    """
    name, sha256 = _BEIR[dataset]
    path = os.path.join(_cache_dir(), f"{dataset}_beir.json")
    if not os.path.exists(path) or _sha256(path) != sha256:
        wanted = {
            "corpus": {row["pid"] for row in rows["corpus"]},
            "queries": {row["qid"] for row in rows["few_shot_queries"] + rows["test_queries"]},
        }
        texts = {}
        url = _BEIR_URL.format(name)
        with _downloaded(url) as archive:
            with zipfile.ZipFile(archive) as files:
                for part, ids in wanted.items():
                    with files.open(f"{name}/{part}.jsonl") as lines:
                        # A line starts with its _id. Parsing all of MS MARCO's 8.8 million
                        # lines would take minutes.
                        found = [json.loads(line) for line in lines
                                 if len(parts := line.split(b'"', 4)) > 3
                                 and parts[3].decode() in ids]
                    texts[part] = {
                        row["_id"]: [row.get("title", ""), row["text"]] for row in found}
            with open(archive, "w", encoding="utf-8") as file:
                json.dump(texts, file, sort_keys=True)
            _keep(archive, path, sha256, url)
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _load_rows(dataset: str) -> Dict[str, List[Dict[str, Any]]]:
    """LOFT's corpus, few-shot queries and test queries of a dataset."""
    with zipfile.ZipFile(_loft_archive(dataset)) as archive:
        rows = {
            part: [json.loads(line)
                   for line in archive.read(f"{dataset}/128k/{part}.jsonl").splitlines()]
            for part in ("corpus", "few_shot_queries", "test_queries")
        }
    if dataset in _BEIR:
        texts = _beir_texts(dataset, rows)
        for row in rows["corpus"]:
            row["title_text"], row["passage_text"] = texts["corpus"][row["pid"]]
        for row in rows["few_shot_queries"] + rows["test_queries"]:
            row["query_text"] = texts["queries"][row["qid"]][1]
    return rows


def _turns(row: Dict[str, Any]) -> List[Tuple[str, List[str]]]:
    """The query and the gold passages of each turn. Only TopiOCQA has more than one turn."""
    if isinstance(row["query_text"], str):
        return [(row["query_text"].strip(), [pid for pid, _score in row["answers"]])]
    return [(query, [pid]) for query, (pid, _score) in zip(row["query_text"], row["answers"])]


def _build_prompts(
    dataset: str, rows: Dict[str, List[Dict[str, Any]]],
) -> Tuple[str, List[List[Tuple[str, List[str]]]]]:
    """The part all prompts of a dataset share, and the turns of each test query with the IDs of
    their gold passages."""
    kind = DATASETS[dataset][1]
    query_format = _QUERY_FORMAT_SIMPLE[kind].replace("ID and TITLE", "TITLE and ID").replace(
        "ID and CONTENT", "CONTENT and ID")
    corpus_format = _CORPUS_FORMAT_NOTITLE if kind in _WITHOUT_TITLE else _CORPUS_FORMAT
    example_format = (
        _FEW_SHOT_COT_FORMAT_NOTITLE if kind in _CONTENT_IN_EXAMPLES else _FEW_SHOT_COT_FORMAT)

    # A passage's ID in the prompt is its position in the corpus.
    passages = {
        row["pid"]: {"pid": str(position), "title": _clean(row["title_text"]) or _DEFAULT_TITLE,
                     "passage": _clean(row["passage_text"])}
        for position, row in enumerate(rows["corpus"])
    }
    # TopiOCQA's corpus has copies of some passages. LOFT compares the texts there
    # (--deduplicate_pids), so each copy of the gold passage is right.
    copies = {pid: [passage["pid"]] for pid, passage in passages.items()}
    if dataset == "topiocqa":
        by_text = collections.defaultdict(list)
        for row in rows["corpus"]:
            text = row["title_text"].strip() + row["passage_text"].strip()
            by_text[text].append(passages[row["pid"]]["pid"])
            copies[row["pid"]] = by_text[text]
    parts = [_CORPUS_INSTRUCTION[kind], _FORMATTING_INSTRUCTION]
    parts += [corpus_format.format(**passage) for passage in passages.values()]
    for number, row in enumerate(rows["few_shot_queries"], start=1):
        turns = _turns(row)
        for turn, (query, gold) in enumerate(turns, start=1):
            example_id = f"{number}-{turn}" if len(turns) > 1 else str(number)
            parts.append((_FEW_SHOT_SEPARATOR + query_format).format(
                example_id=example_id, query=query))
            parts += [example_format.format(**passages[pid]) for pid in gold]
            parts.append(_FINAL_ANSWER_FORMAT.format(
                final_answer=[passages[pid]["pid"] for pid in gold]))
    tests = [
        [((_TEST_QUERY_SEPARATOR + query_format).format(query=query),
          [copy for pid in gold for copy in copies[pid]])
         for query, gold in _turns(row)]
        for row in rows["test_queries"]
    ]
    return "".join(_chunk(part) for part in parts), tests


def _load_loft_retrieval_samples() -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    samples = []
    for dataset in DATASETS:
        rows = _load_rows(dataset)
        shared, tests = _build_prompts(dataset, rows)
        for row, turns in zip(rows["test_queries"], tests):
            samples.append((
                [{"role": "user", "content": shared + turns[0][0]}],
                {"ids": [gold for _query, gold in turns],
                 "later_queries": [query for query, _gold in turns[1:]],
                 "passages": len(rows["corpus"])},
                {"category": dataset, "sample_id": f"{dataset}:{row['qid']}"}))
    return samples


def _is_right(reply: str, gold: List[str], k: int, passages: int) -> bool:
    """LOFT's MRecall@k: the first k IDs have all gold passages, or k of them.

    LOFT drops a reply with an ID that no passage has (inference/models.py).
    """
    ids = [str(i) for i in _extract_prediction(reply)]
    if not set(ids) <= {str(i) for i in range(passages)}:
        return False
    return len(set(ids[:k]) & set(gold)) == min(k, len(gold))


async def _converse(trace: Dict[str, Any], ask: Callable[..., Awaitable[base.Reply]],
                    ) -> Optional[List[str]]:
    """The model's answers to all turns of a conversation, without thoughts in tags, or None if a
    request failed."""
    messages = [dict(message) for message in trace["messages"]]
    answers = [base.strip_thinking_tags(trace["response_text"])]
    trace["later_replies"] = []
    for query in trace["gold_answer"]["later_queries"]:
        # LOFT cuts a reply where it goes on with the next query itself.
        answer = answers[-1].split(_TEST_QUERY_SEPARATOR.strip())[0]
        messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": query}]
        reply = await ask(messages)
        trace["later_replies"].append({
            "response_text": reply.text,
            "reasoning": reply.reasoning,
            "finish_reason": reply.finish_reason,
            "health": base.classify_reply(reply),
            "completion_tokens": reply.completion_tokens,
            "max_tokens_sent": reply.max_tokens_sent,
            "error": reply.error,
        })
        failure = base.reply_harness_error(reply)
        if failure:
            trace["status"], trace["harness_error"] = failure
            trace["scoring_excluded"] = True
            return None
        answers.append(base.strip_thinking_tags(reply.text))
    return answers


def _make_scorer(model_name: str, base_url: str, concurrency: int, thinking: bool,
                 extra_payload: Optional[Dict[str, Any]],
                 ) -> Callable[[List[Dict[str, Any]]], Awaitable[None]]:
    """The batch scorer. It first asks the later turns of the conversations, with the payload and
    the temperature of the first ones, which base.run_eval_suite sends."""
    payload = {**OFFICIAL_SAMPLING.params, **(extra_payload or {}), **base.decoding_penalties()}
    template = base.effective_chat_template_kwargs(payload.get("chat_template_kwargs"), thinking)
    temperature, _source = base.resolve_official_sampling(
        EVAL_NAME, OFFICIAL_SAMPLING, thinking=thinking)

    async def _score(traces: List[Dict[str, Any]]) -> None:
        import aiohttp

        requests = asyncio.Semaphore(max(1, concurrency))
        timeout = base.request_timeout_s(
            base.get_run_knob("max_model_len") or base.UNCAPPED_TIMEOUT_TOKENS)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=timeout),
            headers=base.endpoint_auth_headers(),
        ) as session:

            async def ask(messages: List[Dict[str, Any]]) -> base.Reply:
                _max_tokens, too_long = await base.clamp_to_context_async(
                    messages, None, None, template)
                if too_long:
                    return base.Reply(None, None, error=f"{base.OVER_CONTEXT_ERROR}: {too_long}")
                return await base._send_single_request(
                    session=session,
                    api_url=f"{base_url.rstrip('/')}/chat/completions",
                    model_name=model_name,
                    messages=messages,
                    extra_payload=payload,
                    semaphore=requests,
                    pbar=None,
                    max_output_tokens=None,
                    temperature=temperature,
                    thinking=thinking,
                )

            async def finish(trace: Dict[str, Any]) -> None:
                gold = trace["gold_answer"]
                if not trace.get("harness_error"):  # base has marked the first request's
                    answers = await _converse(trace, ask)
                    if answers:
                        k = DATASETS[trace["category"]][0]
                        trace["turns_right"] = [
                            _is_right(answer, ids, k, gold["passages"])
                            for answer, ids in zip(answers, gold["ids"])]
                        trace["is_correct"] = all(trace["turns_right"])
                        if trace["status"] == "PENDING_JUDGE":
                            trace["status"] = ("TRUNCATED" if trace["health"] in
                                               ("truncated", "looping") else "OK")
                # The corpus is the same for all queries of a dataset. With it the results
                # file would have 0.5 GB.
                first = trace["messages"][0]
                corpus, separator, query = first["content"].rpartition(_TEST_QUERY_SEPARATOR)
                first["content"] = (
                    f"[{len(corpus)} characters: corpus and examples]\n{separator}{query}")

            await asyncio.gather(*[finish(trace) for trace in traces])

    return _score


def _later_replies(traces: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The replies to the later turns of the conversations that are scored."""
    return [reply for trace in traces if not trace.get("harness_error")
            for reply in trace.get("later_replies", [])]


def _empty_replies(replies: List[Dict[str, Any]]) -> int:
    return sum(reply["health"] in ("empty", "output_discarded")
               for reply in replies if not reply.get("harness_error"))


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The suite's result from base's, or from the merged shards' (merge_shards)."""
    traces = result["sample_traces"]
    right: Dict[str, List[bool]] = {}
    for trace in traces:
        if base.is_scored(trace):
            right.setdefault(trace["category"], []).extend(trace["turns_right"])
    scores = {dataset: 100.0 * sum(right[dataset]) / len(right[dataset])
              for dataset in DATASETS if dataset in right}
    mean = round(sum(scores.values()) / len(scores), 2) if scores else None
    result["accuracy"] = mean
    result["metric"] = "recall@k"
    result["higher_is_better"] = True
    result["benchmark"] = "LOFT retrieval_*_128k_test:few_shot_with_cot (13 text datasets)"
    result["headline_metrics"] = {
        **{dataset: round(score, 2) for dataset, score in scores.items()},
        "mean": mean,
    }
    result["category_accuracy"] = {
        dataset: {
            "total": len(right[dataset]),
            "correct": sum(right[dataset]),
            "accuracy": round(score, 2),
            "metric": f"mrecall@{DATASETS[dataset][0]}" if DATASETS[dataset][0] > 1 else "recall@1",
            "higher_is_better": True,
        } for dataset, score in scores.items()}

    # base's status is that of the first replies. The shards of a merge bring a count each.
    later = _later_replies(traces)
    empty_later = _empty_replies(later)
    causes = [cause for cause in (result.get("status_reason") or "").split("; ")
              if cause and "empty_later_replies" not in cause]
    if empty_later:
        causes.append(f"empty_later_replies {empty_later}")
        if result["status"] == "success":
            result["status"] = "completed_with_errors"
    result["status_reason"] = "; ".join(causes) or None

    reasons = []
    plan = result["eval_limit_plan"]
    if plan["limit"] and plan["samples"] < _FULL_SIZE:
        reasons.append(f"--eval-limit subset ({plan['samples']} of {_FULL_SIZE} queries)")
    if result["thinking"]:
        reasons.append("--thinking run; LOFT decodes single-pass without a reasoning channel")
    if result["temperature"]:
        reasons.append(f"temperature {result['temperature']} (LOFT: 0.0)")
    if result.get("decoding_penalties"):
        reasons.append(f"decoding penalties {result['decoding_penalties']}")
    # A query with a failed request is not scored, one with an empty reply is.
    failed = sum(bool(trace.get("harness_error")) for trace in traces)
    empty = _empty_replies(traces) + empty_later
    if failed or empty:
        reasons.append(f"{failed + empty} request(s) failed or came back empty")
    cut = record_budget_cutoffs(
        result, parts=[result, {"sample_traces": later}])
    if cut:
        reasons.append(cut)
    if result["status"] != "success":
        reasons.append(f"status={result['status']}")
    result["leaderboard_comparable"] = not reasons
    result["leaderboard_comparable_reason"] = "; ".join(reasons) or None
    return base.finalize_shard_fields(result)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the scores and the reasons over the union."""
    from ...merge import merge_and_finish
    return merge_and_finish(EVAL_NAME, results, _finish)


def run_loft_retrieval(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute loft_retrieval native built-in evaluation suite."""
    extra_payload = kwargs.get("extra_payload")
    return _finish(run_eval_suite(
        eval_name=EVAL_NAME,
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=_load_loft_retrieval_samples(),
        async_eval_fn=_make_scorer(
            model_name, base_url, concurrency, enable_thinking, extra_payload),
        declared_scoring_mode="deterministic",
        thinking=enable_thinking,
        extra_payload=extra_payload,
        limit=kwargs.get("limit"),
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    ))
