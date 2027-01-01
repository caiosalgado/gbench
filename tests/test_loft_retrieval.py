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


"""loft_retrieval: the prompts, the conversations, the scores and the texts
that come from BEIR. The corpora here are made up."""

import hashlib
import io
import json
import zipfile

import pytest

from gbench import merge
from gbench.runners.eval_suites import base
from gbench.runners.eval_suites import loft_retrieval as loft

FORMAT = """
Your final answer should be a list of IDs, in the following format:
Final Answer: [id1, id2, ...]
If there is only one ID, it should be in the format:
Final Answer: [id1]

If there is no perfect answer output the closest one. Do not give an empty \
final answer.

"""
ASK_NQ = """\
Which document is most relevant to answer the query? Print out the TITLE and \
ID of the document. Then format the IDs into a list.
If there is no perfect answer output the closest one. Do not give an empty \
final answer.
query: {}
The following documents can help answer the query:"""
START = "====== Now let's start! ======\n"


def _query(qid, text, *gold):
    answers = [[pid, 1] for pid in gold]
    return {"qid": qid, "query_text": text, "answers": answers}


def _rows(dataset):
    """Four passages, one example and a few test queries."""
    corpus = [
        {
            "pid": f"p{i}",
            "title_text": "" if i == 3 else f" Title {i} ",
            "passage_text": f"{dataset} text {i} \n",
        }
        for i in range(4)
    ]
    if dataset == "topiocqa":
        examples = [_query("e", ["who?", "when?"], "p1", "p3")]
        tests = [
            _query("t0", ["a?", "b?", "c?"], "p0", "p1", "p2"),
            _query("t1", ["d?", "e?"], "p3", "p0"),
        ]
    else:
        gold = ["p2", "p0"] if loft.DATASETS[dataset][0] > 1 else ["p2"]
        examples = [_query("e", " which? ", *gold)]
        tests = [_query(f"t{i}", f" q{i}? ", *gold) for i in range(4)]
    return {
        "corpus": corpus,
        "few_shot_queries": examples,
        "test_queries": tests,
    }


@pytest.fixture(autouse=True)
def data(monkeypatch):
    monkeypatch.setattr(loft, "_load_rows", _rows)
    monkeypatch.setattr(loft, "_FULL_SIZE", 12 * 4 + 2)
    monkeypatch.delenv("GBENCH_SHARD", raising=False)


@pytest.fixture
def run(monkeypatch):
    """Run the suite. `reply(messages)` is the endpoint's reply, None the
    right one."""
    gold = {}
    for messages, answer, _meta in loft._load_loft_retrieval_samples():
        queries = [messages[0]["content"], *answer["later_queries"]]
        for query, ids in zip(queries, answer["ids"]):
            gold[query] = f"Final Answer: {ids}"

    def go(reply=lambda _messages: None, **kw):
        requests = []

        async def send(messages, **request):
            requests.append({**request, "messages": messages})
            text = reply(messages)
            if text is None:
                text = gold[messages[-1]["content"]]
            if isinstance(text, base.Reply):
                return text
            return base.Reply(
                text=text,
                tool_calls=None,
                finish_reason="stop",
                completion_tokens=9,
            )

        with monkeypatch.context() as patch:
            patch.setattr(base, "_send_single_request", send)
            result = loft.run_loft_retrieval("m", "http://x/v1", 4, **kw)
        return result, requests

    return go


def test_a_prompt_with_titles():
    shared, tests = loft._build_prompts("nq", _rows("nq"))
    assert shared == (
        "You will be given a list of documents. You need to read carefully "
        "and understand all of them. Then you will be given a query, and your "
        "goal is to find all documents from the list that can help answer the "
        "query. Print out the ID and TITLE of each document.\n"
        + FORMAT
        + "ID: 0 | TITLE: Title 0 | CONTENT: nq text 0 | END ID: 0\n"
        "ID: 1 | TITLE: Title 1 | CONTENT: nq text 1 | END ID: 1\n"
        "ID: 2 | TITLE: Title 2 | CONTENT: nq text 2 | END ID: 2\n"
        "ID: 3 | TITLE: None | CONTENT: nq text 3 | END ID: 3\n"
        "====== Example 1 ======\n" + ASK_NQ.format("which?") + "\n"
        "TITLE: Title 2 | ID: 2\n"
        "Final Answer: ['2']\n"
    )
    assert tests[1] == [(START + ASK_NQ.format("q1?"), ["2"])]


def test_a_prompt_without_titles():
    shared, tests = loft._build_prompts("quora", _rows("quora"))
    assert "\nID: 3 | CONTENT: quora text 3 | END ID: 3\n" in shared
    assert "\nCONTENT: quora text 2 | ID: 2\nFinal Answer: ['2']" in shared
    assert "Print out the CONTENT and ID of the question." in tests[0][0][0]
    # Touche-2020 has titles, but its examples print the content.
    shared, _tests = loft._build_prompts(
        "webis_touche2020", _rows("webis_touche2020")
    )
    assert "ID: 1 | TITLE: Title 1 | CONTENT:" in shared
    assert "\nCONTENT: webis_touche2020 text 2 | ID: 2\nFinal" in shared


def test_the_turns_of_an_example_conversation():
    shared, tests = loft._build_prompts("topiocqa", _rows("topiocqa"))
    assert shared.endswith(
        "====== Example 1-1 ======\n" + ASK_NQ.format("who?") + "\n"
        "TITLE: Title 1 | ID: 1\nFinal Answer: ['1']\n"
        "====== Example 1-2 ======\n" + ASK_NQ.format("when?") + "\n"
        "TITLE: None | ID: 3\nFinal Answer: ['3']\n"
    )
    assert [ids for _query, ids in tests[0]] == [["0"], ["1"], ["2"]]


def test_each_copy_of_a_gold_passage_is_right_in_topiocqa():
    def copied(dataset):
        rows = _rows(dataset)
        for part in ("title_text", "passage_text"):
            rows["corpus"][3][part] = rows["corpus"][1][part] + " "
        return rows

    shared, tests = loft._build_prompts("topiocqa", copied("topiocqa"))
    assert [ids for _query, ids in tests[0]] == [["0"], ["1", "3"], ["2"]]
    assert "\nFinal Answer: ['1']\n" in shared
    # LOFT does this for no other dataset.
    rows = copied("nq")
    rows["test_queries"] = [_query("t", "?", "p1")]
    assert loft._build_prompts("nq", rows)[1][0][0][1] == ["1"]


@pytest.mark.parametrize(
    "dataset, k, sha256",
    [
        ("arguana", 1, "67144abd0e675b16"),
        ("fever", 1, "285a47950ce5f023"),
        ("fiqa", 1, "7d8b279771ca10d2"),
        ("msmarco", 1, "ac29dc985dcaa35f"),
        ("nq", 1, "781459f1f71a2611"),
        ("quora", 1, "e0dc52137d371826"),
        ("scifact", 1, "ed0bba6fec87c1c0"),
        ("webis_touche2020", 1, "7f63e17d8618f7d6"),
        ("topiocqa", 1, "33600b941d0341eb"),
        ("hotpotqa", 2, "0e3047052434eb9e"),
        ("musique", 5, "ec0087a89d41813b"),
        ("qampari", 5, "b21279cae6497d89"),
        ("quest", 3, "2353ff22fe055a77"),
    ],
)
def test_the_k_and_the_prompt_of_each_dataset(dataset, k, sha256):
    """The hashes are of prompts that were compared with LOFT's registry."""
    shared, tests = loft._build_prompts(dataset, _rows(dataset))
    prompt = shared + tests[0][0][0]
    assert loft.DATASETS[dataset][0] == k
    assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == sha256


@pytest.mark.parametrize(
    "reply, gold, k, right",
    [
        ("TITLE: a | ID: 3\nFinal Answer: [3]", ["3"], 1, True),
        ("**Final Answer: ['3', '1']**", ["3"], 1, True),
        ("Final Answer: [1, 3]", ["3"], 1, False),
        ("Final Answer: [3, 99]", ["3"], 1, False),  # no passage has ID 99
        ("Final Answer: 3", ["3"], 1, False),
        ("", ["3"], 1, False),
        ("Final Answer: [2, 0, 1]", ["0", "1"], 2, False),
        ("Final Answer: [2, 0, 1]", ["0", "1"], 3, True),
        ("Final Answer: [2, 0]", ["0", "1", "2"], 2, True),
        ("Final Answer: [0, 0]", ["0", "1", "2"], 2, False),
    ],
)
def test_the_metric(reply, gold, k, right):
    assert loft._is_right(reply, gold, k, passages=4) is right


def test_a_full_run_with_right_answers(run):
    result, requests = run()
    assert len(requests) == 12 * 4 + 3 + 2
    assert set(result["headline_metrics"]) == {*loft.DATASETS, "mean"}
    assert set(result["headline_metrics"].values()) == {100.0}
    assert result["leaderboard_comparable"] is True
    assert result["leaderboard_comparable_reason"] is None
    assert result["status"] == "success"
    assert result["scoring_mode"] == "deterministic"
    assert {trace["status"] for trace in result["sample_traces"]} == {"OK"}
    for request in requests:
        assert request["temperature"] == 0.0
        assert request["extra_payload"]["top_p"] == 1.0
        assert request["max_output_tokens"] is None


def test_a_later_turn_follows_the_models_own_replies(run):
    def reply(messages):
        if messages[-1]["content"].endswith(START + ASK_NQ.format("a?")):
            return f"Final Answer: [3]\n{START}query: and on"
        return None

    result, requests = run(reply)
    last = next(r["messages"] for r in requests if len(r["messages"]) == 5)
    assert [m["role"] for m in last] == ["user", "assistant"] * 2 + ["user"]
    assert last[1]["content"] == "Final Answer: [3]\n"
    assert last[3]["content"] == "Final Answer: ['1']"
    assert last[4]["content"] == START + ASK_NQ.format("c?")
    # Each turn counts: 4 of the 5 are right.
    assert result["headline_metrics"]["topiocqa"] == 80.0
    assert result["headline_metrics"]["mean"] == round((1200 + 80) / 13, 2)
    assert result["accuracy"] == result["headline_metrics"]["mean"]
    assert result["category_accuracy"]["topiocqa"]["total"] == 5


def test_thoughts_in_tags_are_no_answer(run):
    asked = []

    def reply(messages):
        asked.append(messages)
        if len(messages) == 1 and "\nquery: a?\n" in messages[0]["content"]:
            return "<thought>Final Answer: [3]</thought>Final Answer: [0]"
        return None

    result, _requests = run(reply)
    assert result["headline_metrics"]["topiocqa"] == 100.0
    later = next(m for m in asked if len(m) == 5)
    assert later[1]["content"] == "Final Answer: [0]"


def test_the_results_file_leaves_out_the_corpora(run):
    result, _requests = run()
    for trace in result["sample_traces"]:
        content = trace["messages"][0]["content"]
        assert "text 1" not in content and "characters: corpus" in content
        assert START in content and "?" in content


def _seen_as(**fields):
    """An answer to the second turn of the first conversation."""

    def reply(messages):
        if messages[-1]["content"] == START + ASK_NQ.format("b?"):
            return base.Reply(**{"text": None, "tool_calls": None, **fields})
        return None

    return reply


def test_what_makes_a_run_not_comparable(run, monkeypatch):
    def reason(*args, **kw):
        result, _requests = run(*args, **kw)
        assert result["leaderboard_comparable"] is False
        return result["leaderboard_comparable_reason"]

    assert reason(limit=5) == "--eval-limit subset (5 of 50 queries)"
    thinking = "--thinking run; LOFT decodes single-pass without a reasoning"
    assert reason(enable_thinking=True) == (
        f"{thinking} channel; temperature 1.0 (LOFT: 0.0)"
    )
    with monkeypatch.context() as patch:
        patch.setenv("GBENCH_REPETITION_PENALTY", "1.3")
        assert "decoding penalties" in reason()
    failed_or_empty = (
        "1 request(s) failed or came back empty; status=completed_with_errors"
    )
    assert reason(_seen_as(error="HTTP 503")) == failed_or_empty
    empty = _seen_as(text="", finish_reason="stop")
    assert reason(empty) == failed_or_empty
    cut = _seen_as(text="the", finish_reason="length", completion_tokens=9)
    assert "cut off" in reason(cut)


def test_the_status_knows_of_an_empty_later_reply(run):
    empty = _seen_as(text="", finish_reason="stop")
    result, _requests = run(empty)
    assert result["status"] == "completed_with_errors"
    assert result["status_reason"] == "empty_later_replies 1"
    assert result["category_accuracy"]["topiocqa"]["correct"] == 4

    def reply(messages):
        prompt = messages[0]["content"]
        if "nq text 0" in prompt and prompt.endswith(ASK_NQ.format("q3?")):
            return base.Reply(None, None, error="HTTP 503")
        return empty(messages)

    result, _requests = run(reply)
    first, *_others, last = result["status_reason"].split("; ")
    assert first.startswith("failed_requests 1 ")
    assert last == "empty_later_replies 1"


def test_a_merge_counts_the_empty_later_replies_of_all_shards(
    run, monkeypatch
):
    def reply(messages):
        if len(messages) == 3:  # the second turn of both conversations
            return base.Reply("", None, finish_reason="stop")
        return None

    whole, _requests = run(reply)
    assert whole["status_reason"] == "empty_later_replies 2"
    shards = []
    for shard in ("1/2", "2/2"):
        monkeypatch.setenv("GBENCH_SHARD", shard)
        shards.append(run(reply)[0])
        assert shards[-1]["status_reason"] == "empty_later_replies 1"
    monkeypatch.delenv("GBENCH_SHARD")
    merged = merge.merge_suite("loft_retrieval", shards)
    for field in ("status", "status_reason", "leaderboard_comparable_reason"):
        assert merged[field] == whole[field]


@pytest.mark.parametrize(
    "text, finish_reason, status",
    [
        ("Final Answer: [0]", "length", "TRUNCATED"),
        ("", "stop", "EMPTY_RESPONSE"),
    ],
)
def test_the_status_of_a_sample_is_that_of_its_first_reply(
    run, text, finish_reason, status
):
    def reply(messages):
        if messages[-1]["content"].endswith(START + ASK_NQ.format("a?")):
            return base.Reply(text, None, finish_reason, completion_tokens=9)
        return None

    result, _requests = run(reply)
    marked = [t for t in result["sample_traces"] if t["status"] != "OK"]
    assert [trace["status"] for trace in marked] == [status]
    assert marked[0]["turns_right"] == [bool(text), True, True]


def test_a_conversation_with_a_failed_request_is_not_scored(run):
    result, requests = run(_seen_as(error="HTTP 503"))
    assert not any(len(r["messages"]) == 5 for r in requests)
    assert result["category_accuracy"]["topiocqa"]["total"] == 2
    assert result["category_accuracy"]["topiocqa"]["accuracy"] == 100.0


def _zip(files, end=""):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, rows in files.items():
            lines = "".join(json.dumps(row) + "\n" for row in rows)
            archive.writestr(name, lines + end)
    return data.getvalue()


def test_the_texts_loft_leaves_out_come_from_beir(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setattr(loft, "_cache_dir", lambda: str(tmp_path))
    query = {"answers": [["p1", 1]], "metadata": {}}
    bundle = _zip(
        {
            "fiqa/128k/corpus.jsonl": [{"pid": "p0"}, {"pid": "p1"}],
            "fiqa/128k/few_shot_queries.jsonl": [{"qid": "q0", **query}],
            "fiqa/128k/test_queries.jsonl": [{"qid": "q1", **query}],
        }
    )
    beir = _zip(
        {
            "fiqa/corpus.jsonl": [
                {"_id": f"p{i}", "title": "", "text": f"text {i}"}
                for i in range(9)
            ],
            "fiqa/queries.jsonl": [
                {"_id": f"q{i}", "text": f"query {i}"} for i in range(9)
            ],
        },
        end="\n",
    )
    asked = []

    def download(url, timeout, path):
        asked.append(url)
        with open(path, "wb") as file:
            file.write(beir if "BEIR" in url else bundle)

    monkeypatch.setattr(base, "download", download)
    sha256 = hashlib.sha256(bundle).hexdigest()
    monkeypatch.setitem(loft.DATASETS, "fiqa", (1, "fiqa", sha256))
    with pytest.raises(RuntimeError, match="BEIR/datasets/fiqa.zip gives"):
        loft._load_rows("fiqa")
    assert [path.name for path in tmp_path.iterdir()] == ["fiqa.zip"]

    texts = {
        "corpus": {"p0": ["", "text 0"], "p1": ["", "text 1"]},
        "queries": {"q0": ["", "query 0"], "q1": ["", "query 1"]},
    }
    kept = json.dumps(texts, sort_keys=True).encode()
    pin = ("fiqa", hashlib.sha256(kept).hexdigest())
    monkeypatch.setitem(loft._BEIR, "fiqa", pin)
    for _ in range(2):
        rows = loft._load_rows("fiqa")
        assert rows["corpus"][1]["passage_text"] == "text 1"
        assert rows["test_queries"][0]["query_text"] == "query 1"
    assert len(asked) == 3  # the second time all is in the cache
    names = sorted(path.name for path in tmp_path.iterdir())
    assert names == ["fiqa.zip", "fiqa_beir.json"]
