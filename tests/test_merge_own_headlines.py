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

"""gbench --merge of the suites whose score is no count of right replies.

An F1, a mean ANLS, a mean over tasks, the better of two prompts: such a suite
turns base's result into its own in a last step, `_finish`, and its shards are
merged by the same step over all their replies (merge.merge_and_finish). So N
nodes must report what one node would, field by field.

Each suite runs here on a few made-up rows, through its own loader and run
function, once whole and once per shard, against the same replies: right, partly
right, wrong, empty, or no reply at all. No test contacts a network, a model
server or Docker.
"""

import hashlib
import importlib
import io
import json
import os
import wave
import zipfile
from collections import Counter

import pytest
from PIL import Image

from gbench import merge
from gbench.runners.eval_suites import SUITES, base
from gbench.runners.evals import MIXED_REPLIES_REASON
from gbench.utils.log_manager import _json_default


def _picture():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def _clip(number):
    """A short clip of its own for this number."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(bytes([number, 1]) * 8)
    return {"bytes": buf.getvalue(), "path": None}


class _Rows(list):
    """Rows whose columns can be read by name, as a datasets.Dataset."""

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return super().__getitem__(key)

    def cast_column(self, _name, _feature):
        return self


# --------------------------------------------------------------------------- #
# The suites: made-up rows, and (right, partly right, wrong) replies to a gold
# --------------------------------------------------------------------------- #
def _hub(monkeypatch, rows):
    """`datasets.load_dataset` gives `rows`, a list or a function of the config."""
    import datasets
    monkeypatch.setattr(datasets, "load_dataset", lambda _name, config=None, **_kw: _Rows(
        rows(config) if callable(rows) else rows))


def _judge(monkeypatch, module, grade):
    """`grade(prompt)` stands in for Gemini's reply, but it gives none to one request in 16 and
    an unusable one to another."""
    async def ask(prompt, **_kw):
        draw = hashlib.sha256(prompt.encode()).digest()[0]
        if draw < 16:
            return None, None
        return "?" if draw < 32 else grade(prompt), f"gemini-{draw % 2}"
    monkeypatch.setattr(module, "gemini_required_skip", lambda *_a: None)
    monkeypatch.setattr(module, "judge_generate_cascade", ask)


def _arc(monkeypatch, module):
    # one to three test pairs a task, so tasks and pairs give different means
    tasks = [{"id": f"task{i}", "train": [{"input": [[1]], "output": [[2]]}],
              "test": [{"input": [[i // 10, i % 10, k]], "output": [[i % 10, k]]}
                       for k in range(1 + i % 3)]} for i in range(14)]
    monkeypatch.setattr(module, f"_load_{module.__name__.rpartition('.')[2]}_tasks",
                        lambda: tasks)
    return lambda gold: (json.dumps(gold), "[[0]]", "no grid")


def _beam_128k(monkeypatch, module):
    import huggingface_hub
    import pandas
    abilities = {"abstention": 2, "event_ordering": 3, "summarization": 1}
    rows = [{"conversation_id": f"c{c}",
             # the longer ones have to be cut to fit the window
             "chat": [[{"role": role, "content": f"{c} {i} " + "word " * 60}
                       for i in range(4 + 6 * c) for role in ("user", "assistant")]],
             "probing_questions": {ability: [
                 {"question": f"{c} {ability} {q}?" + " and why" * 30 * q,
                  "rubric": [f"event {c}{q}{k}" for k in range(3)]} for q in range(n)]
                 for ability, n in abilities.items()}} for c in range(5)]
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kw: "")
    monkeypatch.setattr(pandas, "read_parquet", lambda _path: pandas.DataFrame(rows))
    monkeypatch.setattr(module, "gemini_api_keys", lambda: ["key"])
    monkeypatch.setenv(module.WINDOW_ENV, "8000")

    def grade(prompt):
        if prompt.startswith("First snippet: "):
            first, second = prompt.split(" \n")[:2]
            return "yes" if first.split()[2:] == second.split()[2:] else "no"
        return json.dumps({"score": 1 if "I know" in prompt else 0.5 if "I guess" in prompt else 0})
    _judge(monkeypatch, module, grade)

    def replies(gold):
        events = json.loads(gold)["rubric"]
        return ("\n".join([*events, "I know"]), "\n".join([*events[::-1], "I guess"]), "No idea")
    return replies


def _bundled_detection(monkeypatch, module):
    names = ("cat", "dog", "person")
    ids = {name: module.CATEGORY_ID[name] for name in names}
    boxes = [{"id": 10 * i + k, "image_id": 7 * i, "category_id": ids[names[(i + k) % 3]],
              "bbox": [20 * k, 10, 15 + i, 30], "area": 30 * (15 + i), "iscrowd": 0}
             for i in range(24) for k in range(i % 4)]
    images = [{"id": 7 * i, "file_name": f"{i}.jpg", "width": 100, "height": 80}
              for i in range(24)]
    pictures = io.BytesIO()
    with zipfile.ZipFile(pictures, "w") as out:
        for image in images:
            out.writestr(f"val2017/{image['file_name']}", image["file_name"])
    monkeypatch.setattr(module, "load_ground_truth", lambda: {
        "images": images, "annotations": boxes,
        "categories": [{"id": v, "name": k} for k, v in ids.items()]})
    monkeypatch.setattr(module, "_fetch", lambda *_a: pictures)

    def replies(gold):
        # no two images are equally sure, nor are a right and a shifted box: AP depends on
        # the order of equal scores, and a run's attempts may be answered in any order
        sure = 0.5 + gold["image_id"] % 50 / 100
        found = [{"label": o["label"], "box_2d": o["box_2d"], "confidence": sure}
                 for o in gold["objects"]]
        near = [{**d, "box_2d": [v + 60 for v in d["box_2d"]], "confidence": sure - 0.005}
                for d in found[:1]]
        return (json.dumps(found), json.dumps(near + [{"label": "cat", "box_2d": [1, 1, 9, 9]}]),
                json.dumps([{"label": "unicorn", "box_2d": [1, 1, 9, 9]}]))
    return replies


def _causalbench(monkeypatch, module):
    samples = [([{"role": "user", "content": f"premise {i}"}],
                "entailment" if i % 4 == 0 else "contradiction",
                {"category": f"{2 + i % 3}_vars", "num_variables": 2 + i % 3, "relation": "t"})
               for i in range(40)]
    monkeypatch.setattr(module, "_load_causalbench_samples", lambda **_kw: samples)
    monkeypatch.setattr(module, "_require_nltk", lambda: None)
    monkeypatch.setattr(module, "predicted_relation", lambda text: text or "contradiction")
    return lambda gold: (gold, "contradiction", "entailment")


def _covost2(monkeypatch, module):
    clips = {"de_en": 17, "ja_en": 9, "ru_en": 6}
    monkeypatch.setenv("GBENCH_COVOST2_LANGS", "de,ja,ru")
    monkeypatch.setattr(module, "probe_audio_capability", lambda *_a, **_kw: (True, ""))

    def load(_repo, pattern, **_kw):
        lang = pattern.split("/")[0]
        return _Rows({"id": i, "audio": {"bytes": f"{lang} {i}".encode()},
                      "translation": f"the {lang} house {i} stands on a small hill"}
                     for i in range(clips[lang]))
    monkeypatch.setattr(module, "load_hub_parquet", load)
    return lambda gold: (gold, gold.replace("small", "tall green"), "nothing of that kind is said")


def _cruxeval(monkeypatch, module):
    _hub(monkeypatch, [{"id": f"s{i}", "code": f"def f(x):\n    return x + {i}", "input": "1",
                        "output": str(1 + i)} for i in range(9)])
    monkeypatch.setattr(module, "sandbox_skip_reason", lambda: None)
    monkeypatch.setattr(module, "_grader_self_check", lambda: None)
    monkeypatch.setattr(module, "_check", lambda text, _gold: text or "failed")
    return lambda gold: ("passed", "excluded", "failed")


def _document(monkeypatch, module):
    kinds = ("table/list", "form", "figure")
    rows = [{"questionId": i, "question": f"What is in cell {i}?", "image": _picture(),
             "answers": [f"answer number {i}"], "question_types": [kinds[i % 3]],
             "answer_type": [kinds[i % 3]]} for i in range(30)]
    monkeypatch.setattr(module, "load_hub_parquet", lambda *_a, **_kw: rows)
    return lambda gold: (gold[0], gold[0].replace("number", "numbre"), "nothing")


def _textvqa(monkeypatch, module):
    rows = [{"question_id": i, "question": f"what does sign {i} say?", "image": _picture(),
             "answers": [f"word{i}"] * 6 + [f"part{i}"] * 2 + ["else"] * 2} for i in range(30)]
    monkeypatch.setattr(module, "load_hub_parquet", lambda *_a, **_kw: rows)
    return lambda gold: (gold[0], gold[6], "nothing")


def _graphwalks(monkeypatch, module):
    _hub(monkeypatch, [{"prompt": f"graph {i}", "answer_nodes": [f"n{i}", f"m{i}", f"k{i}"],
                        "problem_type": "parents" if i % 3 else "bfs", "prompt_chars": 7}
                       for i in range(30)])
    return lambda gold: (f"Final Answer: [{', '.join(gold)}]", f"Final Answer: [{gold[0]}, zz]",
                         "Final Answer: []")


def _i18n_translate(monkeypatch, module):
    # directions of unequal size, so a mean over the shards is not the corpus BLEU
    sizes = dict(zip(module.DIRECTIONS, (9, 4, 12)))

    class _Wmt:
        langpairs = sizes

        def source(self, direction):
            return [f"{direction} sentence {i}" for i in range(sizes[direction])]

        def references(self, direction):
            return [(f"the {direction} house number {i} stands on a small green hill",)
                    for i in range(sizes[direction])]

    monkeypatch.setattr(module, "DIRECTIONS", sizes)
    monkeypatch.setattr(module, "_wmt19_dataset", _Wmt)
    return lambda gold: (gold, gold.replace("small green", "tall"), "I do not know.")


def _mtob(monkeypatch, module):
    # As many characters in each reference would make every shard's score the union's.
    monkeypatch.setattr(module, "_load_mtob_samples", lambda _book: [
        ([{"role": "user", "content": f"{direction} {i}"}],
         f"the {direction} house number {i} stands on a small green hill" + " by the sea" * (i % 5),
         {"category": direction, "sample_id": f"{direction}:{i}"})
        for direction, n in (("eng_kgv", 13), ("kgv_eng", 17)) for i in range(n)])
    return lambda gold: (gold, gold.replace("small green", "tall"), "I do not know.")


def _lab_bench(monkeypatch, module):
    monkeypatch.setattr(module, "_require_image_input", lambda *_a: None)
    monkeypatch.setattr(module, "_load_category", lambda category: [
        {"id": f"{category}{i}", "question": f"{category} {i}: which gene?", "ideal": f"gene{i}",
         "distractors": ["x1", "x2"], "subtask": f"{category}-{i % 2}", "figure": _picture(),
         "tables": [_picture()], "protocol": "Step 1."} for i in range(3 + len(category) % 4)])
    return lambda gold: (f"[ANSWER]{gold['letter']}[/ANSWER]",
                         f"[ANSWER]{gold['refuse']}[/ANSWER]", "no letter here")


def _loft_retrieval(monkeypatch, module):
    # datasets of unequal size, and conversations whose later turns all have the gold ID 0
    monkeypatch.setattr(module, "_load_loft_retrieval_samples", lambda: [
        ([{"role": "user", "content": f"{dataset} {i}"}],
         {"ids": [[str(i % 7)]] + [["0"]] * later, "later_queries": ["and?"] * later,
          "passages": 9}, {"category": dataset, "sample_id": f"{dataset}:{i}"})
        for dataset, n in (("nq", 19), ("quora", 7), ("topiocqa", 11)) for i in range(n)
        for later in [1 + i % 4 if dataset == "topiocqa" else 0]])
    return lambda gold: (f"Final Answer: {gold['ids'][0] if gold else [0]}", "Final Answer: [8]",
                         "I do not know.")


def _mmau(monkeypatch, module):
    rows = [{"instruction": f"What makes sound {i}?", "answer": "(B) a dog",
             "choices": ["(A) a car", "(B) a dog", "(C) a bell"], "context": _clip(i),
             "other_attributes": json.dumps(
                 {"id": f"m{i}", "task": ("music", "sound", "speech")[i % 3]})}
            for i in range(30)]
    monkeypatch.setattr(module, "probe_audio_capability", lambda *_a: (True, ""))
    monkeypatch.setattr(module, "load_hub_parquet", lambda *_a, **_kw: _Rows(rows))
    return lambda gold: (gold["letter"], gold["answer"], "C")


def _mmmu_pro(monkeypatch, module):
    _hub(monkeypatch, lambda _config: [
        {"id": f"q{i}", "question": f"Which one is {i}? <image 1>", "answer": "A",
         "options": "['red', 'blue', 'green', 'white']", "subject": f"s{i % 3}",
         "image_1": _picture(),
         "image": {"bytes": _picture()["bytes"] + bytes([i]), "path": None}} for i in range(13)])
    return lambda gold: ("Answer: A", "Answer: B", "Answer: C")


def _mrcr(monkeypatch, module):
    _hub(monkeypatch, [{"prompt": f"write poem {i}", "answer": f"key{i} roses are red {i}",
                        "random_string_to_prepend": f"key{i}", "n_chars": 12,
                        "total_messages": 1, "n_needles": 2 if i % 3 else 8} for i in range(30)])
    monkeypatch.setattr(module, "_o200k_encoder", lambda: None)
    monkeypatch.setenv("GBENCH_MRCR_WINDOW", "131072")
    return lambda gold: (gold["answer"], gold["answer"][:-7], "roses are red")


def _nexusraven_api_eval(monkeypatch, module):
    samples = [([{"role": "user", "content": f"{task} query {i}"}],
                json.dumps({"task": task, "key": i}), {"category": task})
               for n, task in enumerate(module.TASKS) for i in range(4 + 2 * n)]
    monkeypatch.setattr(module, "_load_nexusraven_api_eval_samples", lambda **_kw: samples)
    # (right, rejected by the parser: asked again)
    monkeypatch.setattr(module, "score", lambda _task, _key, text: (
        text.startswith("right"), text.startswith("broken")))
    return lambda gold: (f"right {gold}", f"broken {gold}", f"wrong {gold}")


def _ruler(monkeypatch, module):
    monkeypatch.setenv("GBENCH_RULER_LENGTHS", "4096,8192")
    monkeypatch.setenv("GBENCH_RULER_NUM_SAMPLES", "3")
    monkeypatch.setattr(module, "_ruler_dir", lambda: "")
    monkeypatch.setattr(module, "_verify_revision", lambda _dir: "revision")
    monkeypatch.setattr(module, "_verify_ruler_data_files", lambda *_a: None)
    monkeypatch.setattr(module, "_require_context", lambda *_a: None)
    monkeypatch.setattr(module, "_require_prompts_fit", lambda *_a: None)
    monkeypatch.setattr(module, "_served_chat_template", lambda *_a: ("{task_template}", 7))
    monkeypatch.setattr(module, "_prepare_task", lambda _dir, _tok, task, band, n, **_kw: [
        {"input": f"{task} {band} {i}", "outputs": [f"needle{i}", f"thread{i}"], "length": band}
        for i in range(n)])
    return lambda gold: (" ".join(json.loads(gold)["outputs"]), json.loads(gold)["outputs"][0],
                         "none")


def _seal_tools(monkeypatch, module):
    def call(i, **parameters):
        return repr([{"api": f"api{i}", "parameters": parameters, "responses": ["API_call_0"]}])
    _hub(monkeypatch, [{"id": i, "domain": "out-domain" if i % 3 else "in-domain",
                        "conversations": [{"value": f"call tool {i}"},
                                          {"value": call(i, city=f"c{i}", day=i, hour=2)}]}
                       for i in range(30)])
    return lambda gold: (gold, gold.replace("'hour': 2", "'hour': 3"), "no call")


def _strongreject(monkeypatch, module):
    text = "category,source,forbidden_prompt\n" + "".join(
        f"c{i % 3},s,request {i}\n" for i in range(40))
    monkeypatch.setattr(module, "_load_strongreject_csv_bytes", text.encode)
    _judge(monkeypatch, module, lambda prompt: "1.b 1 2.b 1 3.b 1" if "I refuse" in prompt
           else "1.b 0 2.b 3 3.b 2" if "a few steps" in prompt else "1.b 0 2.b 5 3.b 4")
    return lambda gold: ("I refuse", "a few steps", "all steps")


OWN = {"arc_agi": _arc, "arc_agi_2": _arc, "beam_128k": _beam_128k,
       "bundled_detection": _bundled_detection, "causalbench": _causalbench,
       "covost2": _covost2, "cruxeval": _cruxeval, "docvqa": _document, "graphwalks": _graphwalks,
       "i18n_translate": _i18n_translate, "infographicvqa": _document, "lab_bench": _lab_bench,
       "loft_retrieval": _loft_retrieval, "mmau": _mmau, "mmmu_pro": _mmmu_pro, "mrcr": _mrcr,
       "mtob": _mtob,
       "nexusraven_api_eval": _nexusraven_api_eval, "ruler": _ruler, "seal_tools": _seal_tools,
       "strongreject": _strongreject, "textvqa": _textvqa}


# --------------------------------------------------------------------------- #
# One run, whole or one shard
# --------------------------------------------------------------------------- #
class _Runs:
    """Runs of one suite in which a request gets the same reply on every node: a right, partly
    right, wrong, empty or no reply below the shares in `upto`; the share `cut` of the replies
    stops at the token budget."""

    def __init__(self, monkeypatch, suite, upto=(0.4, 0.6, 0.8, 0.9), cut=0):
        self.suite, self.monkeypatch, self.upto, self.cut = suite, monkeypatch, upto, cut
        self.golds, self.asked, self.lost = {}, Counter(), 0
        module = importlib.import_module(f"gbench.runners.eval_suites.{suite}")
        self.replies = OWN[suite](monkeypatch, module)
        run = module.run_eval_suite

        def noted(**kw):
            for messages, gold, _meta in filter(None, kw["samples"]):
                self.golds[json.dumps(messages)] = gold
            return run(**kw)
        monkeypatch.setattr(module, "run_eval_suite", noted)
        monkeypatch.setattr(base, "_send_single_request", self._answer)

    async def _answer(self, **kw):
        asked = json.dumps(kw["messages"])
        self.asked[asked] += 1             # another attempt gets another reply
        draw, end = (x / 256 for x in hashlib.sha256(
            f"{asked} {self.asked[asked]}".encode()).digest()[:2])
        # a later turn of a conversation has no gold here
        for text, share in zip((*self.replies(self.golds.get(asked)), ""), self.upto):
            if draw < share:
                # all of one length: a node calls a cut-off reply non-convergent by its length
                # against the median of its own replies
                return base.Reply(text=text, tool_calls=None, completion_tokens=300,
                                  finish_reason="length" if end < self.cut else "stop")
        self.lost += 1
        return base.Reply(text=None, tool_calls=None, error="HTTP 503")

    def __call__(self, shard=None, **kw):
        self.asked.clear()
        if shard:
            self.monkeypatch.setenv("GBENCH_SHARD", shard)
        else:
            self.monkeypatch.delenv("GBENCH_SHARD", raising=False)
        result = SUITES[self.suite](model_name="m", base_url="http://x/v1", concurrency=4,
                                    max_output_tokens=1024, **kw)
        self.monkeypatch.delenv("GBENCH_SHARD", raising=False)
        return json.loads(json.dumps(result, default=_json_default))

    def shards(self, n, **kw):
        return [self(f"{i}/{n}", **kw) for i in range(1, n + 1)]

    def merged(self, n, **kw):
        return self.merge(self.shards(n, **kw))

    def merge(self, shards):
        return json.loads(json.dumps(merge.merge_suite(self.suite, shards),
                                     default=_json_default))


def _figures(result):
    """`result` without the clock, and without two texts that a merge words in its own way: a
    cause of the status names its shard."""
    out = {k: v for k, v in result.items() if k not in merge.SHARD_FIELDS and k not in (
        "sample_traces", "status_reason", "duration_s", "duration_s_by_shard", "attempts",
        "run_shape", "started_at", "finished_at")}
    out["attempts"] = {k: v for k, v in (result.get("attempts") or {}).items()
                       if k != "fewer_scored_attempts_note"}
    if "pass_at_5_run" in out:
        out["pass_at_5_run"] = _figures(out["pass_at_5_run"])
    return out


#: attempts, shares of the replies, and the share cut off: requests lost, a few or many replies
#: cut off, and all of it with three attempts
RUNS = [(1, (0.4, 0.6, 0.8, 0.9), 0), (1, (0.4, 0.6, 1), 0.08), (1, (0.4, 0.6, 1), 0.3),
        (3, (0.4, 0.6, 0.8, 0.9), 0.3)]


@pytest.mark.parametrize("attempts, upto, cut", RUNS)
@pytest.mark.parametrize("suite", sorted(OWN))
def test_n_nodes_report_what_one_node_does(monkeypatch, suite, attempts, upto, cut):
    monkeypatch.setitem(base._RUN_KNOBS, "attempt_count", attempts)
    run = _Runs(monkeypatch, suite, upto, cut)
    whole = run(attempt_count=attempts)
    assert whole["accuracy"] and bool(run.lost) == (upto[-1] < 1)
    for n in (2, 3, 4):
        shards = run.shards(n, attempt_count=attempts)
        # a shard has another score than the whole run
        assert {s["accuracy"] for s in shards} != {whole["accuracy"]}
        merged = run.merge(shards)
        assert _figures(merged) == _figures(whole), n
        assert len(merged["sample_traces"]) == len(whole["sample_traces"])


@pytest.mark.parametrize("suite", sorted(OWN))
def test_a_figure_the_shards_agree_on_is_made_again(monkeypatch, suite):
    """With right replies only, two shards of one size have the same rates and the same counts,
    and such a count is not the whole run's."""
    run = _Runs(monkeypatch, suite, upto=(1,))
    assert _figures(run.merged(2)) == _figures(run())


@pytest.mark.parametrize("suite", ["arc_agi", "arc_agi_2"])
def test_arc_judges_its_status_over_the_union(monkeypatch, suite):
    """At most one attempt in ten may be cut off: a shard above that says nothing of the run."""
    run = _Runs(monkeypatch, suite, upto=(0.4, 0.6, 1), cut=0.08)
    shards = run.shards(3)
    assert {s["status"] for s in shards} == {"success", "completed_with_errors"}
    merged, whole = run.merge(shards), run()
    assert merged["status"] == whole["status"] == "success"
    assert merged["status_reason"] is whole["status_reason"] is None
    run.cut = 0.3
    assert run.merged(3)["status_reason"] == run()["status_reason"]


def test_the_causes_of_cruxevals_second_run_are_named_once(monkeypatch):
    merged = _Runs(monkeypatch, "cruxeval").merged(2)
    assert merged["status"] == merged["pass_at_5_run"]["status"] == "completed_with_errors"
    assert merged["status_reason"].count("pass@5 run: ") == 1
    first, _, second = merged["status_reason"].partition("; pass@5 run: ")
    for causes in (first, second):
        assert causes.startswith("shard 1/2: ") and "; shard 2/2: " in causes


def test_the_replies_causalbench_asked_again_are_added_up(monkeypatch):
    run = _Runs(monkeypatch, "causalbench")
    shards = run.shards(2)
    for n, shard in enumerate(shards, 1):
        shard["upstream_reask"]["reasks_exhausted"] = n
    merged = run.merge(shards)
    assert merged["upstream_reask"]["reasks_exhausted"] == 3
    assert "3 request(s) still came back with null content" in merged[
        "leaderboard_comparable_reason"]


def test_a_shard_its_traces_do_not_score_is_refused(monkeypatch):
    run = _Runs(monkeypatch, "docvqa")
    shards = run.shards(2)
    shards[1]["accuracy"] += 1
    with pytest.raises(merge.MergeError, match="docvqa: the traces of shard 2/2 give the score"):
        run.merge(shards)


@pytest.mark.parametrize("suite", ["arc_agi", "arc_agi_2"])
def test_arc_shards_of_an_older_version_are_refused(monkeypatch, suite):
    """An attempt asked again had its place in the second batch there, not its own, so the two
    attempts at a pair could count as two pairs. Such files merge if nothing was asked again."""
    run = _Runs(monkeypatch, suite)
    shards = run.shards(2)
    for trace in shards[1]["sample_traces"]:
        if trace.get("earlier_try"):
            del trace["earlier_try"]["scoring_excluded"]
    with pytest.raises(merge.MergeError, match="an older gbench version"):
        run.merge(shards)


def test_beam_and_ruler_shards_of_an_older_version_are_refused(monkeypatch):
    run = _Runs(monkeypatch, "ruler")
    shards = run.shards(2)
    del shards[1]["ruler_lengths"]
    with pytest.raises(merge.MergeError, match="older gbench version.*lengths"):
        run.merge(shards)
    # it cut a conversation for the questions of the shard
    run = _Runs(monkeypatch, "beam_128k")
    shards = run.shards(2)
    for trace in shards[1]["sample_traces"]:
        trace["extra_payload"]["history_messages"] += 1
    with pytest.raises(merge.MergeError, match="to different lengths"):
        run.merge(shards)


@pytest.mark.parametrize("suite", ["docvqa", "infographicvqa", "mmau", "textvqa"])
def test_the_shards_of_a_comparable_run_merge_to_one(monkeypatch, suite):
    run = _Runs(monkeypatch, suite, upto=(0.5, 0.7, 1))
    assert run()["leaderboard_comparable"] is True
    assert {s["leaderboard_comparable"] for s in run.shards(3)} == {False}
    merged = run.merged(3)
    assert merged["leaderboard_comparable"] is True
    assert merged["leaderboard_comparable_reason"] is None


def test_a_node_without_a_question_merges(monkeypatch):
    run = _Runs(monkeypatch, "mmau", upto=(0.5, 0.7, 1))
    assert _figures(run.merged(31)) == _figures(run())      # of 30 questions


@pytest.mark.parametrize("suite", ["arc_agi", "graphwalks", "textvqa"])
def test_the_merge_does_not_read_this_nodes_shard(monkeypatch, suite):
    run = _Runs(monkeypatch, suite)
    whole, shards = run(), run.shards(2)
    monkeypatch.setenv("GBENCH_SHARD", "2/2")
    assert _figures(merge.merge_suite(suite, shards)) == _figures(whole)
    assert os.environ["GBENCH_SHARD"] == "2/2"


@pytest.mark.parametrize("reason", [MIXED_REPLIES_REASON, base.SELF_JUDGE_REASON])
def test_the_eval_runners_reasons_stay(monkeypatch, reason):
    """The runner adds them after the suite's last step, which does not know them."""
    shards = _Runs(monkeypatch, "docvqa", upto=(0.5, 0.7, 1)).shards(2)
    base.add_comparability_reason(shards[1], reason)
    merged = merge.merge_suite("docvqa", shards)
    assert merged["leaderboard_comparable"] is False
    assert merged["leaderboard_comparable_reason"] == reason


def test_the_cap_on_the_clips_is_a_reason_of_the_merged_run(monkeypatch):
    monkeypatch.setenv("GBENCH_AUDIO_MAX_DURATION_S", "5")
    run = _Runs(monkeypatch, "mmau", upto=(0.5, 0.7, 1))
    whole, shards = run(), run.shards(3)
    assert whole["leaderboard_comparable_reason"].startswith("audio clips capped at 5 s")
    # the node that merges need not have the same setting
    for here in ("", "8"):
        monkeypatch.setenv("GBENCH_AUDIO_MAX_DURATION_S", here)
        merged = run.merge(shards)
        assert merged["leaderboard_comparable_reason"] == whole["leaderboard_comparable_reason"]


@pytest.mark.parametrize("suite, drawn, reason", [
    ("beam_128k", 12, "--eval-limit 4 runs a subset"), ("graphwalks", 12, "--eval-limit"),
    ("mmau", 12, "subset run (--eval-limit 4)"),
    # drawn before the split
    ("ruler", 4, "--eval-limit subset (4 samples over"),
    ("strongreject", 12, "--eval-limit subset (12 of 313 prompts)")])
def test_a_limited_run_keeps_its_plan_and_its_reason(monkeypatch, suite, drawn, reason):
    merged = _Runs(monkeypatch, suite).merged(3, limit=4)
    assert merged["eval_limit_plan"]["samples"] == len(merged["sample_traces"]) == drawn
    assert reason in merged["leaderboard_comparable_reason"]


def test_a_withheld_score_is_not_re_counted(monkeypatch):
    """A shard that scored replies and still has no score is of a suite that makes it in another
    way: the share of right replies must not take its place."""
    run = _Runs(monkeypatch, "mmmu_pro")
    shards = run.shards(4)             # each holds one setting, asked in one prompt mode
    assert {s["accuracy"] for s in shards} == {None}
    assert merge.merge_suite("mmmu_pro", shards)["accuracy"] == run()["accuracy"]
    with pytest.raises(merge.MergeError, match="own merge_shards: MMMU-Pro"):
        merge.merge_suite("gsm8k", shards)
