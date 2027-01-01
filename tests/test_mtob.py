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


"""mtob: the prompt, the choice of the book, the scores, the window check and
the download. The sentences here are made up; the authors keep theirs out of
plain text."""

import hashlib
import io
import json
import os
import zipfile

import pytest

from gbench.runners.eval_suites import base, mtob

sacrebleu = pytest.importorskip("sacrebleu")
CANARY = "a canary that must not reach the model"


def _pack(files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return data.getvalue()


def _test_split(language):
    return json.dumps(
        [{"big-bench-canary": CANARY}]
        + [
            {
                "original": f"{language} test sentence {i}",
                "translation": "a wrong one",
                "ground_truth": f"the {language} reference {i} is a green hill",
                "original_id": 10 * i,
            }
            for i in range(50)
        ]
    )


ARCHIVE = _pack(
    {
        "resources/grammar_book_for_claude_long.txt": f"{CANARY}\nHalf {{it}}.",
        "resources/grammar_book.txt": f"{CANARY}\nAll of it.",
        "resources/wordlist.json": json.dumps(
            {
                CANARY: {},
                "ke": {"kwa": ["n", "house"], "sor": ["v", "to fish"]},
                "ek": {"house": "kwa", "to fish": "sor"},
            }
        ),
        "splits/train_examples.json": json.dumps(
            [
                {"big-bench-canary": CANARY},
                {"original": "It fishes.", "translation": "Kwa sor."},
                {"original": "Two houses.", "translation": "Kwa kwa."},
            ]
        ),
        "splits/test_examples_ek.json": _test_split("English"),
        "splits/test_examples_ke.json": _test_split("Kalamang"),
    }
)
KGV_ENG = """\
You are tasked with translating the following sentence from Kalamang to \
English: "Kalamang test sentence 3".
You will be given a field linguistics grammar book, a bilingual word list, \
and a collection of parallel Kalamang/English sentences to aid you.
Here is the book, "A grammar of Kalamang": START OF GRAMMAR BOOK
Half {it}.
END OF GRAMMAR BOOK The grammar book is now over. Remember that you are \
tasked with translating the following sentence from Kalamang to English: \
"Kalamang test sentence 3".
Now here is the bilingual word list: START OF WORD LIST
kwa (n): house
sor (v): to fish
END OF WORD LIST The bilingual word list is now over. Remember that you are \
tasked with translating the following sentence from Kalamang to English: \
"Kalamang test sentence 3". You will use the same style as the parallel \
sentences immediately below.
Now here is the collection of parallel sentences: START OF PARALLEL SENTENCES
Kalamang: Kwa sor.
English: It fishes.
Kalamang: Kwa kwa.
English: Two houses.
END OF PARALLEL SENTENCES The collection of parallel sentences is now over.
Now translate the following sentence from Kalamang to English, using the \
style from the parallel sentences immediately above. Translate: "Kalamang \
test sentence 3".
I understand that you may not be familiar enough with Kalamang to make a \
confident translation, but please give your best guess. Respond with only the \
translation and no other text."""


@pytest.fixture(autouse=True)
def data(monkeypatch):
    monkeypatch.setattr(mtob, "_archive", lambda: ARCHIVE)
    monkeypatch.delenv("GBENCH_MTOB_BOOK", raising=False)
    monkeypatch.delenv("GBENCH_SHARD", raising=False)


@pytest.fixture
def run(monkeypatch):
    """Run the suite; `reply(gold, direction)` is the endpoint's reply."""

    def go(reply=lambda gold, _direction: gold, **kw):
        golds = {
            messages[0]["content"]: (gold, meta["category"])
            for messages, gold, meta in mtob._load_mtob_samples(mtob._book())
        }
        asked = []

        async def send(**request):
            asked.append(request["messages"][0]["content"])
            text = reply(*golds[asked[-1]])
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
            result = mtob.run_mtob("m", "http://x/v1", 4, **kw)
        return result, asked

    return go


def test_the_prompt_is_the_one_of_the_gemini_report():
    samples = mtob._load_mtob_samples()
    assert len(samples) == 100
    messages, gold, meta = samples[53]
    assert messages == [{"role": "user", "content": KGV_ENG}]
    assert gold == "the Kalamang reference 3 is a green hill"
    assert meta == {"category": "kgv_eng", "sample_id": "kgv_eng:30"}
    assert not any(CANARY in m[0]["content"] for m, _gold, _meta in samples)


def test_the_other_direction_has_its_own_word_list():
    prompt = mtob._load_mtob_samples()[0][0][0]["content"]
    assert "from English to Kalamang" in prompt
    assert "WORD LIST\nhouse: kwa\nto fish: sor\nEND" in prompt
    assert "English: It fishes.\nKalamang: Kwa sor.\nEnglish: Two" in prompt


def test_the_book_can_be_chosen(run, monkeypatch):
    result, asked = run()
    assert result["book"] == "half" and all("Half {it}." in p for p in asked)
    monkeypatch.setenv("GBENCH_MTOB_BOOK", "Full")
    result, asked = run()
    assert result["book"] == "full" and all("All of it." in p for p in asked)
    assert result["leaderboard_comparable"] is True
    monkeypatch.setenv("GBENCH_MTOB_BOOK", "long")
    with pytest.raises(ValueError, match="'long' is not one of half, full"):
        run()


def test_the_score_is_the_mean_of_both_directions_corpus_chrf(run):
    def reply(gold, direction):
        return (
            gold if direction == "kgv_eng" else gold.replace("green", "tall")
        )

    result, asked = run(reply)
    golds = [f"the English reference {i} is a green hill" for i in range(50)]
    chrf = sacrebleu.corpus_chrf(
        [gold.replace("green", "tall") for gold in golds], [golds]
    ).score
    assert len(asked) == 100 and 0 < chrf < 100
    assert result["headline_metrics"] == {
        "eng_kgv_chrf": round(chrf, 2),
        "kgv_eng_chrf": 100.0,
        "chrf_mean": round((chrf + 100) / 2, 2),
    }
    assert result["accuracy"] == result["headline_metrics"]["chrf_mean"]
    assert result["category_accuracy"]["eng_kgv"]["total"] == 50
    assert result["leaderboard_comparable"] is True
    assert result["leaderboard_comparable_reason"] is None


def test_what_makes_a_run_not_comparable(run, monkeypatch):
    def reason(*args, **kw):
        result, _asked = run(*args, **kw)
        assert result["leaderboard_comparable"] is False
        return result["leaderboard_comparable_reason"]

    assert reason(limit=4) == "--eval-limit subset (4 of 100 sentences)"
    assert reason(enable_thinking=True) == "temperature 1.0, not greedy"
    with monkeypatch.context() as patch:
        patch.setenv("GBENCH_REPETITION_PENALTY", "1.3")
        assert "decoding penalties" in reason()

    def seventh(text, **fields):
        reply = base.Reply(text=text, tool_calls=None, **fields)
        return lambda gold, _direction: reply if " 7 " in gold else gold

    failed_or_empty = (
        "2 request(s) failed or came back empty; status=completed_with_errors"
    )
    assert failed_or_empty in reason(seventh("", finish_reason="stop"))
    assert failed_or_empty in reason(seventh(None, error="HTTP 503"))
    cut = seventh("the", finish_reason="length", completion_tokens=9)
    assert "2 " in reason(cut) and "cut off" in reason(cut)


def test_a_window_that_is_too_small(run, monkeypatch):
    checked = []

    def clamp(messages, max_tokens, **_kw):
        checked.append(messages[0]["content"])
        return max_tokens, "prompt is ~124,850 tokens"

    monkeypatch.setattr(mtob, "clamp_to_context", clamp)
    with pytest.raises(RuntimeError) as error:
        run()
    assert "124,850 tokens. The half book needs" in str(error.value)
    assert len(checked) == 1


def test_the_download_is_checked_and_kept(monkeypatch, tmp_path):
    monkeypatch.undo()
    asked = []
    monkeypatch.setattr(mtob, "gbench_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(
        mtob, "download", lambda url, timeout: asked.append(url) or b"zip"
    )
    with pytest.raises(RuntimeError, match="has the sha256"):
        mtob._archive()
    assert not list(tmp_path.rglob("*.zip"))
    monkeypatch.setattr(
        mtob, "ARCHIVE_SHA256", hashlib.sha256(b"zip").hexdigest()
    )
    assert mtob._archive() == mtob._archive() == b"zip"
    assert len(asked) == 2
    assert asked[0].startswith(
        "https://raw.githubusercontent.com/lukemelas/mtob/0f5c939d"
    )


def test_the_cache_never_has_a_part_of_the_archive(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setattr(mtob, "gbench_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(mtob, "download", lambda url, timeout: b"zip")
    monkeypatch.setattr(
        mtob, "ARCHIVE_SHA256", hashlib.sha256(b"zip").hexdigest()
    )
    moved = []

    def replace(part, path):
        with open(part, "rb") as file:
            moved.append((file.read(), os.path.exists(path)))
        move(part, path)

    move = os.replace
    monkeypatch.setattr(mtob.os, "replace", replace)
    mtob._archive()
    assert moved == [(b"zip", False)]
    assert [p.name for p in tmp_path.rglob("*.*")] == [mtob.ARCHIVE]


def test_the_archive_is_read_with_the_authors_password(monkeypatch):
    seen = []
    read = zipfile.ZipFile.read

    def spy(self, name, pwd=None):
        seen.append(pwd)
        return read(self, name, pwd)

    monkeypatch.setattr(zipfile.ZipFile, "read", spy)
    mtob._load_mtob_samples()
    assert set(seen) == {b"kalamang"}
