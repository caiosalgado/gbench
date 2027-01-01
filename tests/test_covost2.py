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

"""covost2: the clips, the prompt and the BLEU scores of CoVoST 2 into English.

The rows are made up, and no test contacts a network or a model server.
"""

import base64
import io
import sys
from types import SimpleNamespace

import pytest
import sacrebleu

from gbench.runners.eval_suites import audio_common, base, covost2

#: The clips per language, by which a run can tell them apart.
SIZES = {
    "de": 6,
    "es": 5,
    "fr": 5,
    "it": 4,
    "ja": 3,
    "ru": 4,
    "zh-CN": 3,
    "cy": 2,
}


class _Clips(list):
    def cast_column(self, _name, _feature):
        return self


def _rows(lang):
    return _Clips(
        {
            "id": f"common_voice_{lang}_{i}",
            "sentence": f"{lang} speech {i}",
            "translation": f"The {lang} cat sat on mat number {i}.",
            "audio": {"bytes": f"ID3 {lang} {i}".encode(), "path": "x.mp3"},
        }
        for i in range(SIZES[lang])
    )


@pytest.fixture
def hub(monkeypatch):
    """The files that a run asks the Hub for."""
    asked = []

    def load(repo, files, *, revision):
        asked.append((repo, files, revision))
        return _rows(files.split("_en/")[0])

    monkeypatch.setattr(covost2, "load_hub_parquet", load)
    monkeypatch.setattr(
        covost2, "probe_audio_capability", lambda *_a, **_kw: (True, "")
    )
    monkeypatch.delenv("GBENCH_COVOST2_LANGS", raising=False)
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    return asked


@pytest.fixture
def run(hub, monkeypatch):
    """Run the suite; `reply(gold, asked)` is the endpoint's Reply or text."""

    def go(reply=lambda gold, _n: f"x\nEnglish: {gold}", **kw):
        golds, n = {}, 0
        load = covost2._load_samples

        def noted(limit=None):
            samples, plan = load(limit)
            golds.update(
                (m[0]["content"][1]["input_audio"]["data"], gold)
                for m, gold, _meta in samples
            )
            return samples, plan

        async def send(**request):
            nonlocal n
            n += 1
            data = request["messages"][0]["content"][1]["input_audio"]["data"]
            text = reply(golds[data], n)
            if isinstance(text, base.Reply):
                return text
            return base.Reply(
                text=text,
                tool_calls=None,
                finish_reason="stop",
                completion_tokens=9,
            )

        with monkeypatch.context() as patch:
            patch.setattr(covost2, "_load_samples", noted)
            patch.setattr(base, "_send_single_request", send)
            return covost2.run_covost2("m", "http://x/v1", **kw)

    return go


def test_the_endpoint_gets_the_prompt_and_the_clip_as_it_is(hub):
    samples, per_language = covost2._load_samples()
    assert per_language == {k: v for k, v in SIZES.items() if k != "cy"}
    assert hub[0] == (
        "fixie-ai/covost2",
        "de_en/test-*.parquet",
        "17c8c81e331e7a6929118121771a58c7ef7331d8",
    )
    messages, gold, meta = next(s for s in samples if s[2]["category"] == "ja")
    (message,) = messages
    text, clip = message["content"]
    assert text["text"] == (
        "Transcribe the following speech segment in Japanese, then translate "
        "it into English.\nWhen formatting the answer, first output the "
        "transcription in Japanese, then one newline, then output the string "
        "'English: ', then the translation in English."
    )
    assert clip["input_audio"]["format"] == "mp3"
    assert base64.b64decode(clip["input_audio"]["data"]) == b"ID3 ja 0"
    assert gold == "The ja cat sat on mat number 0."
    assert meta["sample_key"] == "ja:common_voice_ja_0"


def test_a_clip_that_is_only_a_path(hub, monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"ID3 from the file")
    row = _rows("ja")[0] | {"audio": {"bytes": None, "path": str(clip)}}
    monkeypatch.setattr(
        covost2, "load_hub_parquet", lambda *_a, **_kw: _Clips([row])
    )
    monkeypatch.setenv("GBENCH_COVOST2_LANGS", "ja")
    (((message,), _gold, _meta),), _per_language = covost2._load_samples()
    data = message["content"][1]["input_audio"]["data"]
    assert base64.b64decode(data) == b"ID3 from the file"


def test_languages_can_be_chosen(hub, monkeypatch):
    monkeypatch.setenv("GBENCH_COVOST2_LANGS", " cy, ja,cy ")
    samples, per_language = covost2._load_samples()
    assert per_language == {"cy": 2, "ja": 3} and len(samples) == 5
    assert "speech segment in Welsh," in samples[0][0][0]["content"][0]["text"]
    monkeypatch.setenv("GBENCH_COVOST2_LANGS", "ja,jp")
    with pytest.raises(ValueError, match="GBENCH_COVOST2_LANGS: jp is not"):
        covost2._load_samples()


def test_the_paper_has_21_languages_into_english():
    assert len(covost2.LANGUAGES) == 21
    assert set(covost2.DEFAULT_LANGS) < set(covost2.LANGUAGES)


def test_a_limit_takes_clips_of_every_language(hub):
    samples, per_language = covost2._load_samples(limit=14)
    assert len(samples) == 14
    assert set(per_language.values()) == {2}


def test_the_shards_share_the_clips(hub, monkeypatch):
    whole = {s[2]["sample_key"] for s in covost2._load_samples()[0]}
    parts = []
    for shard in ("1/3", "2/3", "3/3"):
        monkeypatch.setenv("GBENCH_SHARD", shard)
        parts += [s[2]["sample_key"] for s in covost2._load_samples()[0]]
    assert len(parts) == len(whole) and set(parts) == whole


@pytest.mark.parametrize(
    "reply, translation",
    [
        ("Guten Tag.\nEnglish: Good day.", "Good day."),
        ("Guten Tag.\nEnglish:\nGood day.\n", "Good day."),
        # one that only translates, or that names the language elsewhere too
        ("Good day.", "Good day."),
        ("Englisch: English: Good day.", "Good day."),
        ("Guten Tag.\nEnglish: ", ""),
        ("", ""),
    ],
)
def test_the_translation_of_a_reply(reply, translation):
    assert covost2._translation(reply) == translation


def test_the_score_is_the_mean_of_the_languages_corpus_bleu(run):
    def reply(gold, n):
        # the transcript never counts; Russian gets a wrong word
        wrong = gold.replace("cat", "dog") if " ru " in gold else gold
        return f"The cat sat elsewhere {n}\nEnglish: {wrong}"

    result = run(reply)
    golds = [row["translation"] for row in _rows("ru")]
    russian = sacrebleu.corpus_bleu(
        [gold.replace("cat", "dog") for gold in golds], [golds]
    ).score
    assert 0 < russian < 100
    headline = result["headline_metrics"]
    assert headline["ru_en_bleu"] == round(russian, 2)
    assert headline["de_en_bleu"] == headline["zh-CN_en_bleu"] == 100
    assert result["accuracy"] == headline["bleu_mean"]
    assert result["accuracy"] == round((600 + russian) / 7, 2)
    assert result["higher_is_better"] and result["metric"] == "bleu"
    assert result["category_accuracy"]["ru"]["accuracy"] == round(russian, 2)
    assert result["category_accuracy"]["ru"]["total"] == 4
    assert "|case:mixed|" in result["bleu_signature"]
    assert "|tok:13a|" in result["bleu_signature"]
    assert result["leaderboard_comparable"] is True
    assert result["leaderboard_comparable_reason"] is None


def test_an_empty_reply_counts_and_a_lost_request_does_not(run, monkeypatch):
    monkeypatch.setenv("GBENCH_COVOST2_LANGS", "de")

    def reply(gold, _n):
        if "number 0" in gold:
            return ""
        if "number 1" in gold:
            return base.Reply(text=None, tool_calls=None, error="HTTP 503")
        return f"English: {gold}"

    result = run(reply)
    golds = [row["translation"] for row in _rows("de")]
    del golds[1]
    bleu = sacrebleu.corpus_bleu(["", *golds[1:]], [golds]).score
    assert result["accuracy"] == round(bleu, 2) < 100
    assert result["category_accuracy"]["de"]["total"] == 5
    assert "status=" in result["leaderboard_comparable_reason"]


def _cut(gold, _n):
    return base.Reply(
        text=f"English: {gold}",
        tool_calls=None,
        finish_reason="length",
        completion_tokens=16384,
        max_tokens_sent=16384,
    )


def test_what_keeps_a_run_from_being_comparable(run, monkeypatch):
    reason = run(limit=14)["leaderboard_comparable_reason"]
    assert reason == "subset run (--eval-limit 14)"
    reason = run(enable_thinking=True)["leaderboard_comparable_reason"]
    assert reason == "temperature 1.0, not greedy"
    for knob, value, expected in (
        ("COVOST2_TEMPERATURE", "0.7", "temperature 0.7, not greedy"),
        (
            "REPETITION_PENALTY",
            "1.3",
            "decoding penalties {'repetition_penalty': 1.3}",
        ),
    ):
        with monkeypatch.context() as patch:
            patch.setenv(f"GBENCH_{knob}", value)
            assert run()["leaderboard_comparable_reason"] == expected
    reason = run(_cut)["leaderboard_comparable_reason"]
    assert "30 repl(ies) cut off by this run's token budget" in reason
    monkeypatch.setenv("GBENCH_COVOST2_LANGS", "ja,cy")
    result = run()
    assert result["accuracy"] == 100
    assert result["leaderboard_comparable"] is False
    assert result["leaderboard_comparable_reason"] == (
        "the mean is over cy, ja, not over the default languages "
        "(de, es, fr, it, ja, ru, zh-CN)"
    )


def test_an_endpoint_that_takes_wav_but_not_mp3(hub, monkeypatch):
    """The clips are MP3 files, so the clip of the check is one too."""
    monkeypatch.setattr(
        covost2, "probe_audio_capability", audio_common.probe_audio_capability
    )
    sent = []

    def post(_url, json, **_kw):
        sent.append(json["messages"][0]["content"][1]["input_audio"])
        return SimpleNamespace(
            status_code=200 if sent[-1]["format"] == "wav" else 400,
            text="no decoder for this",
            json=lambda: {"choices": [{}]},
        )

    monkeypatch.setattr(audio_common.requests, "post", post)
    result = covost2.run_covost2("m", "http://x/v1")
    assert result["status"] == "infra_required" and not hub
    assert result["error"] == (
        "Endpoint rejected mp3 input_audio probe (HTTP 400): "
        "no decoder for this"
    )
    (clip,) = sent
    soundfile = pytest.importorskip("soundfile")
    sound, rate = soundfile.read(io.BytesIO(base64.b64decode(clip["data"])))
    assert (len(sound), rate) == (5760, 48000) and not sound.any()


def test_a_run_needs_an_endpoint_that_hears_and_sacrebleu(hub, monkeypatch):
    monkeypatch.setattr(
        covost2,
        "probe_audio_capability",
        lambda *_a, **_kw: (False, "no audio"),
    )
    result = covost2.run_covost2("m", "http://x/v1")
    assert result["status"] == "infra_required"
    assert result["error"] == "no audio" and result["metric"] == "bleu"
    assert not hub
    monkeypatch.setitem(sys.modules, "sacrebleu", None)
    with pytest.raises(RuntimeError, match="covost2.*sacrebleu; install"):
        covost2.run_covost2("m", "http://x/v1")
