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

"""Offline unit tests for Pillar 9 audio evaluation suites and audio_common."""

import base64
import importlib
import io
import json
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from gbench.runners.eval_suites import SUITES
from gbench.runners.eval_suites.audio_common import (
    CER_LANGUAGES,
    TARGET_SAMPLE_RATE,
    AudioPrerequisiteError,
    audio_input_part,
    corpus_cer_pct,
    corpus_wer_pct,
    encode_audio_to_wav_b64,
    encode_waveform_to_wav_bytes,
    normalize_asr_text,
    probe_audio_capability,
    squad_exact_match,
    squad_token_f1,
)
from gbench.runners.eval_suites.fleurs_asr import run_fleurs_asr
from gbench.runners.eval_suites.librispeech_asr import run_librispeech_asr
from gbench.runners.eval_suites.mmau import run_mmau, score_mmau_response
from gbench.runners.eval_suites.spoken_squad import run_spoken_squad
from gbench.runners.evals import (
    NAMED_ONLY_SUITES,
    builtin_all_suites,
    builtin_audio_suites,
    resolve_eval_names,
)


def _make_wav_bytes(duration_s: float = 0.25, sr: int = 16000, channels: int = 1) -> bytes:
    n_frames = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n_frames, endpoint=False, dtype=np.float32)
    wave_1d = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    pcm = (wave_1d * 32767.0).astype(np.int16)
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_audio_encoding_resample_mono_and_cap():
    stereo_48k = _make_wav_bytes(duration_s=2.0, sr=48000, channels=2)
    b64 = encode_audio_to_wav_b64({"bytes": stereo_48k, "path": None}, max_duration_s=0.5)
    decoded = base64.b64decode(b64)
    with wave.open(io.BytesIO(decoded), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == TARGET_SAMPLE_RATE
        assert wf.getnframes() == int(0.5 * TARGET_SAMPLE_RATE)

    part = audio_input_part({"array": np.zeros(800, dtype=np.float32), "sampling_rate": 8000})
    assert part["type"] == "input_audio"
    assert part["input_audio"]["format"] == "wav"
    assert len(part["input_audio"]["data"]) > 20


@pytest.mark.parametrize("sr", [48000, 44100, 32000, 24000])
def test_resampling_leaves_no_echo_of_the_high_tones(sr):
    t = np.arange(sr) / sr
    clip = 0.25 * np.sin(2 * np.pi * 1000 * t) + 0.25 * np.sin(2 * np.pi * 10000 * t)
    wav = encode_audio_to_wav_b64({"array": clip.astype(np.float32), "sampling_rate": sr})
    with wave.open(io.BytesIO(base64.b64decode(wav)), "rb") as wf:
        assert (wf.getframerate(), wf.getnframes()) == (16000, 16000)
        samples = np.frombuffer(wf.readframes(16000), dtype=np.int16) / 32767
    spectrum = np.abs(np.fft.rfft(samples)) / 8000  # entry k is the amplitude at k Hz
    assert spectrum[1000] == pytest.approx(0.25, rel=0.02)
    # 16 kHz can't hold the 10 kHz tone. Without a low-pass filter it sounds at 16 - 10 = 6 kHz.
    assert spectrum[6000] < 0.001


def test_resampling_without_scipy_is_a_missing_prerequisite(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.signal", None)
    with pytest.raises(AudioPrerequisiteError, match="requires `scipy`"):
        encode_audio_to_wav_b64({"array": np.zeros(480), "sampling_rate": 48000})


def test_wer_cer_and_squad_scoring_math():
    assert corpus_wer_pct(["Hello, world!"], ["hello world"]) == 0.0
    assert corpus_wer_pct(["the cat sat down"], ["the dog sat down"]) == 25.0
    assert corpus_cer_pct(["你好世界"], ["你好地球"]) == 50.0

    assert squad_exact_match("The Paris.", ["paris"]) == 1.0
    assert squad_exact_match("London", ["paris"]) == 0.0
    assert squad_token_f1("quick brown fox", ["the quick brown dog"]) == pytest.approx(
        2.0 / 3.0, abs=1e-4
    )


def test_normalize_asr_text_preserves_unicode_combining_marks_and_apostrophes():
    # Hindi (Devanagari matras and virama are Unicode Mc/Mn combining marks).
    assert normalize_asr_text("नमस्ते भारत, आज मौसम अच्छा है।") == "नमस्ते भारत आज मौसम अच्छा है"
    assert corpus_wer_pct(["किताब"], ["कताब"]) == 100.0

    # Arabic diacritics (Mn) must not split words into single-letter fragments.
    arabic = "السَّلَامُ عَلَيْكُمْ"
    assert len(normalize_asr_text(arabic).split()) == 2
    assert normalize_asr_text(arabic) == arabic

    # Thai vowel and tone marks (Mn) must be preserved in char-level CER mode.
    assert normalize_asr_text("สวัสดีครับ!", char_level=True) == "สวัสดีครับ"
    assert corpus_cer_pct(["สวัสดี"], ["สวสด"]) > 0.0

    # Yoruba stacked combining tone marks must not split words.
    assert normalize_asr_text("Ọ̀rọ̀ yìí dára.") == "ọ̀rọ̀ yìí dára"

    # Typographic apostrophes (French/English) match straight apostrophes.
    assert normalize_asr_text("L\u2019homme n\u2019est pas là.") == "l'homme n'est pas là"
    assert corpus_wer_pct(["L\u2019homme n\u2019est pas là."], ["L'homme n'est pas là."]) == 0.0
    assert normalize_asr_text("\u2018quoted\u2019 word") == "quoted word"
    assert "yue_hant_hk" in CER_LANGUAGES


def test_mmau_response_scoring():
    gold = {"letter": "B", "answer": "dog barking", "choices": ["car horn", "dog barking"]}
    assert score_mmau_response("B", gold) is True
    assert score_mmau_response("The answer is (B).", gold) is True
    assert score_mmau_response("The answer is **B**.", gold) is True
    assert score_mmau_response("**B**", gold) is True
    assert score_mmau_response("B. dog barking", gold) is True
    assert score_mmau_response("Option: B", gold) is True
    assert score_mmau_response("I hear a dog, so the answer is B.", gold) is True
    assert score_mmau_response("dog barking", gold) is True
    assert score_mmau_response("A", gold) is False

    # Prose answers starting with "A" must not be misparsed as option letter A.
    gold_b = {"letter": "B", "answer": "A dog barking", "choices": ["Silence", "A dog barking"]}
    gold_a = {"letter": "A", "answer": "Silence", "choices": ["Silence", "A dog barking"]}
    assert score_mmau_response("A dog barking", gold_b) is True
    assert score_mmau_response("A dog barking", gold_a) is False
    assert score_mmau_response("The answer is A dog barking", gold_a) is False


def test_audio_meta_target_named_only_and_license_guards():
    audio_suites = builtin_audio_suites()
    assert set(audio_suites) == {
        "covost2", "librispeech_asr", "fleurs_asr", "mmau", "spoken_squad"}
    for s in audio_suites:
        assert s in SUITES
        assert s in NAMED_ONLY_SUITES
        assert s not in builtin_all_suites()

    cfg = SimpleNamespace(
        evals=["audio"],
        exclude_nc=False,
        exclude_gated=False,
        exclude_undeclared=True,
    )
    filtered = resolve_eval_names(cfg, discover=False)
    assert set(filtered) == {"covost2", "librispeech_asr", "fleurs_asr", "mmau"}


def _start_stub_audio_server(reject_audio: bool, reply_fn):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if reject_audio:
                msg = b'{"error": "input_audio is not supported by this model"}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            reply = reply_fn(body)
            out = json.dumps({
                "id": "chatcmpl-stub",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_capability_probe_fails_closed_on_text_only_endpoint():
    srv, url = _start_stub_audio_server(reject_audio=True, reply_fn=lambda _: "ok")
    try:
        ok, reason = probe_audio_capability(url, "text-only-model")
        assert ok is False
        assert "HTTP 400" in reason

        res = run_librispeech_asr("text-only-model", url, concurrency=1, limit=2)
        assert res["status"] == "infra_required"
        assert res["failed"] is True
        assert res["accuracy"] is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_all_four_audio_suites_end_to_end(monkeypatch):
    wav_bytes = encode_waveform_to_wav_bytes(np.zeros(1600, dtype=np.float32), 16000)
    part = audio_input_part({"bytes": wav_bytes, "path": None})

    def reply_fn(body):
        content = body["messages"][0]["content"]
        text_parts = [p["text"] for p in content if p.get("type") == "text"]
        prompt = " ".join(text_parts)
        if "Reply OK." in prompt:
            return "OK"
        if "language code 'ja_jp'" in prompt:
            return "こんにちは"
        if "language code 'en_us'" in prompt:
            return "hello world"
        if "multiple-choice" in prompt:
            return "B"
        if "Question:" in prompt:
            return "Paris"
        return "hello world"

    srv, url = _start_stub_audio_server(reject_audio=False, reply_fn=reply_fn)
    try:
        # 1. LibriSpeech
        monkeypatch.setattr(
            "gbench.runners.eval_suites.librispeech_asr._load_librispeech_samples",
            lambda limit=None: (
                [
                    (
                        [{"role": "user", "content": [part, {"type": "text", "text": "Transcribe."}]}],
                        "hello world",
                        {"category": "test_clean", "split": "clean", "sample_id": "1",
                         "sample_key": "clean:1", "global_idx": 0},
                    ),
                    (
                        [{"role": "user", "content": [part, {"type": "text", "text": "Transcribe."}]}],
                        "hello there",
                        {"category": "test_other", "split": "other", "sample_id": "2",
                         "sample_key": "other:2", "global_idx": 1},
                    ),
                ],
                {"test_clean": 1, "test_other": 1},
            ),
        )
        r_libri = run_librispeech_asr("audio-model", url, concurrency=2, limit=2)
        assert r_libri["higher_is_better"] is False
        assert r_libri["headline_metrics"]["test_clean_wer_pct"] == 0.0
        assert r_libri["headline_metrics"]["test_other_wer_pct"] == 50.0
        assert r_libri["accuracy"] == 25.0

        # 2. FLEURS
        monkeypatch.setattr(
            "gbench.runners.eval_suites.fleurs_asr._load_fleurs_samples",
            lambda limit=None: (
                [
                    (
                        [{"role": "user", "content": [
                            part, {"type": "text", "text": "language code 'en_us'"}
                        ]}],
                        "hello world",
                        {"category": "en_us", "lang": "en_us", "sample_id": "e1",
                         "sample_key": "en_us:e1", "global_idx": 0},
                    ),
                    (
                        [{"role": "user", "content": [
                            part, {"type": "text", "text": "language code 'ja_jp'"}
                        ]}],
                        "こんにちは",
                        {"category": "ja_jp", "lang": "ja_jp", "sample_id": "j1",
                         "sample_key": "ja_jp:j1", "global_idx": 1},
                    ),
                ],
                {"en_us": 1, "ja_jp": 1},
            ),
        )
        r_fleurs = run_fleurs_asr("audio-model", url, concurrency=2, limit=2)
        assert r_fleurs["higher_is_better"] is False
        assert r_fleurs["headline_metrics"]["en_us_wer_pct"] == 0.0
        assert r_fleurs["headline_metrics"]["ja_jp_cer_pct"] == 0.0
        assert r_fleurs["accuracy"] == 0.0

        # 3. MMAU
        monkeypatch.setattr(
            "gbench.runners.eval_suites.mmau._load_mmau_samples",
            lambda limit=None: [
                (
                    [{"role": "user", "content": [
                        part, {"type": "text", "text": "Answer the multiple-choice question."}
                    ]}],
                    {"letter": "B", "answer": "dog", "choices": ["cat", "dog"]},
                    {"category": "sound", "task": "sound", "sample_id": "m1",
                     "sample_key": "m1", "global_idx": 0},
                )
            ],
        )
        r_mmau = run_mmau("audio-model", url, concurrency=1, limit=1)
        assert r_mmau["higher_is_better"] is True
        assert r_mmau["accuracy"] == 100.0
        assert r_mmau["headline_metrics"]["sound_accuracy_pct"] == 100.0

        # 4. Spoken-SQuAD
        monkeypatch.setattr(
            "gbench.runners.eval_suites.spoken_squad._load_spoken_squad_samples",
            lambda limit=None: [
                (
                    [{"role": "user", "content": [
                        part, {"type": "text", "text": "Question: Capital of France?"}
                    ]}],
                    ["Paris"],
                    {"category": "spoken_qa", "sample_id": "s1",
                     "sample_key": "s1", "global_idx": 0},
                )
            ],
        )
        r_sq = run_spoken_squad("audio-model", url, concurrency=1, limit=1)
        assert r_sq["higher_is_better"] is True
        assert r_sq["accuracy"] == 100.0
        assert r_sq["headline_metrics"]["exact_match_pct"] == 100.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_audio_loaders_sampling_sharding_and_fleurs_cmn(monkeypatch):
    """Exercise the real _load_*_samples paths (allocate_limit, apply_shard, stratified_sample, cmn_hans_cn)."""
    import sys
    import types
    from gbench.runners.eval_suites.audio_common import CER_LANGUAGES
    from gbench.runners.eval_suites.fleurs_asr import DEFAULT_FLEURS_LANGS, _load_fleurs_samples
    from gbench.runners.eval_suites.librispeech_asr import _load_librispeech_samples
    from gbench.runners.eval_suites.mmau import _load_mmau_samples
    from gbench.runners.eval_suites.spoken_squad import _load_spoken_squad_samples

    assert "cmn_hans_cn" in DEFAULT_FLEURS_LANGS
    assert "zh_cn" not in DEFAULT_FLEURS_LANGS
    assert "cmn_hans_cn" in CER_LANGUAGES

    wav_bytes = encode_waveform_to_wav_bytes(np.zeros(800, dtype=np.float32), 16000)
    fake_audio = {"bytes": wav_bytes, "path": None}

    class FakeDS(list):
        def __init__(self, rows, cols):
            super().__init__(rows)
            self.column_names = cols

        def cast_column(self, col, feat):
            return self

    def fake_load_dataset(dataset_id, files=None, split=None, *, revision):
        if dataset_id == "openslr/librispeech_asr":
            return FakeDS(
                [{"id": f"{files}_{i}", "text": f"sample text {i}", "audio": fake_audio} for i in range(4)],
                ["id", "text", "audio"],
            )
        if dataset_id == "google/fleurs":
            return FakeDS(
                [{"id": f"{files}_{i}", "raw_transcription": f"hello {i}", "audio": fake_audio} for i in range(3)],
                ["id", "raw_transcription", "audio"],
            )
        if dataset_id == "gamma-lab-umd/MMAU-test-mini":
            return FakeDS(
                [
                    {
                        "context": fake_audio,
                        "instruction": f"What is {i}?",
                        "choices": ["(A) A1", "(B) B2", "(C) A1"],
                        "answer": "(A) A1",
                        "other_attributes": json.dumps(
                            {"id": f"m_{i}", "task": ["sound", "music", "speech"][i % 3]}
                        ),
                    }
                    for i in range(6)
                ],
                ["context", "instruction", "choices", "answer", "other_attributes"],
            )
        if dataset_id == "AudioLLMs/spoken_squad_test":
            return FakeDS(
                [
                    {"id": f"s_{i}", "question": f"Q {i}?", "answers": {"text": ["Paris"]}, "audio": fake_audio}
                    for i in range(5)
                ],
                ["id", "question", "answers", "audio"],
            )
        raise AssertionError(f"Unexpected dataset: {dataset_id}")

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    fake_datasets.Audio = lambda decode=False: None
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    for suite in ("fleurs_asr", "librispeech_asr", "mmau"):
        monkeypatch.setattr(
            f"gbench.runners.eval_suites.{suite}.load_hub_parquet", fake_load_dataset
        )

    libri_samples, libri_plan = _load_librispeech_samples(limit=4)
    assert len(libri_samples) == 4
    assert libri_plan == {"test_clean": 2, "test_other": 2}

    fleurs_samples, fleurs_plan = _load_fleurs_samples(limit=10)
    assert len(fleurs_samples) == 10
    assert fleurs_plan["cmn_hans_cn"] == 1

    mmau_samples = _load_mmau_samples(limit=3)
    assert len(mmau_samples) == 3
    messages, gold, _ = mmau_samples[0]
    assert "Options:\nA. A1\nB. B2\nC. A1\n" in messages[0]["content"][1]["text"]
    assert gold == {"letter": "A", "answer": "A1", "choices": ["A1", "B2", "A1"]}
    # The right option is there twice, as in 16 of MMAU's questions.
    assert [score_mmau_response(letter, gold) for letter in "ABC"] == [True, False, True]

    sq_samples = _load_spoken_squad_samples(limit=3)
    assert len(sq_samples) == 3


def _install_fake_asr_datasets(monkeypatch, *, fleurs_counts=None, libri_counts=None):
    """Fake the downloads of the ASR suites and track every one."""
    import sys
    import types

    wav_bytes = _make_wav_bytes()
    fake_audio = {"bytes": wav_bytes, "path": "clip.wav"}
    loaded_calls = []

    class FakeDS:
        def __init__(self, rows):
            self._rows = rows

        def cast_column(self, _col, _feat):
            return self

        def __iter__(self):
            return iter(self._rows)

        def __len__(self):
            return len(self._rows)

    def fake_load_hub_parquet(dataset_id, files, *, revision):
        loaded_calls.append((dataset_id, files))
        if dataset_id == "google/fleurs":
            config_name = files.split("/")[1]
            n = (fleurs_counts or {}).get(config_name, 10)
            return FakeDS(
                [
                    {
                        "id": f"{config_name}_{i}",
                        "raw_transcription": f"hello {config_name} {i}",
                        "audio": fake_audio,
                    }
                    for i in range(n)
                ]
            )
        if dataset_id == "openslr/librispeech_asr":
            config_name = files.split("/")[0]
            n = (libri_counts or {}).get(config_name, 10)
            return FakeDS(
                [
                    {
                        "id": f"{config_name}_{i}",
                        "text": f"spoken {config_name} {i}",
                        "audio": fake_audio,
                    }
                    for i in range(n)
                ]
            )
        raise AssertionError(f"Unexpected dataset: {dataset_id}")

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Audio = lambda decode=False: None
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    for suite in ("fleurs_asr", "librispeech_asr"):
        monkeypatch.setattr(
            f"gbench.runners.eval_suites.{suite}.load_hub_parquet", fake_load_hub_parquet
        )
    return loaded_calls


@pytest.mark.parametrize("limit", [1, 5, 9])
def test_fleurs_limit_below_num_langs_respects_exact_cap_and_skips_zero_share_downloads(
    monkeypatch, limit
):
    from gbench.runners.eval_suites.fleurs_asr import DEFAULT_FLEURS_LANGS, _load_fleurs_samples

    monkeypatch.delenv("GBENCH_FLEURS_LANGS", raising=False)
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    loaded = _install_fake_asr_datasets(monkeypatch)

    samples, per_setting = _load_fleurs_samples(limit=limit)
    assert len(samples) == limit
    assert sum(per_setting.values()) == limit
    assert list(per_setting.keys()) == list(DEFAULT_FLEURS_LANGS)
    assert sum(1 for v in per_setting.values() if v == 0) == len(DEFAULT_FLEURS_LANGS) - limit
    # Two-phase lazy skip: zero-share languages are never downloaded.
    assert len(loaded) == limit


def test_librispeech_limit_1_respects_exact_cap_and_skips_zero_share_split(monkeypatch):
    from gbench.runners.eval_suites.librispeech_asr import _load_librispeech_samples

    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    loaded = _install_fake_asr_datasets(monkeypatch, libri_counts={"clean": 6, "other": 6})

    samples, per_setting = _load_librispeech_samples(limit=1)
    assert len(samples) == 1
    assert sum(per_setting.values()) == 1
    assert set(per_setting.keys()) == {"test_clean", "test_other"}
    assert sum(1 for v in per_setting.values() if v == 0) == 1
    assert len(loaded) == 1


@pytest.mark.parametrize("limit", [None, 0])
def test_fleurs_and_librispeech_limit_zero_and_none_return_full_set(monkeypatch, limit):
    from gbench.runners.eval_suites.fleurs_asr import _load_fleurs_samples
    from gbench.runners.eval_suites.librispeech_asr import _load_librispeech_samples

    monkeypatch.setenv("GBENCH_FLEURS_LANGS", "en_us,ja_jp,en_us")
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    _install_fake_asr_datasets(
        monkeypatch,
        fleurs_counts={"en_us": 4, "ja_jp": 3},
        libri_counts={"clean": 5, "other": 4},
    )

    f_samples, f_plan = _load_fleurs_samples(limit=limit)
    assert len(f_samples) == 7
    assert f_plan == {"en_us": 4, "ja_jp": 3}

    l_samples, l_plan = _load_librispeech_samples(limit=limit)
    assert len(l_samples) == 9
    assert l_plan == {"test_clean": 5, "test_other": 4}


def test_fleurs_shard_before_allocate_redistributes_uneven_shard_shortfall(monkeypatch):
    from gbench.runners.eval_suites.fleurs_asr import DEFAULT_FLEURS_LANGS, _load_fleurs_samples

    monkeypatch.delenv("GBENCH_FLEURS_LANGS", raising=False)
    monkeypatch.setenv("GBENCH_SHARD", "2/2")
    # Shard 2/2 leaves 5 rows each in en_us and ja_jp, and 0 rows in all other 8 languages.
    counts = {lang: 1 for lang in DEFAULT_FLEURS_LANGS}
    counts["en_us"] = 10
    counts["ja_jp"] = 10
    _install_fake_asr_datasets(monkeypatch, fleurs_counts=counts)

    samples, per_setting = _load_fleurs_samples(limit=5)
    assert len(samples) == 5
    assert sum(per_setting.values()) == 5
    assert per_setting["en_us"] + per_setting["ja_jp"] == 5
    for lang in DEFAULT_FLEURS_LANGS:
        if lang not in ("en_us", "ja_jp"):
            assert per_setting[lang] == 0


def test_fleurs_shards_are_disjoint_and_cover_full_set(monkeypatch):
    from gbench.runners.eval_suites.fleurs_asr import _load_fleurs_samples

    monkeypatch.setenv("GBENCH_FLEURS_LANGS", "en_us,fr_fr")
    _install_fake_asr_datasets(monkeypatch, fleurs_counts={"en_us": 7, "fr_fr": 6})

    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    full, _ = _load_fleurs_samples(limit=None)
    monkeypatch.setenv("GBENCH_SHARD", "1/2")
    s1, _ = _load_fleurs_samples(limit=None)
    monkeypatch.setenv("GBENCH_SHARD", "2/2")
    s2, _ = _load_fleurs_samples(limit=None)

    keys_full = {m["sample_key"] for _, _, m in full}
    keys_1 = {m["sample_key"] for _, _, m in s1}
    keys_2 = {m["sample_key"] for _, _, m in s2}
    assert keys_1.isdisjoint(keys_2)
    assert keys_1 | keys_2 == keys_full


def test_audio_eval_limit_plan_honors_attempt_count(monkeypatch):
    from gbench.runners.eval_suites import base as eval_base
    from gbench.runners.eval_suites import fleurs_asr, librispeech_asr

    monkeypatch.setenv("GBENCH_FLEURS_LANGS", "en_us,ja_jp")
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    _install_fake_asr_datasets(
        monkeypatch,
        fleurs_counts={"en_us": 4, "ja_jp": 4},
        libri_counts={"clean": 4, "other": 4},
    )
    monkeypatch.setattr(fleurs_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(librispeech_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(
        fleurs_asr,
        "run_eval_suite",
        lambda **kw: {"status": "success", "sample_traces": []},
    )
    monkeypatch.setattr(
        librispeech_asr,
        "run_eval_suite",
        lambda **kw: {"status": "success", "sample_traces": []},
    )

    eval_base.set_run_knobs(attempt_count=3)
    try:
        f_res = fleurs_asr.run_fleurs_asr(
            "m", "http://127.0.0.1:8000/v1", limit=1, enable_thinking=False
        )
        l_res = librispeech_asr.run_librispeech_asr(
            "m", "http://127.0.0.1:8000/v1", limit=1, enable_thinking=False
        )
    finally:
        eval_base.set_run_knobs(attempt_count=None)

    assert f_res["eval_limit_plan"]["attempts_per_sample"] == 3
    assert f_res["eval_limit_plan"]["samples"] == 1
    assert l_res["eval_limit_plan"]["attempts_per_sample"] == 3
    assert l_res["eval_limit_plan"]["samples"] == 1


def test_fleurs_empty_shard_reaches_run_eval_suite_not_infra_required(monkeypatch):
    from gbench.runners.eval_suites import fleurs_asr

    monkeypatch.setenv("GBENCH_FLEURS_LANGS", "en_us")
    monkeypatch.setenv("GBENCH_SHARD", "3/3")
    _install_fake_asr_datasets(monkeypatch, fleurs_counts={"en_us": 1})
    monkeypatch.setattr(fleurs_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))

    called = {}

    def fake_run_eval_suite(**kw):
        called["n"] = len(kw["samples"])
        return {"status": "success", "empty_shard": True, "sample_traces": []}

    monkeypatch.setattr(fleurs_asr, "run_eval_suite", fake_run_eval_suite)
    res = fleurs_asr.run_fleurs_asr("m", "http://127.0.0.1:8000/v1")
    assert called["n"] == 0
    assert res["status"] == "success"
    assert res.get("empty_shard") is True


def test_spoken_squad_sends_whole_passages_and_encodes_each_once(monkeypatch, tmp_path):
    import sys
    import types

    from gbench.runners.eval_suites.spoken_squad import _load_spoken_squad_samples

    class FakeDS(list):
        column_names = ["context", "instruction", "answer"]

        def cast_column(self, _col, _feat):
            return self

    clips = [{"bytes": _make_wav_bytes(duration_s=s), "path": None} for s in (75.0, 75.0, 1.0)]
    on_disk = tmp_path / "clip.wav"
    on_disk.write_bytes(_make_wav_bytes(duration_s=2.0))
    clips.append({"bytes": None, "path": str(on_disk)})
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = lambda dataset_id, split=None, revision=None: FakeDS(
        {"context": clip, "instruction": f"Q {i}?", "answer": "Paris"}
        for i, clip in enumerate(clips)
    )
    fake_datasets.Audio = lambda decode=False: None
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.delenv("GBENCH_AUDIO_MAX_DURATION_S", raising=False)
    monkeypatch.delenv("GBENCH_SHARD", raising=False)

    def load():
        parts = [messages[0]["content"][0] for messages, _, _ in _load_spoken_squad_samples()]
        seconds = []
        for part in parts:
            with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"])), "rb") as wf:
                seconds.append(wf.getnframes() / wf.getframerate())
        return parts, seconds

    parts, seconds = load()
    assert seconds == [75.0, 75.0, 1.0, 2.0]
    # Two questions about the same passage share one encoded clip.
    assert parts[0] is parts[1]

    monkeypatch.setenv("GBENCH_AUDIO_MAX_DURATION_S", "30")
    assert load()[1] == [30.0, 30.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "suite, loader, returns_plan",
    [
        ("fleurs_asr", "_load_fleurs_samples", True),
        ("librispeech_asr", "_load_librispeech_samples", True),
        ("mmau", "_load_mmau_samples", False),
        ("spoken_squad", "_load_spoken_squad_samples", False),
    ],
)
def test_audio_cap_marks_every_audio_suite_not_comparable(monkeypatch, suite, loader, returns_plan):
    module = importlib.import_module(f"gbench.runners.eval_suites.{suite}")
    samples = [([], "", {})]
    loaded = (samples, {"all": 1}) if returns_plan else samples
    monkeypatch.setattr(module, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(module, loader, lambda limit=None: loaded)
    monkeypatch.setattr(
        module, "run_eval_suite", lambda **kw: {"status": "success", "sample_traces": []}
    )

    def reason():
        res = getattr(module, f"run_{suite}")("m", "http://127.0.0.1:8000/v1")
        return res["leaderboard_comparable"], res.get("leaderboard_comparable_reason") or ""

    monkeypatch.delenv("GBENCH_AUDIO_MAX_DURATION_S", raising=False)
    assert "audio clips capped" not in reason()[1]
    monkeypatch.setenv("GBENCH_AUDIO_MAX_DURATION_S", "30")
    comparable, why = reason()
    assert comparable is False
    assert "audio clips capped at 30 s (GBENCH_AUDIO_MAX_DURATION_S)" in why
