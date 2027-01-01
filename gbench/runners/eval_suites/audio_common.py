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

"""Shared audio encoding, live capability probing, and speech scoring helpers.

Audio suites load Hugging Face datasets with `Audio(decode=False)` so raw audio
bytes are handled directly without requiring `torchcodec`. WAV payloads are
decoded with Python's stdlib `wave` + `numpy`; FLAC/OGG/MP3 payloads use
`soundfile` when installed and fail closed with an actionable install error
otherwise.
"""

from __future__ import annotations

import base64
import io
import logging
import math
import os
import re
import string
import unicodedata
import wave
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import requests

from .base import add_comparability_reason, endpoint_auth_headers

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000

#: Languages scored with character error rate (CER) rather than space-delimited WER.
CER_LANGUAGES = frozenset({
    "cmn_hans_cn",
    "yue_hant_hk",
    "zh_cn",
    "zh_tw",
    "ja_jp",
    "ko_kr",
    "th_th",
    "lo_la",
})

_APOSTROPHE_TRANSLATION = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u02bc": "'",
})
_EDGE_APOS_RE = re.compile(r"(^|\s)'+|'+($|\s)")
_WS_RE = re.compile(r"\s+")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


class AudioPrerequisiteError(RuntimeError):
    """Raised when an audio codec or endpoint capability prerequisite is missing."""


def _max_duration_s() -> Optional[float]:
    """GBENCH_AUDIO_MAX_DURATION_S, or None (send clips whole) when it is not set."""
    raw = os.environ.get("GBENCH_AUDIO_MAX_DURATION_S", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return None


def flag_audio_cap(result: Dict[str, Any]) -> None:
    """Mark a run with GBENCH_AUDIO_MAX_DURATION_S set as not leaderboard-comparable."""
    cap_s = _max_duration_s()
    if cap_s is not None:
        add_comparability_reason(
            result, f"audio clips capped at {cap_s:g} s (GBENCH_AUDIO_MAX_DURATION_S)"
        )


def _decode_wav_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode uncompressed PCM WAV bytes using stdlib `wave`."""
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        pcm = wf.readframes(n_frames)

    if sampwidth == 1:
        samples = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_u8.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = raw_u8
        vals = padded.view(np.int32).reshape(-1) >> 8
        samples = vals.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        samples = np.frombuffer(pcm, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples, int(sample_rate)


def _decode_audio_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode raw audio bytes (WAV via stdlib; FLAC/OGG/MP3 via optional soundfile)."""
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            return _decode_wav_bytes(raw_bytes)
        except Exception:  # noqa: BLE001
            # Fall through to soundfile for non-PCM WAV variants (e.g. IEEE float WAV).
            pass
    try:
        import soundfile as sf
    except ImportError as exc:
        raise AudioPrerequisiteError(
            "Decoding non-PCM/FLAC audio requires `soundfile` (`pip install soundfile`)."
        ) from exc
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, int(sr)


def _resample(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample a 1-D float32 waveform to `dst_sr` with a polyphase low-pass filter.

    Without the filter, sound above half of `dst_sr` would fold back into the band as noise.
    """
    if src_sr == dst_sr or samples.size == 0:
        return samples
    try:
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise AudioPrerequisiteError(
            "Resampling audio requires `scipy` (`pip install scipy`)."
        ) from exc
    common = math.gcd(src_sr, dst_sr)
    return resample_poly(samples, dst_sr // common, src_sr // common).astype(np.float32)


def encode_waveform_to_wav_bytes(
    samples: np.ndarray,
    sample_rate: int,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    max_duration_s: Optional[float] = None,
) -> bytes:
    """Normalize mono 16 kHz 16-bit PCM WAV bytes from a float32 waveform."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sample_rate != target_sr:
        arr = _resample(arr, sample_rate, target_sr)
    cap_s = _max_duration_s() if max_duration_s is None else max_duration_s
    if cap_s and arr.size > cap_s * target_sr:
        arr = arr[: int(cap_s * target_sr)]
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def encode_audio_to_wav_b64(
    audio_item: Any,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    max_duration_s: Optional[float] = None,
) -> str:
    """Convert an HF audio dict, raw bytes, path, or waveform to base64 16 kHz WAV."""
    if isinstance(audio_item, dict):
        if "array" in audio_item and "sampling_rate" in audio_item:
            wav_bytes = encode_waveform_to_wav_bytes(
                np.asarray(audio_item["array"], dtype=np.float32),
                int(audio_item["sampling_rate"]),
                target_sr=target_sr,
                max_duration_s=max_duration_s,
            )
            return base64.b64encode(wav_bytes).decode("ascii")
        raw_bytes = audio_item.get("bytes")
        if raw_bytes is None and audio_item.get("path"):
            raw_bytes = Path(audio_item["path"]).read_bytes()
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise ValueError("Audio dict missing both 'bytes' and readable 'path'.")
        samples, sr = _decode_audio_bytes(bytes(raw_bytes))
    elif isinstance(audio_item, (bytes, bytearray)):
        samples, sr = _decode_audio_bytes(bytes(audio_item))
    elif isinstance(audio_item, (str, Path)):
        samples, sr = _decode_audio_bytes(Path(audio_item).read_bytes())
    else:
        raise TypeError(f"Unsupported audio input type: {type(audio_item).__name__}")

    wav_bytes = encode_waveform_to_wav_bytes(
        samples, sr, target_sr=target_sr, max_duration_s=max_duration_s
    )
    return base64.b64encode(wav_bytes).decode("ascii")


def audio_input_part(
    audio_item: Any,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    max_duration_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Build an OpenAI/vLLM `input_audio` content part from an audio item."""
    b64 = encode_audio_to_wav_b64(
        audio_item, target_sr=target_sr, max_duration_s=max_duration_s
    )
    return {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}


def make_silent_wav_b64(duration_s: float = 0.1, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
    """Create a short silent 16 kHz mono WAV clip encoded as base64."""
    n_samples = max(1, int(round(duration_s * sample_rate)))
    wav_bytes = encode_waveform_to_wav_bytes(
        np.zeros(n_samples, dtype=np.float32),
        sample_rate,
        target_sr=sample_rate,
        max_duration_s=duration_s + 1.0,
    )
    return base64.b64encode(wav_bytes).decode("ascii")


def make_silent_mp3_b64() -> str:
    """Create a 0.12 s silent 48 kHz mono MP3 clip encoded as base64."""
    # 5 MPEG-1 Layer III frames of 32 kbit/s: a header, then zeros (no audio data).
    return base64.b64encode((b"\xff\xfb\x14\xc0" + bytes(92)) * 5).decode("ascii")


def probe_audio_capability(
    base_url: str,
    model_name: str,
    timeout_s: float = 15.0,
    audio_format: str = "wav",
) -> Tuple[bool, str]:
    """Send a 0.1 s silent probe to verify endpoint `input_audio` support.

    `audio_format` is what the suite sends, "wav" or "mp3": an endpoint may take
    only one of them. Returns (supported, error_reason). Text-only and vision-only
    endpoints fail closed so audio suites report `infra_required` instead of
    scoring 0%.
    """
    clip = make_silent_mp3_b64() if audio_format == "mp3" else make_silent_wav_b64(0.1)
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json", **endpoint_auth_headers()}

    payload = dict(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Reply OK."},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": clip, "format": audio_format},
                    },
                ],
            }
        ],
        # One-token probe with explicit temperature so smoke.is_probe()
        # recognizes and skips it in both --no-thinking and --thinking modes.
        max_tokens=1,
        temperature=0.0,
    )
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout_s)
    except Exception as exc:  # noqa: BLE001
        return False, f"Audio capability probe connection failed: {exc}"

    if resp.status_code != 200:
        detail = (resp.text or "").strip().replace("\n", " ")[:240]
        return (
            False,
            f"Endpoint rejected {audio_format} input_audio probe (HTTP {resp.status_code}): {detail}",
        )
    try:
        body = resp.json()
        if not isinstance(body, dict) or not body.get("choices"):
            return False, "Audio capability probe returned no choices."
    except Exception as exc:  # noqa: BLE001
        return False, f"Audio capability probe returned invalid JSON: {exc}"
    return True, ""


def audio_infra_required_result(
    suite_name: str,
    pillar: str,
    reason: str,
    *,
    higher_is_better: bool = True,
    metric: str = "accuracy",
) -> Dict[str, Any]:
    """Return a standardized fail-closed `infra_required` record for an audio suite."""
    return {
        "eval_name": suite_name,
        "pillar": pillar,
        "status": "infra_required",
        "failed": True,
        "error": reason,
        "accuracy": None,
        "higher_is_better": higher_is_better,
        "metric": metric,
        "total": 0,
        "correct": 0,
    }


def _strip_asr_punctuation(text: str) -> str:
    """Replace punctuation/symbols (except `'`) with spaces while preserving combining marks."""
    out = []
    for ch in text:
        if ch == "'" or ch.isspace():
            out.append(ch)
            continue
        if unicodedata.category(ch)[0] in ("L", "M", "N"):
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def normalize_asr_text(text: str, *, char_level: bool = False) -> str:
    """Normalize ASR reference or hypothesis text for WER/CER scoring."""
    s = unicodedata.normalize("NFKC", str(text or "")).translate(_APOSTROPHE_TRANSLATION).lower()
    s = _strip_asr_punctuation(s)
    s = _EDGE_APOS_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    if char_level:
        return s.replace(" ", "")
    return s


@lru_cache(maxsize=1)
def _whisper_english_normalizer() -> Callable[[str], str]:
    from gbench.third_party._whisper_vendor import EnglishTextNormalizer
    return EnglishTextNormalizer()


def normalize_english_text(text: str) -> str:
    """Normalize English text for WER with Whisper's normalizer.

    It reads "Mr." like "MISTER" and "1862" like "EIGHTEEN SIXTY TWO", and
    levels contractions and British and American spellings.
    """
    # The normalizer knows contractions by the straight apostrophe only.
    text = " ".join(str(text or "").replace("\u2019", "'").split())
    # A reply that never ends can take it minutes ("(((((..."), and it raises
    # on a number of more than 4,300 digits. LibriSpeech's longest reference
    # has 618 characters.
    if len(text) <= 5_000:
        try:
            return _whisper_english_normalizer()(text).strip()
        except (AssertionError, ValueError):
            pass
    return normalize_asr_text(text)


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute Levenshtein edit distance in O(min(len(ref), len(hyp))) space."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def corpus_wer_pct(
    refs: Sequence[str],
    hyps: Sequence[str],
    normalize: Callable[[str], str] = normalize_asr_text,
) -> float:
    """Compute micro-averaged corpus Word Error Rate (%) over (ref, hyp) pairs."""
    total_edits = 0
    total_words = 0
    for ref, hyp in zip(refs, hyps):
        r_words = normalize(ref).split()
        h_words = normalize(hyp).split()
        total_edits += edit_distance(r_words, h_words)
        total_words += len(r_words)
    if total_words == 0:
        return 0.0
    return round(100.0 * total_edits / total_words, 4)


def corpus_cer_pct(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Compute micro-averaged corpus Character Error Rate (%) over (ref, hyp) pairs."""
    total_edits = 0
    total_chars = 0
    for ref, hyp in zip(refs, hyps):
        r_chars = list(normalize_asr_text(ref, char_level=True))
        h_chars = list(normalize_asr_text(hyp, char_level=True))
        total_edits += edit_distance(r_chars, h_chars)
        total_chars += len(r_chars)
    if total_chars == 0:
        return 0.0
    return round(100.0 * total_edits / total_chars, 4)


def normalize_squad_answer(text: str) -> str:
    """Standard SQuAD answer normalization (lowercase, strip punct/articles/ws)."""
    s = str(text or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = _ARTICLES_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def squad_exact_match(prediction: str, gold_answers: Sequence[str]) -> float:
    """Return 1.0 if normalized prediction matches any gold answer, else 0.0."""
    pred = normalize_squad_answer(prediction)
    return 1.0 if any(pred == normalize_squad_answer(g) for g in gold_answers) else 0.0


def squad_token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """Compute max SQuAD token-level F1 in [0.0, 1.0] across gold answers."""
    pred_tokens = normalize_squad_answer(prediction).split()
    best = 0.0
    for gold in gold_answers:
        gold_tokens = normalize_squad_answer(gold).split()
        if not pred_tokens and not gold_tokens:
            best = max(best, 1.0)
            continue
        if not pred_tokens or not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        best = max(best, 2.0 * precision * recall / (precision + recall))
    return best
