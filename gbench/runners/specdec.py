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

"""Native speculative decoding and MTP benchmark runner.

Measures decode throughput, latency percentiles (TTFT, TPOT, end-to-end),
and vLLM Prometheus speculative-decoding acceptance metrics (mean acceptance
length tau, draft acceptance rate, and per-position acceptance decay) against
either a managed vLLM server or an existing remote OpenAI-compatible endpoint.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import random
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import aiohttp
import numpy as np
import requests

from ..analysis.perf_method import (
    counter_delta,
    methodology_record,
    parse_metrics,
    per_token_tpot_ms,
    specdec_metrics_from_deltas,
)
from ..core.config import (
    NO_REASONING_PARSER,
    BenchmarkConfig,
    cuda_visible_devices_env,
    normalize_endpoint,
    resolve_server_port,
    server_startup_timeout,
    tokenizer_trust_remote_code,
)
from ..core.models import ModelConfig
from ..utils import endpoint as _endpoint
from ..utils import process_groups as _process_groups
from ..utils.dependency_checks import VLLM_BIN_ENV, vllm_cli
from ..utils.log_manager import write_redacted_json
from . import sse

logger = logging.getLogger(__name__)

SPECDEC_ALGORITHMS = ("mtp", "eagle", "eagle3", "dflash", "dspark", "ngram", "draft_model")
SPECDEC_DATASETS = ("mtbench", "speed", "random")
SPECDEC_SPEED_SPLITS = (
    "qualitative",
    "throughput_1k",
    "throughput_2k",
    "throughput_8k",
    "throughput_16k",
    "throughput_32k",
)

_DRAFT_MODEL_REQUIRED_ALGS = frozenset({"eagle", "eagle3", "dflash", "dspark", "draft_model"})

_SYNTHETIC_VOCAB = (
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
    "xray", "yankee", "zulu", "matrix", "vector", "tensor", "kernel", "cache",
    "stream", "buffer", "packet", "signal", "router", "worker", "thread",
    "socket", "parser", "schema", "record", "metric", "sample", "window",
    "branch", "commit", "module", "target", "driver", "client", "server",
)


@dataclass
class SpecDecPromptItem:
    """One single-turn or multi-turn conversation item for specdec benchmarking."""

    item_id: str
    category: str
    turns: List[str]


def build_vllm_speculative_config(
    algorithm: Optional[str],
    draft_model: Optional[str] = None,
    draft_length: int = 3,
    ngram_prompt_lookup_max: int = 4,
) -> Optional[Dict[str, Any]]:
    """Build the JSON payload for vLLM's `--speculative-config` flag.

    Returns None when `algorithm` is None (baseline non-speculative run).
    Raises ValueError for invalid algorithm names, draft lengths, or missing
    draft models.
    """
    if algorithm is None:
        return None
    alg = algorithm.strip().lower()
    if alg not in SPECDEC_ALGORITHMS:
        raise ValueError(
            f"Unsupported --specdec-algorithm {algorithm!r}; "
            f"choose from {', '.join(SPECDEC_ALGORITHMS)}"
        )
    if draft_length < 1:
        raise ValueError(f"--draft-length must be >= 1, got {draft_length}")
    if alg in _DRAFT_MODEL_REQUIRED_ALGS and not (draft_model and draft_model.strip()):
        raise ValueError(
            f"--draft-model is required when --specdec-algorithm={alg}"
        )

    cfg: Dict[str, Any] = {
        "method": alg,
        "num_speculative_tokens": int(draft_length),
    }
    if alg == "ngram":
        cfg["prompt_lookup_max"] = max(1, int(ngram_prompt_lookup_max))
    elif draft_model and draft_model.strip():
        cfg["model"] = draft_model.strip()
    return cfg


def resolve_specdec_algorithm_from_vllm(
    target_model: str,
    draft_model: str,
    draft_length: int = 1,
    tensor_parallel_size: int = 1,
    trust_remote_code: bool = False,
) -> str:
    """Resolve the speculative decoding method for a draft checkpoint using vLLM.

    Instantiates vLLM's ``SpeculativeConfig`` with ``method=None`` so vLLM runs
    its own checkpoint detector. If vLLM falls back to generic ``draft_model``
    (or returns no method), raises ``ValueError`` so the run cancels before
    launching a server instead of silently running an unintended fallback.
    """
    try:
        from vllm.config.model import ModelConfig as VllmModelConfig
        from vllm.config.parallel import ParallelConfig as VllmParallelConfig
        from vllm.config.speculative import SpeculativeConfig as VllmSpeculativeConfig
    except Exception as exc:
        raise ValueError(
            "Cannot auto-detect --specdec-algorithm from --draft-model because "
            f"vLLM config classes could not be imported ({exc}). Pass "
            "--specdec-algorithm explicitly."
        ) from exc

    target_mc = VllmModelConfig(
        model=target_model,
        trust_remote_code=bool(trust_remote_code),
    )
    target_pc = VllmParallelConfig(
        tensor_parallel_size=max(1, int(tensor_parallel_size)),
    )
    spec_cfg = VllmSpeculativeConfig(
        target_model_config=target_mc,
        target_parallel_config=target_pc,
        model=draft_model.strip(),
        num_speculative_tokens=max(1, int(draft_length)),
    )
    detected = getattr(spec_cfg, "method", None)
    detected_str = str(detected).strip().lower() if detected else ""
    if not detected_str or detected_str == "draft_model":
        raise ValueError(
            f"vLLM did not match draft model {draft_model!r} to a specialized "
            f"speculator (such as mtp, eagle, eagle3, dflash, or dspark); "
            f"resolved fallback was {detected!r}. Cancelling run to avoid a "
            "silent fallback. Pass --specdec-algorithm draft_model explicitly "
            "if you intend standalone draft-model speculative decoding, or "
            "pass the explicit --specdec-algorithm."
        )
    return detected_str


def _metrics_url_from_base(base_url: str) -> str:
    """Derive the Prometheus `/metrics` URL from an OpenAI `/v1` base URL."""
    parsed = urlparse(base_url.rstrip("/"))
    scheme = parsed.scheme or "http"
    return f"{scheme}://{parsed.netloc}/metrics"


def scrape_vllm_metrics(base_url: str, timeout_s: float = 5.0) -> Optional[Dict[str, Any]]:
    """Scrape and parse vLLM Prometheus `/metrics`, or return None if unavailable."""
    url = _metrics_url_from_base(base_url)
    try:
        resp = requests.get(url, timeout=timeout_s)
        if resp.status_code != 200:
            logger.debug("Metrics scrape %s returned HTTP %s", url, resp.status_code)
            return None
        return parse_metrics(resp.text)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Metrics scrape %s failed: %s", url, exc)
        return None


def _extract_turns(row: Dict[str, Any]) -> List[str]:
    """Normalize prompt/turns fields from mtbench or SPEED-Bench records."""
    raw = row.get("turns")
    if raw is None:
        raw = row.get("prompt")
    if isinstance(raw, str):
        turns = [raw]
    elif isinstance(raw, (list, tuple)):
        turns = [str(t) for t in raw if t is not None and str(t).strip()]
    else:
        turns = []
    for t in turns:
        if "TURNS_PLACEHOLDER" in t:
            raise RuntimeError(
                "Dataset row contains unresolved 'TURNS_PLACEHOLDER'. "
                "Prepare the SPEED-Bench split locally first or pass "
                "--specdec-dataset-path pointing to the prepared directory."
            )
    return turns


def load_specdec_dataset(
    dataset: str = "mtbench",
    *,
    dataset_path: Optional[str] = None,
    speed_split: str = "qualitative",
    random_isl: int = 1024,
    limit: Optional[int] = None,
    seed: int = 42,
) -> List[SpecDecPromptItem]:
    """Load prompt items for `mtbench`, `speed`, or `random` workloads."""
    ds_name = (dataset or "mtbench").strip().lower()
    if ds_name not in SPECDEC_DATASETS:
        raise ValueError(
            f"Unsupported --specdec-dataset {dataset!r}; "
            f"choose from {', '.join(SPECDEC_DATASETS)}"
        )

    if ds_name == "random":
        count = limit if limit is not None and limit > 0 else 40
        rng = random.Random(seed)
        # Approximate ~1 word per 1.3 tokens; keep prompts unique to avoid prefix-cache hits.
        word_count = max(16, int(random_isl * 0.75))
        items: List[SpecDecPromptItem] = []
        for idx in range(count):
            words = [rng.choice(_SYNTHETIC_VOCAB) for _ in range(word_count)]
            prompt = (
                f"Request {idx} (seed {seed}): summarize the sequence below in detail "
                f"and continue the pattern.\n" + " ".join(words)
            )
            items.append(
                SpecDecPromptItem(
                    item_id=f"random_{idx}",
                    category=f"random_isl_{random_isl}",
                    turns=[prompt],
                )
            )
        return items

    if ds_name == "speed":
        if speed_split not in SPECDEC_SPEED_SPLITS:
            raise ValueError(
                f"Unsupported --specdec-speed-split {speed_split!r}; "
                f"choose from {', '.join(SPECDEC_SPEED_SPLITS)}"
            )
        rows = _load_speed_rows(dataset_path=dataset_path, speed_split=speed_split)
    else:
        rows = _load_mtbench_rows(dataset_path=dataset_path)

    items = []
    for idx, row in enumerate(rows):
        turns = _extract_turns(row)
        if not turns:
            continue
        item_id = str(
            row.get("question_id")
            or row.get("prompt_id")
            or row.get("id")
            or f"{ds_name}_{idx}"
        )
        category = str(row.get("category") or ds_name)
        items.append(SpecDecPromptItem(item_id=item_id, category=category, turns=turns))
        if limit is not None and len(items) >= limit:
            break

    if not items:
        raise RuntimeError(f"SpecDec dataset '{ds_name}' yielded 0 usable prompt items.")
    return items


def _read_local_records(path: Path) -> List[Dict[str, Any]]:
    """Load records from a local parquet, jsonl, or directory containing them."""
    if path.is_dir():
        candidates = sorted(path.glob("*.parquet")) + sorted(path.glob("*.jsonl"))
        if not candidates:
            raise FileNotFoundError(
                f"No .parquet or .jsonl files found under {path}"
            )
        records: List[Dict[str, Any]] = []
        for fp in candidates:
            records.extend(_read_local_records(fp))
        return records

    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        return table.to_pylist()
    if path.suffix in {".jsonl", ".json"}:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        if path.suffix == ".json" and text.startswith("["):
            data = json.loads(text)
            return list(data) if isinstance(data, list) else []
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    raise ValueError(f"Unsupported local dataset file format: {path}")


def _load_mtbench_rows(dataset_path: Optional[str] = None) -> List[Dict[str, Any]]:
    if dataset_path:
        return _read_local_records(Path(dataset_path))
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
    return [dict(row) for row in ds]


def _load_speed_rows(
    *,
    dataset_path: Optional[str] = None,
    speed_split: str = "qualitative",
) -> List[Dict[str, Any]]:
    if dataset_path:
        base = Path(dataset_path)
        split_dir = base / speed_split
        target = split_dir if split_dir.exists() else base
        return _read_local_records(target)
    from datasets import load_dataset

    ds = load_dataset("nvidia/SPEED-Bench", speed_split, split="test")
    return [dict(row) for row in ds]


def _percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=float), p)), 3)


async def _run_streaming_turn(
    session: aiohttp.ClientSession,
    endpoint_url: str,
    model_id: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    headers: Dict[str, str],
    thinking: bool = False,
    cache_salt: Optional[str] = None,
) -> Dict[str, Any]:
    """Send one streaming chat completion request and measure TTFT, TPOT, and tokens."""
    from .eval_suites.base import effective_chat_template_kwargs

    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": effective_chat_template_kwargs(None, bool(thinking)),
    }
    if cache_salt:
        payload["cache_salt"] = cache_salt
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunks_text: List[str] = []
    content_chunks = 0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    async with session.post(endpoint_url, json=payload, headers=headers) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"HTTP {resp.status} from {endpoint_url}: {body[:300]}")

        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            failure = sse.stream_failure(obj)
            if failure:
                # Raised like an HTTP error, so the failed turn is surfaced and its partial
                # text never enters the conversation's history.
                raise RuntimeError(
                    f"Stream from {endpoint_url} reported a failed generation ({failure})")

            usage = obj.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])

            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content_piece = delta.get("content") or ""
                reasoning_piece = (
                    delta.get("reasoning")
                    or delta.get("reasoning_content")
                    or ""
                )
                if content_piece or reasoning_piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    if content_piece:
                        chunks_text.append(content_piece)
                    content_chunks += 1

    t_end = time.perf_counter()
    e2e_ms = (t_end - t_start) * 1000.0
    ttft_ms = (t_first - t_start) * 1000.0 if t_first is not None else e2e_ms
    if completion_tokens is None:
        completion_tokens = content_chunks
    tpot_ms = per_token_tpot_ms(e2e_ms, ttft_ms, completion_tokens)
    return {
        "reply": "".join(chunks_text),
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "tpot_ms": tpot_ms,
        "prompt_tokens": prompt_tokens or 0,
        "output_tokens": int(completion_tokens or 0),
    }


async def _run_conversation(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    endpoint_url: str,
    model_id: str,
    item: SpecDecPromptItem,
    max_tokens: int,
    temperature: float,
    headers: Dict[str, str],
    thinking: bool = False,
    cache_salt: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Run all turns of one conversation sequentially under a concurrency semaphore."""
    async with semaphore:
        messages: List[Dict[str, str]] = []
        turn_records: List[Dict[str, Any]] = []
        for turn_text in item.turns:
            messages.append({"role": "user", "content": turn_text})
            rec = await _run_streaming_turn(
                session=session,
                endpoint_url=endpoint_url,
                model_id=model_id,
                messages=list(messages),
                max_tokens=max_tokens,
                temperature=temperature,
                headers=headers,
                thinking=thinking,
                cache_salt=cache_salt,
            )
            messages.append({"role": "assistant", "content": rec["reply"]})
            rec["item_id"] = item.item_id
            rec["category"] = item.category
            turn_records.append(rec)
        return item.category, turn_records


def _aggregate_turn_records(
    records: Sequence[Dict[str, Any]],
    wall_time_s: float,
) -> Dict[str, Any]:
    """Aggregate turn-level timing and token statistics."""
    ttfts = [r["ttft_ms"] for r in records if r.get("ttft_ms") is not None]
    tpots = [r["tpot_ms"] for r in records if r.get("tpot_ms") is not None]
    e2es = [r["e2e_ms"] for r in records if r.get("e2e_ms") is not None]
    total_out = sum(int(r.get("output_tokens") or 0) for r in records)
    total_in = sum(int(r.get("prompt_tokens") or 0) for r in records)
    output_tok_s = round(total_out / wall_time_s, 3) if wall_time_s > 0 else 0.0
    return {
        "num_turns": len(records),
        "total_prompt_tokens": total_in,
        "total_output_tokens": total_out,
        "wall_time_s": round(wall_time_s, 3),
        "output_tok_s": output_tok_s,
        "ttft_p50_ms": _percentile(ttfts, 50),
        "ttft_p95_ms": _percentile(ttfts, 95),
        "tpot_p50_ms": _percentile(tpots, 50),
        "tpot_p95_ms": _percentile(tpots, 95),
        "e2e_p50_ms": _percentile(e2es, 50),
        "e2e_p95_ms": _percentile(e2es, 95),
    }


def compute_specdec_speedup(
    baseline_overall: Dict[str, Any],
    specdec_overall: Dict[str, Any],
) -> Dict[str, Optional[float]]:
    """Compute paired speedup ratios comparing specdec against an autoregressive baseline."""
    def _ratio(num: Any, den: Any) -> Optional[float]:
        if isinstance(num, (int, float)) and isinstance(den, (int, float)) and den > 0:
            return round(float(num) / float(den), 4)
        return None

    return {
        "output_tok_s_speedup": _ratio(
            specdec_overall.get("output_tok_s"), baseline_overall.get("output_tok_s")
        ),
        "tpot_p50_speedup": _ratio(
            baseline_overall.get("tpot_p50_ms"), specdec_overall.get("tpot_p50_ms")
        ),
        "e2e_p50_speedup": _ratio(
            baseline_overall.get("e2e_p50_ms"), specdec_overall.get("e2e_p50_ms")
        ),
        "ttft_p50_ratio": _ratio(
            specdec_overall.get("ttft_p50_ms"), baseline_overall.get("ttft_p50_ms")
        ),
    }


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_VLLM_LOG_PREFIX_RE = re.compile(
    r"^(?:\([^)]+\bpid=\d+\) )?"
    r"(?:(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\s+"
    r"\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\[[^\]]+\] )?"
)
_EXC_LINE_RE = re.compile(
    r"^[A-Za-z_][\w.]*(?:Error|Exception|ExceptionGroup|Exit|Interrupt|Warning|Fault)\b(?::|\s*$)"
)
_WRAPPER_EXC_MARKERS = (
    "Engine core initialization failed. See root cause above.",
    "Frontend process failed during engine core initialization.",
)
_NOISE_LINE_MARKERS = (
    "multiprocessing.resource_tracker",
    "leaked semaphore",
    "Destroying process group",
    "Shutting down",
    "Application shutdown",
    "Waiting for application shutdown",
)
_HIGH_SIGNAL_RE = re.compile(
    r"\b(?:ERROR|CRITICAL|FATAL|CUDA error|NCCL|OutOfMemory|Segmentation fault|"
    r"Aborted|terminate called|unrecognized arguments|usage:)\b|^\s*error:",
    re.IGNORECASE,
)


def _sanitize_log_text(raw: str) -> List[str]:
    """Strip ANSI escapes and collapse carriage-return progress overwrites."""
    cleaned = _ANSI_RE.sub("", raw or "").replace("\r\n", "\n")
    out: List[str] = []
    for line in cleaned.split("\n"):
        if "\r" in line:
            parts = [p for p in line.split("\r") if p.strip()]
            line = parts[-1] if parts else ""
        out.append(line)
    return out


def _strip_vllm_prefix(line: str) -> str:
    return _VLLM_LOG_PREFIX_RE.sub("", line, count=1)


def _is_noise_line(line: str) -> bool:
    body = _strip_vllm_prefix(line).strip()
    if not body:
        return True
    if any(m in body for m in _NOISE_LINE_MARKERS):
        return True
    if "%|" in body and ("it/s" in body or "B/s" in body):
        return True
    return False


def _fit_excerpt(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head_len = min(800, max_chars // 4)
    tail_len = max(200, max_chars - head_len - 48)
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n... [truncated {omitted} chars] ...\n{text[-tail_len:]}"


def _format_rc(returncode: Optional[int]) -> str:
    if returncode is None:
        return "rc=None"
    if returncode < 0:
        sig_num = -returncode
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        extra = ", possibly OOM-killed" if sig_num == int(signal.SIGKILL) else ""
        return f"rc={returncode} ({sig_name}{extra})"
    return f"rc={returncode}"


def extract_vllm_crash_summary(log_text: str, *, max_chars: int = 4000) -> str:
    """Extract the root-cause traceback or high-signal error from a vLLM server log.

    Handles vLLM V1's ``NewLineFormatter`` per-line log prefixes on ``EngineCore``
    tracebacks and skips the trailing ``Engine core initialization failed. See root
    cause above.`` wrapper traceback when an upstream root-cause traceback is present.
    """
    from ..utils.redaction import redact_text

    lines = _sanitize_log_text(log_text)
    if not any(ln.strip() for ln in lines):
        return "(no server output captured)"

    blocks: List[Tuple[int, int, List[str], bool]] = []
    i = 0
    n = len(lines)
    while i < n:
        body = _strip_vllm_prefix(lines[i]).strip()
        if body == "Traceback (most recent call last):":
            start = i
            ctx_start = start
            for back in range(1, 3):
                idx = start - back
                if idx < 0:
                    break
                prev = lines[idx]
                prev_body = _strip_vllm_prefix(prev).strip()
                if prev_body and (
                    "ERROR" in prev
                    or "CRITICAL" in prev
                    or prev_body.startswith("Process ")
                    or "failed to start" in prev_body.lower()
                ):
                    ctx_start = idx
                else:
                    break
            j = i + 1
            seen_exc = False
            while j < n:
                raw_ln = lines[j]
                b = _strip_vllm_prefix(raw_ln)
                bs = b.strip()
                if not bs:
                    if seen_exc:
                        break
                    j += 1
                    continue
                if bs == "Traceback (most recent call last):" or bs.startswith(
                    ("During handling of the above exception", "The above exception was the direct cause")
                ):
                    seen_exc = False
                    j += 1
                    continue
                if b.startswith((" ", "\t")) or bs.startswith(("File ", "~", "^")):
                    j += 1
                    continue
                if _EXC_LINE_RE.match(bs) or "ValidationError" in bs:
                    seen_exc = True
                    j += 1
                    while j < n:
                        nb = _strip_vllm_prefix(lines[j])
                        nbs = nb.strip()
                        if not nbs:
                            break
                        if nbs.startswith(
                            ("During handling of the above exception", "The above exception was the direct cause")
                        ):
                            seen_exc = False
                            break
                        if (
                            nb.startswith((" ", "\t"))
                            or "For further information visit" in nbs
                            or nbs.startswith("type=")
                        ):
                            j += 1
                            continue
                        break
                    if seen_exc:
                        k = j
                        while k < n and not _strip_vllm_prefix(lines[k]).strip():
                            k += 1
                        if k < n and _strip_vllm_prefix(lines[k]).strip().startswith(
                            ("During handling of the above exception", "The above exception was the direct cause")
                        ):
                            j = k
                            seen_exc = False
                            continue
                        break
                    continue
                if seen_exc or any(tok in raw_ln for tok in (" INFO ", " WARNING ", " DEBUG ")):
                    break
                j += 1

            block_lines = lines[ctx_start:j]
            block_text = "\n".join(block_lines)
            is_wrapper = any(m in block_text for m in _WRAPPER_EXC_MARKERS)
            blocks.append((ctx_start, j, block_lines, is_wrapper))
            i = max(i + 1, j)
        else:
            i += 1

    if blocks:
        non_wrapper = [b for b in blocks if not b[3]]
        if non_wrapper:
            chosen = "\n".join(non_wrapper[-1][2])
            return redact_text(_fit_excerpt(chosen, max_chars))
        wrap_start, _, wrap_lines, _ = blocks[-1]
        pre_errors = [
            ln
            for ln in lines[:wrap_start]
            if not _is_noise_line(ln) and _HIGH_SIGNAL_RE.search(_strip_vllm_prefix(ln))
        ][-20:]
        combined = "\n".join(pre_errors + wrap_lines)
        return redact_text(_fit_excerpt(combined, max_chars))

    signal_indices = [
        idx
        for idx, ln in enumerate(lines)
        if not _is_noise_line(ln) and _HIGH_SIGNAL_RE.search(_strip_vllm_prefix(ln))
    ]
    if signal_indices:
        last_idx = signal_indices[-1]
        win_start = max(0, last_idx - 10)
        win_end = min(n, last_idx + 15)
        window = [ln for ln in lines[win_start:win_end] if not _is_noise_line(ln)]
        if window:
            return redact_text(_fit_excerpt("\n".join(window), max_chars))

    tail_lines = [ln for ln in lines if not _is_noise_line(ln)][-40:]
    if not tail_lines:
        tail_lines = [ln for ln in lines if ln.strip()][-40:]
    return redact_text(_fit_excerpt("\n".join(tail_lines), max_chars))


def _read_log_tail(
    log_path: Optional[Path],
    log_fh: Optional[Any],
    *,
    max_bytes: int = 262_144,
) -> str:
    """Read at most ``max_bytes`` from the tail of a persisted or temporary server log."""
    if log_path is not None and log_path.is_file():
        try:
            with log_path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                start = max(0, size - max_bytes)
                fh.seek(start)
                data = fh.read()
            text = data.decode("utf-8", errors="replace")
            if start > 0 and "\n" in text:
                text = text.split("\n", 1)[1]
            return text
        except OSError:
            return ""
    if log_fh is not None:
        try:
            log_fh.seek(0, os.SEEK_END)
            size = log_fh.tell()
            log_fh.seek(max(0, size - max_bytes))
            text = log_fh.read()
            if size > max_bytes and "\n" in text:
                text = text.split("\n", 1)[1]
            return text
        except Exception:  # noqa: BLE001
            return ""
    return ""


def _normalize_gpu_list(raw: Any) -> Optional[List[str]]:
    """Normalize ``selected_gpus`` / ``gpus`` (str, list[int], list[str], comma-joined) -> list[str] or None."""
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
        return items or None
    if isinstance(raw, (list, tuple)):
        items: List[str] = []
        for elem in raw:
            if elem is None:
                continue
            for part in str(elem).split(","):
                p = part.strip()
                if p:
                    items.append(p)
        return items or None
    val = str(raw).strip()
    return [val] if val else None


def _has_specdec_counters(
    before: Optional[Dict[str, Any]],
    after: Optional[Dict[str, Any]],
) -> bool:
    """Return True when both /metrics scrapes expose speculative draft counts.

    ``parse_metrics`` omits absent series rather than reporting zero, so an
    HTTP 200 scrape from a plain (non-speculative) server yields a dict without
    ``"spec_drafts"``. Requiring the key in both scrapes prevents reporting
    ``metrics_available=True`` when no ``vllm:spec_decode_*`` delta exists.

    Args:
        before: Parsed ``/metrics`` snapshot taken before the workload.
        after: Parsed ``/metrics`` snapshot taken after the workload.

    Returns:
        True iff both snapshots are dicts containing ``"spec_drafts"``.
    """
    return (
        isinstance(before, dict)
        and isinstance(after, dict)
        and "spec_drafts" in before
        and "spec_drafts" in after
    )


def _prefix_cache_metrics(
    before: Optional[Dict[str, Any]],
    after: Optional[Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    """vLLM's prefix-cache counters (in prompt tokens) over one workload.

    None, never 0, when /metrics does not expose a counter or a server restart reset it.
    """
    hits, queries = (
        delta if delta is not None and delta >= 0 else None
        for delta in (
            counter_delta(before, after, "prefix_cache_hits"),
            counter_delta(before, after, "prefix_cache_queries"),
        )
    )
    return {
        "prefix_cache_hits": hits,
        "prefix_cache_queries": queries,
        "prefix_cache_hit_rate_pct": (
            round(100.0 * hits / queries, 3) if hits is not None and queries else None
        ),
    }


class SpecDecBenchmarkRunner:
    """Runner for speculative decoding and MTP latency/acceptance benchmarks."""

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.server_key_enforced: bool = False

    def _resolve_server_gpus(self, tp_size: int) -> Optional[List[str]]:
        """Resolve and validate the exact GPU list to expose via ``CUDA_VISIBLE_DEVICES``."""
        explicit = _normalize_gpu_list(getattr(self.config, "selected_gpus", None))
        if explicit is None:
            explicit = _normalize_gpu_list(getattr(self.config, "gpus", None))
        if explicit is not None:
            if len(explicit) < tp_size:
                raise ValueError(
                    f"SpecDec requires tensor_parallel_size={tp_size} GPU(s), but only "
                    f"{len(explicit)} GPU(s) were selected/configured: {explicit}"
                )
            if len(explicit) > tp_size:
                logger.warning(
                    "SpecDec tp_size=%d < %d selected GPU(s); pinning server to first %d GPU(s): "
                    "%s (unused: %s)",
                    tp_size,
                    len(explicit),
                    tp_size,
                    explicit[:tp_size],
                    explicit[tp_size:],
                )
                return explicit[:tp_size]
            return explicit

        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            env_gpus = [x.strip() for x in env_raw.split(",") if x.strip()]
            if not env_gpus:
                raise ValueError(
                    f"SpecDec requires tensor_parallel_size={tp_size} GPU(s), but "
                    "CUDA_VISIBLE_DEVICES is set to empty (0 GPUs visible)."
                )
            if len(env_gpus) < tp_size:
                raise ValueError(
                    f"SpecDec requires tensor_parallel_size={tp_size} GPU(s), but "
                    f"CUDA_VISIBLE_DEVICES only exposes {len(env_gpus)} GPU(s): {env_gpus}"
                )
            if len(env_gpus) > tp_size:
                logger.warning(
                    "SpecDec tp_size=%d < %d GPU(s) in CUDA_VISIBLE_DEVICES; pinning server to "
                    "first %d GPU(s): %s",
                    tp_size,
                    len(env_gpus),
                    tp_size,
                    env_gpus[:tp_size],
                )
                return env_gpus[:tp_size]
        return None

    def _server_env(self, gpu_ids: Optional[Sequence[str]]) -> Dict[str, str]:
        """Environment for a managed vLLM server: pinned GPUs + sanitized ``VLLM_API_KEY``."""
        from .eval_suites.base import endpoint_api_key

        env = {**os.environ, **cuda_visible_devices_env(gpu_ids)}
        raw = os.environ.get("VLLM_API_KEY")
        key = endpoint_api_key({"VLLM_API_KEY": raw or ""})
        if key:
            env["VLLM_API_KEY"] = key
        else:
            env.pop("VLLM_API_KEY", None)
            if (raw or "").strip():
                logger.info(
                    "VLLM_API_KEY holds a placeholder value, which gbench treats as no key "
                    "and never sends: the specdec server is started without an endpoint key."
                )
        self.server_key_enforced = bool(key)
        return env

    def _server_log_path(
        self, model_config: ModelConfig, spec_cfg: Optional[Dict[str, Any]]
    ) -> Optional[Path]:
        """Return a persistent log file path under ``<results_dir>/logs/`` when available."""
        lm = getattr(self.config, "log_manager", None)
        base_dir: Optional[Path] = None
        if lm is not None and getattr(lm, "results_dir", None):
            base_dir = Path(lm.results_dir)
        elif getattr(self.config, "results_dir", None):
            base_dir = Path(self.config.results_dir)
        if base_dir is None:
            return None
        logs_dir = base_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        safe_model = (model_config.short_name or model_config.name).replace("/", "_")
        if spec_cfg is None:
            tag = "baseline"
        else:
            method = str(spec_cfg.get("method") or "spec").replace("/", "_")
            gamma = spec_cfg.get("num_speculative_tokens")
            tag = f"{method}_g{gamma}" if gamma is not None else method
        return logs_dir / f"specdec_server_{safe_model}_{tag}.log"

    def _wait_for_gpu_memory(
        self, gpu_ids: Optional[Sequence[str]], *, max_wait_seconds: int = 90
    ) -> None:
        """Wait for CUDA driver memory reclamation on pinned GPUs between sequential launches."""
        from ..core.config import tpu_host
        from .serving import ServingBenchmarkRunner

        if getattr(self.config, "remote_endpoint", None):
            return
        if not gpu_ids and tpu_host() is not None:
            return
        ids_str = ",".join(gpu_ids) if gpu_ids else os.environ.get("CUDA_VISIBLE_DEVICES", "")
        total_gb = ServingBenchmarkRunner._gpu_total_gb(ids_str)
        if total_gb <= 0:
            return
        min_free_gb = 0.8 * total_gb
        smi_cmd = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        if ids_str:
            smi_cmd.extend(["-i", ids_str])
        deadline = time.monotonic() + max_wait_seconds
        while time.monotonic() < deadline:
            try:
                res = subprocess.run(smi_cmd, capture_output=True, text=True, timeout=10)
                if res.returncode != 0:
                    return
                vals = [float(x.strip()) / 1024.0 for x in res.stdout.splitlines() if x.strip()]
                if vals and all(v >= min_free_gb for v in vals):
                    return
            except Exception:  # noqa: BLE001
                return
            time.sleep(2.0)

    def _start_managed_vllm_server(
        self,
        model_config: ModelConfig,
        spec_cfg: Optional[Dict[str, Any]],
    ) -> Tuple[subprocess.Popen, str, int]:
        """Launch a local vLLM server with optional ``--speculative-config``."""
        port, port_err = resolve_server_port()
        if port is None:
            raise RuntimeError(
                port_err or "Failed to resolve a free server port for specdec."
            )
        model_path = model_config.hf_model_id or model_config.name
        tp_size = int(
            getattr(self.config, "specdec_tp_size", None)
            or getattr(self.config, "tensor_parallel_size", None)
            or getattr(self.config, "num_gpus", None)
            or 1
        )
        ep_size = getattr(self.config, "specdec_ep_size", None)
        gpu_ids = self._resolve_server_gpus(tp_size)
        env = self._server_env(gpu_ids)

        cmd = [
            *vllm_cli(),
            "serve",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tensor-parallel-size",
            str(tp_size),
        ]
        if ep_size and int(ep_size) > 1:
            cmd.append("--enable-expert-parallel")
        if self.config.max_model_len and self.config.max_model_len > 0:
            cmd.extend(["--max-model-len", str(self.config.max_model_len)])
        if self.config.gpu_memory_utilization is not None:
            cmd.extend(
                ["--gpu-memory-utilization", str(self.config.gpu_memory_utilization)]
            )
        if spec_cfg is not None:
            cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
        tool_parser = getattr(self.config, "tool_call_parser", None)
        if tool_parser:
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", str(tool_parser)])
        reasoning_parser = getattr(self.config, "reasoning_parser", None)
        if (
            reasoning_parser
            and str(reasoning_parser).strip().lower() != NO_REASONING_PARSER
        ):
            cmd.extend(["--reasoning-parser", str(reasoning_parser)])
        extra_serve_args = getattr(self.config, "vllm_serve_args", None)
        if extra_serve_args:
            if isinstance(extra_serve_args, str):
                import shlex

                cmd.extend(shlex.split(extra_serve_args))
            else:
                cmd.extend(str(a) for a in extra_serve_args)

        cfg_timeout = int(getattr(self.config, "timeout", 600) or 600)
        size_timeout, _ = server_startup_timeout(
            float(getattr(model_config, "total_params_b", 0.0) or 0.0),
            is_moe=bool(getattr(model_config, "is_moe", False)),
        )
        timeout_s = max(60, cfg_timeout, int(size_timeout))

        log_path = self._server_log_path(model_config, spec_cfg)
        if log_path is not None:
            log_fh = log_path.open("w+", encoding="utf-8", errors="replace")
            logger.info("SpecDec server logs will be written to: %s", log_path)
        else:
            log_fh = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")

        logger.info("Launching managed vLLM server for specdec: %s", " ".join(cmd))
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except BaseException:
            log_fh.close()
            raise

        try:
            proc._gbench_log_fh = log_fh  # type: ignore[attr-defined]
            proc._gbench_log_path = log_path  # type: ignore[attr-defined]
            proc._gbench_gpu_ids = gpu_ids  # type: ignore[attr-defined]
            if getattr(proc, "pid", None) is not None:
                _process_groups.track(proc)

            base_url = f"http://127.0.0.1:{port}/v1"
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    rc = proc.returncode
                    self._stop_managed_server(proc, wait_for_vram=False, close_log=False)
                    raw_tail = _read_log_tail(log_path, log_fh)
                    self._close_log_fh(proc)
                    log_note = f"\nFull server log: {log_path}" if log_path is not None else ""
                    header = f"Managed vLLM server exited early ({_format_rc(rc)}):{log_note}\n"
                    summary = extract_vllm_crash_summary(
                        raw_tail, max_chars=max(400, 1950 - len(header))
                    )
                    raise RuntimeError(f"{header}{summary}")
                try:
                    r = requests.get(
                        f"http://127.0.0.1:{port}/health", timeout=2
                    )
                    healthy = r.status_code == 200
                except (requests.exceptions.RequestException, OSError):
                    healthy = False
                if healthy:
                    from .serving import listener_owned_by_session

                    # A GBENCH_VLLM_BIN wrapper may detach or launch inside a
                    # container outside this session, so skip the /proc check
                    # in that case (matching ServingBenchmarkRunner).
                    proc_pid = getattr(proc, "pid", None)
                    owned = (
                        listener_owned_by_session(port, proc_pid)
                        if proc_pid is not None
                        and not os.environ.get(VLLM_BIN_ENV, "").strip()
                        else None
                    )
                    if owned is False:
                        self._stop_managed_server(proc, wait_for_vram=False)
                        raise RuntimeError(
                            f"Another process answers on port {port}; the "
                            "listener is not the managed vLLM server gbench "
                            "started. Set a unique GBENCH_SERVER_PORT and "
                            "retry."
                        )
                    if owned is None:
                        vllm_bin_set = bool(
                            os.environ.get(VLLM_BIN_ENV, "").strip()
                        )
                        reason = (
                            f"{VLLM_BIN_ENV} is set (ownership check skipped)"
                            if vllm_bin_set
                            else "/proc socket ownership could not be read"
                        )
                        logger.warning(
                            "Could not confirm that port %d is owned by the "
                            "managed vLLM server (pid=%s): %s. A different "
                            "speculative server listening on the same port "
                            "cannot be ruled out.",
                            port,
                            proc_pid,
                            reason,
                        )
                    return proc, base_url, port
                time.sleep(1.0)

            self._stop_managed_server(proc, wait_for_vram=False, close_log=False)
            raw_tail = _read_log_tail(log_path, log_fh)
            self._close_log_fh(proc)
            log_note = f" Full server log: {log_path}." if log_path is not None else ""
            header = (
                f"Managed vLLM server on port {port} did not become healthy within "
                f"{timeout_s}s.{log_note}\nLast server output:\n"
            )
            summary = extract_vllm_crash_summary(
                raw_tail, max_chars=max(400, 1950 - len(header))
            )
            raise TimeoutError(f"{header}{summary}")
        except BaseException:
            if proc.poll() is None or getattr(proc, "_gbench_log_fh", None) is not None:
                self._stop_managed_server(proc, wait_for_vram=False)
            raise

    @staticmethod
    def _close_log_fh(proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        log_fh = getattr(proc, "_gbench_log_fh", None)
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc._gbench_log_fh = None  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                pass

    def _stop_managed_server(
        self,
        proc: Optional[subprocess.Popen],
        *,
        wait_for_vram: bool = True,
        close_log: bool = True,
    ) -> None:
        if proc is None:
            return
        gpu_ids = getattr(proc, "_gbench_gpu_ids", None)
        if getattr(proc, "pid", None) is not None:
            _process_groups.stop_group(proc, grace_s=10.0)
        elif proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if close_log:
            self._close_log_fh(proc)
        if wait_for_vram and getattr(proc, "pid", None) is not None:
            self._wait_for_gpu_memory(gpu_ids)

    def _provenance(
        self,
        model_config: ModelConfig,
        algorithm: Optional[str],
        serving_format: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Build ``scaffold_id``, ``subject_id``, and ``gbench`` matching ``metadata.json``."""
        out: Dict[str, Any] = {"scaffold_id": None, "subject_id": None, "gbench": None}
        try:
            from ..core.models import ModelFormat
            from ..core.scaffold import Pillar, build_condition, gbench_commit

            fmt = serving_format or (
                ModelFormat.REMOTE
                if getattr(self.config, "remote_endpoint", None)
                else ModelFormat.HF
            )
            cond_cfg = copy.copy(self.config)
            cond_cfg.specdec_algorithm = algorithm
            cond = build_condition(Pillar.SPECDEC, model_config, fmt, config=cond_cfg)
            out["scaffold_id"] = cond.scaffold.scaffold_id
            out["subject_id"] = cond.subject.subject_id
            out["gbench"] = gbench_commit()
        except Exception as e:  # noqa: BLE001
            logger.debug("could not build specdec provenance (%s)", e)
        return out

    async def _execute_workload(
        self,
        base_url: str,
        model_id: str,
        items: Sequence[SpecDecPromptItem],
        *,
        concurrency: int,
        max_output_tokens: int,
        temperature: float,
        warmup_requests: int,
        timeout_s: float,
        thinking: bool = False,
        is_vllm: bool = False,
    ) -> Dict[str, Any]:
        from .eval_suites.base import endpoint_auth_headers

        # A sweep replays the same prompts on one server. A fresh salt per call keeps a point
        # off the prefixes earlier points cached, and one salt for all of the point's requests
        # keeps the reuse between the turns of a conversation. Only vLLM knows the field.
        # Warmup sends the first measured prompts, so it gets a salt of its own.
        cache_salt = secrets.token_hex(16) if is_vllm else None
        warmup_salt = secrets.token_hex(16) if is_vllm else None

        endpoint_url = f"{base_url.rstrip('/')}/chat/completions"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        headers.update(endpoint_auth_headers())

        client_timeout = aiohttp.ClientTimeout(total=timeout_s)
        # aiohttp allows 100 connections by default, which would cap a higher concurrency.
        connector = aiohttp.TCPConnector(limit=max(1, concurrency) + 20)
        async with aiohttp.ClientSession(timeout=client_timeout, connector=connector) as session:
            # Warmup (excluded from measured timing and /metrics deltas).
            warmup_count = min(max(0, warmup_requests), len(items))
            for idx in range(warmup_count):
                await _run_streaming_turn(
                    session=session,
                    endpoint_url=endpoint_url,
                    model_id=model_id,
                    messages=[{"role": "user", "content": items[idx].turns[0]}],
                    max_tokens=min(64, max_output_tokens),
                    temperature=temperature,
                    headers=headers,
                    thinking=thinking,
                    cache_salt=warmup_salt,
                )

            metrics_before = scrape_vllm_metrics(base_url)
            semaphore = asyncio.Semaphore(max(1, concurrency))
            t0 = time.perf_counter()
            tasks = [
                _run_conversation(
                    session=session,
                    semaphore=semaphore,
                    endpoint_url=endpoint_url,
                    model_id=model_id,
                    item=item,
                    max_tokens=max_output_tokens,
                    temperature=temperature,
                    headers=headers,
                    thinking=thinking,
                    cache_salt=cache_salt,
                )
                for item in items
            ]
            conv_results = await asyncio.gather(*tasks)
            wall_time_s = time.perf_counter() - t0
            metrics_after = scrape_vllm_metrics(base_url)

        all_records: List[Dict[str, Any]] = []
        by_category_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for cat, turn_records in conv_results:
            all_records.extend(turn_records)
            by_category_records[cat].extend(turn_records)

        overall = _aggregate_turn_records(all_records, wall_time_s)
        acceptance = specdec_metrics_from_deltas(metrics_before, metrics_after)
        overall.update(acceptance)
        overall.update(_prefix_cache_metrics(metrics_before, metrics_after))

        # A category's time is its share of the run's wall time, by request time. Dividing by the
        # requested concurrency instead overstates the speed when fewer conversations were running.
        all_e2e_ms = sum(float(r.get("e2e_ms") or 0.0) for r in all_records)
        per_category: Dict[str, Dict[str, Any]] = {}
        for cat, cat_recs in sorted(by_category_records.items()):
            cat_e2e_ms = sum(float(r.get("e2e_ms") or 0.0) for r in cat_recs)
            share = cat_e2e_ms / all_e2e_ms if all_e2e_ms > 0 else 0.0
            per_category[cat] = _aggregate_turn_records(cat_recs, wall_time_s * share)

        return {
            "overall": overall,
            "per_category": per_category,
            "num_conversations": len(items),
            "metrics_available": _has_specdec_counters(
                metrics_before, metrics_after
            ),
        }

    def run(
        self,
        model_config: ModelConfig,
        *,
        serving_format: Optional[Any] = None,
        detected_algorithm: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the speculative decoding benchmark for one model (supports multi-gamma and multi-concurrency sweeps)."""
        from .serving import ServingBenchmarkRunner

        algorithm = detected_algorithm or getattr(self.config, "specdec_algorithm", None)
        draft_model = getattr(self.config, "specdec_draft_model", None)
        raw_dls = (
            getattr(self.config, "specdec_draft_lengths", None)
            or getattr(self.config, "specdec_draft_length", 3)
            or 3
        )
        draft_lengths = list(
            dict.fromkeys(
                int(x) for x in (raw_dls if isinstance(raw_dls, (list, tuple)) else [raw_dls])
            )
        )
        dataset = getattr(self.config, "specdec_dataset", "mtbench") or "mtbench"
        dataset_path = getattr(self.config, "specdec_dataset_path", None)
        speed_split = getattr(self.config, "specdec_speed_split", "qualitative") or "qualitative"
        random_isl = int(getattr(self.config, "specdec_random_isl", 1024) or 1024)
        raw_cs = (
            getattr(self.config, "specdec_concurrencies", None)
            or getattr(self.config, "specdec_concurrency", 1)
            or 1
        )
        concurrencies = list(
            dict.fromkeys(
                int(x) for x in (raw_cs if isinstance(raw_cs, (list, tuple)) else [raw_cs])
            )
        )
        max_output_tokens = int(
            getattr(self.config, "specdec_max_output_tokens", 1024) or 1024
        )
        temperature = float(getattr(self.config, "temperature", 0.0) or 0.0)
        thinking = bool(getattr(self.config, "eval_thinking", False))
        limit = getattr(self.config, "specdec_limit", None)
        warmup = int(getattr(self.config, "specdec_warmup", 2) or 0)
        verify_golden = bool(getattr(self.config, "specdec_verify_golden", False))
        no_baseline = bool(getattr(self.config, "specdec_no_baseline", False))
        remote_ep = getattr(self.config, "remote_endpoint", None)

        if algorithm is None and draft_model and draft_model.strip() and not remote_ep:
            tp = int(
                getattr(self.config, "specdec_tp_size", None)
                or getattr(self.config, "tensor_parallel_size", None)
                or getattr(self.config, "num_gpus", 1)
                or 1
            )
            trust_rc = bool(
                tokenizer_trust_remote_code(self.config)[0]
                or getattr(self.config, "trust_remote_code", False)
            )
            algorithm = resolve_specdec_algorithm_from_vllm(
                target_model=model_config.hf_model_id or model_config.name,
                draft_model=draft_model.strip(),
                draft_length=draft_lengths[0],
                tensor_parallel_size=tp,
                trust_remote_code=trust_rc,
            )
            logger.info(
                "Auto-detected speculative decoding algorithm %r from draft model %s via vLLM",
                algorithm,
                draft_model.strip(),
            )

        # Validate all requested draft lengths upfront before launching any server.
        spec_cfgs: List[Tuple[Optional[int], Optional[Dict[str, Any]]]] = []
        if algorithm is None:
            spec_cfgs.append((None, None))
        else:
            for dl in draft_lengths:
                spec_cfgs.append(
                    (
                        dl,
                        build_vllm_speculative_config(
                            algorithm=algorithm,
                            draft_model=draft_model,
                            draft_length=dl,
                        ),
                    )
                )

        items = load_specdec_dataset(
            dataset=dataset,
            dataset_path=dataset_path,
            speed_split=speed_split,
            random_isl=random_isl,
            limit=limit,
        )

        workload_timeout = float(getattr(self.config, "timeout", 600) or 600)
        # Asked once per run, so every point of a sweep gets the same treatment.
        is_vllm = ServingBenchmarkRunner(self.config).is_vllm_server()

        def _resolve_id(ep_url: str, is_local: bool) -> str:
            sid = getattr(self.config, "served_model_id", None)
            if not sid:
                resolved = _endpoint.resolve_served_model(
                    ep_url,
                    [model_config.hf_model_id, model_config.name],
                    local=is_local,
                )
                sid = (
                    resolved.id
                    if hasattr(resolved, "id")
                    else (resolved if isinstance(resolved, str) else None)
                )
            return sid or model_config.hf_model_id or model_config.name

        # 1. Paired autoregressive baseline across all requested concurrencies (one server launch).
        baseline_by_conc: Dict[int, Dict[str, Any]] = {}
        if not remote_ep and algorithm is not None and not no_baseline:
            logger.info(
                "Running paired autoregressive baseline (no speculative decoding) "
                "for concurrencies=%s before %s pass(es)...",
                concurrencies,
                algorithm,
            )
            base_proc: Optional[subprocess.Popen] = None
            try:
                base_proc, base_ep_url, _ = self._start_managed_vllm_server(
                    model_config, None
                )
                base_served_id = _resolve_id(base_ep_url, True)
                for conc in concurrencies:
                    base_metrics = asyncio.run(
                        self._execute_workload(
                            base_url=base_ep_url,
                            model_id=base_served_id,
                            items=items,
                            concurrency=conc,
                            max_output_tokens=max_output_tokens,
                            temperature=temperature,
                            warmup_requests=warmup,
                            timeout_s=workload_timeout,
                            thinking=thinking,
                            is_vllm=is_vllm,
                        )
                    )
                    baseline_by_conc[conc] = {
                        "overall": base_metrics["overall"],
                        "per_category": base_metrics["per_category"],
                        "num_conversations": base_metrics["num_conversations"],
                    }
            finally:
                self._stop_managed_server(base_proc)

        # 2. Speculative decoding sweep: one server launch per gamma, sweeping all concurrencies.
        sweep_runs: List[Dict[str, Any]] = []
        golden_verification: Optional[Dict[str, Any]] = None
        last_base_url = ""
        last_served_id = model_config.hf_model_id or model_config.name
        mode = "remote" if remote_ep else "managed_vllm"

        target_cfgs = [spec_cfgs[0]] if remote_ep else spec_cfgs
        for gamma_val, scfg in target_cfgs:
            managed_proc: Optional[subprocess.Popen] = None
            try:
                if remote_ep:
                    base_url = normalize_endpoint(remote_ep)
                else:
                    managed_proc, base_url, _ = self._start_managed_vllm_server(
                        model_config, scfg
                    )
                last_base_url = base_url
                served_id = _resolve_id(base_url, not remote_ep)
                last_served_id = served_id
                for conc in concurrencies:
                    metrics = asyncio.run(
                        self._execute_workload(
                            base_url=base_url,
                            model_id=served_id,
                            items=items,
                            concurrency=conc,
                            max_output_tokens=max_output_tokens,
                            temperature=temperature,
                            warmup_requests=warmup,
                            timeout_s=workload_timeout,
                            thinking=thinking,
                            is_vllm=is_vllm,
                        )
                    )
                    if not remote_ep and scfg is not None and items:
                        num_drafts = (metrics.get("overall") or {}).get(
                            "num_drafts"
                        )
                        if (
                            not isinstance(num_drafts, (int, float))
                            or isinstance(num_drafts, bool)
                            or num_drafts <= 0
                        ):
                            raise RuntimeError(
                                "Managed speculative decoding run "
                                f"(algorithm={algorithm!r}, "
                                f"draft_length={gamma_val}, "
                                f"concurrency={conc}) recorded "
                                f"num_drafts={num_drafts!r} on {base_url}; "
                                "expected positive "
                                "vllm:spec_decode_num_drafts counters. "
                                "Refusing to report a non-speculative or "
                                "uninstrumented result."
                            )
                    base_entry = baseline_by_conc.get(conc)
                    sp = (
                        compute_specdec_speedup(base_entry["overall"], metrics["overall"])
                        if base_entry is not None
                        else None
                    )
                    sweep_runs.append(
                        {
                            "draft_length": gamma_val,
                            "concurrency": conc,
                            "vllm_speculative_config": scfg,
                            "overall": metrics["overall"],
                            "per_category": metrics["per_category"],
                            "baseline": base_entry,
                            "speedup": sp,
                            "num_conversations": metrics["num_conversations"],
                            "metrics_available": metrics["metrics_available"],
                        }
                    )

                if verify_golden and golden_verification is None:
                    from .golden import GoldenBenchmarkRunner

                    prev_local = getattr(self.config, "local_endpoint", None)
                    self.config.local_endpoint = base_url
                    try:
                        golden_res = GoldenBenchmarkRunner(self.config).run(model_config)
                        golden_verification = {
                            "status": golden_res.get("status"),
                            # Aligned with golden.py summary keys; legacy
                            # aliases are kept for backwards compatibility.
                            "passed_cases": golden_res.get("passed_cases"),
                            "applicable_tasks": golden_res.get(
                                "applicable_tasks"
                            ),
                            "failed_cases": golden_res.get("failed_cases"),
                            "accuracy_percent": golden_res.get(
                                "accuracy_percent"
                            ),
                            "passed": golden_res.get("passed_cases"),
                            "total": golden_res.get("applicable_tasks"),
                            "total_tasks": golden_res.get("total_tasks"),
                            "pass_rate": golden_res.get("accuracy_percent"),
                            "failed": golden_res.get("failed_cases"),
                            "error_cases": golden_res.get("error_cases"),
                            "not_applicable_cases": golden_res.get("not_applicable_cases"),
                            "harness_errors": list(golden_res.get("harness_errors") or []),
                        }
                    finally:
                        self.config.local_endpoint = prev_local
            finally:
                self._stop_managed_server(managed_proc)

        primary = sweep_runs[0]
        prov = self._provenance(model_config, algorithm, serving_format=serving_format)
        gv_status = (
            golden_verification.get("status")
            if isinstance(golden_verification, dict)
            else None
        )
        run_status = (
            "error"
            if gv_status == "error"
            else ("failed" if gv_status == "failed" else "success")
        )
        result: Dict[str, Any] = {
            "benchmark_type": "specdec",
            "status": run_status,
            "model": model_config.name,
            "served_model_id": last_served_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "endpoint": last_base_url,
            "scaffold_id": prov["scaffold_id"],
            "subject_id": prov["subject_id"],
            "gbench": prov["gbench"],
            **methodology_record("specdec"),
            "specdec_config": {
                "algorithm": algorithm,
                "draft_model": draft_model,
                "draft_length": primary["draft_length"],
                "draft_lengths": draft_lengths if algorithm else [],
                "vllm_speculative_config": primary["vllm_speculative_config"],
                "dataset": dataset,
                "speed_split": speed_split if dataset == "speed" else None,
                "random_isl": random_isl if dataset == "random" else None,
                "concurrency": primary["concurrency"],
                "concurrencies": concurrencies,
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
                "thinking": thinking,
                "warmup": warmup,
                "cache_salt_sent": is_vllm,
                "limit": limit,
                "paired_baseline": bool(baseline_by_conc),
            },
            "overall": primary["overall"],
            "per_category": primary["per_category"],
            "baseline": primary["baseline"],
            "speedup": primary["speedup"],
            "runs": sweep_runs,
            "num_conversations": primary["num_conversations"],
            "metrics_available": primary["metrics_available"],
            "golden_verification": golden_verification,
            # `harness_failed` (and top-level `failed` when True) marks a
            # harness/infra error (exit code 2). When Golden Set verification
            # reports a model-verdict failure (`status == "failed"`), omit
            # `"failed": False` (matching golden.py) so consumers do not see
            # `{"status": "failed", "failed": false}` while preserving exit
            # code 1 and keeping the SpecDec metrics table rendered.
            "harness_failed": gv_status == "error",
        }
        if gv_status == "error":
            result["failed"] = True
        elif gv_status != "failed":
            result["failed"] = False
        if gv_status == "failed":
            result["status_reason"] = (
                "Golden Set verification failed (model verdict; "
                "harness completed)"
            )
        if result.get("failed"):
            err_n = golden_verification.get("error_cases") or 0
            tot_n = (
                golden_verification.get("total_tasks")
                or golden_verification.get("total")
                or 0
            )
            result["failure_kind"] = "golden_verification_error"
            result["error"] = (
                f"Golden Set verification errored on {err_n}/{tot_n} case(s); "
                "this is a harness error, not a verdict on the model."
            )

        results_dir = getattr(self.config, "results_dir", None)
        if results_dir:
            out_dir = Path(results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_name = model_config.name.replace("/", "_")
            out_path = out_dir / f"specdec_{safe_name}.json"
            write_redacted_json(out_path, result)
            logger.info("Saved specdec results to %s", out_path)

        return result
