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

"""Shared OpenAI /v1/completions scoring primitives for log-likelihood, perplexity, and raw base-model completion suites.

All suites that evaluate base or instruction models through /v1/completions share this module:
1. Fast single-token next-token log-probabilities (logprob_token_ids + top_logprobs).
2. Multi-token echoed continuation log-likelihood with raw acc and length-normalized acc_norm.
3. Bounded-window strided rolling log-likelihood for perplexity and bits-per-byte (BPB).
4. Raw text completion generation without chat templates.
"""

import asyncio
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .sampling import parse_shard
from .swebench_common import infra_required

#: lm-evaluation-harness v0.4.2 OpenaiCompletionsLM defaults.
LM_EVAL_SEED = 1234
LM_EVAL_LOGPROBS = 10
#: Default vLLM --max-logprobs cap, accepted without extra server flags.
NEXT_TOKEN_TOP_LOGPROBS = 20
#: Key format returned by vLLM when return_tokens_as_token_ids=True.
TOKEN_ID_KEY = "token_id:{}"
#: Trace request type labels.
NEXT_TOKEN = "next_token"
ECHO = "lm_eval_echo"

DEFAULT_REQUEST_TIMEOUT_S = 300
DEFAULT_RETRIES = 3


def completion_timeout_s(max_tokens: Optional[int] = None) -> float:
    """Per-request HTTP timeout for raw /v1/completions scaled to `max_tokens`.

    Never shorter than DEFAULT_REQUEST_TIMEOUT_S; grows with `max_tokens` via
    `base.request_timeout_s` so long completions (e.g., default --max-output-tokens
    16384 when a stop sequence does not fire) do not fail spuriously at 300 s.
    """
    from .base import request_timeout_s

    tok = None if max_tokens is None else int(max_tokens)
    return max(float(DEFAULT_REQUEST_TIMEOUT_S), float(request_timeout_s(tok)))
#: OOM-safe defaults for echoed prompt log-probability requests on vLLM.
DEFAULT_PPL_WINDOW = 2048
DEFAULT_PPL_STRIDE = 512
DEFAULT_ECHO_CONCURRENCY = 2


class TokenEncoder:
    """lm-eval _encode_pair over the served model's tokenizer.

    Encodes text using the tokenizer's default settings so BOS is prepended only when the
    tokenizer adds it by default. `bos_prepended` records that behavior.
    """

    def __init__(self, tokenizer: Any):
        self.tok = tokenizer
        bos = getattr(tokenizer, "bos_token_id", None)
        probe = list(tokenizer.encode("a"))
        self.bos_prepended = bos is not None and bool(probe) and probe[0] == bos
        self.bos_token_id = bos
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        #: lm-eval's prefix_token_id, which the first token of a document is conditioned on.
        self.prefix_token_id = bos if bos is not None else self.eos_token_id

    def encode(self, text: str) -> List[int]:
        return list(self.tok.encode(text))

    def encode_document(self, text: str) -> List[int]:
        """Encode a document for rolling scoring without special tokens, as lm-eval's
        loglikelihood_rolling does: `prefix_token_id` is put before it, and is not scored."""
        return list(self.tok.encode(text, add_special_tokens=False))

    def _split_pair(
        self,
        context_enc: List[int],
        whole_enc: List[int],
    ) -> Tuple[List[int], List[int], int]:
        """Split whole_enc against context_enc on their longest common token prefix.

        Returns (ctx_ids, cont_ids, prefix_len) where prefix_len is the shared
        prefix length in context_enc before any BOS/prefix-token anchor.
        """
        prefix_len = 0
        limit = min(len(context_enc), len(whole_enc))
        while prefix_len < limit and context_enc[prefix_len] == whole_enc[prefix_len]:
            prefix_len += 1
        ctx_ids = whole_enc[:prefix_len]
        cont_ids = whole_enc[prefix_len:]
        # Echoed prompt logprobs are undefined at token index 0 (no prior token),
        # so if the whole context merged away (or was empty), anchor on a single
        # leading BOS/prefix token without duplicating BOS.
        if not ctx_ids and cont_ids:
            if self.bos_prepended and cont_ids[0] == self.bos_token_id:
                ctx_ids, cont_ids = cont_ids[:1], cont_ids[1:]
            elif self.prefix_token_id is not None:
                ctx_ids = [self.prefix_token_id]
        return ctx_ids, cont_ids, prefix_len

    def pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        whole_enc = self.encode(context + continuation)
        context_enc = self.encode(context)
        ctx_ids, cont_ids, _ = self._split_pair(context_enc, whole_enc)
        return ctx_ids, cont_ids


def load_tokenizer(name: str, suite: str, docs_url: str) -> Any:
    """Load the served model's tokenizer or raise infra_required with actionable guidance."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)
    except Exception as e:
        raise infra_required(
            suite,
            f"loglikelihood scoring tokenizes each prompt with the served model's tokenizer, "
            f"and {name!r} could not be loaded ({e}). Pass --tokenizer <HF id of the served "
            f"model> (and make sure `transformers` is installed).",
            docs_url,
        )


def shard_label() -> Optional[str]:
    """Return 'I/N' when --shard (GBENCH_SHARD) is set, else None."""
    shard = parse_shard(os.environ.get("GBENCH_SHARD"))
    return f"{shard[0]}/{shard[1]}" if shard else None


class HTTPStatusError(RuntimeError):
    """A non-200 HTTP reply carrying its numeric status code."""

    def __init__(self, status: int, text: str):
        super().__init__(f"HTTP {status}: {text[:500]}")
        self.status = status


class RequestFailed(Exception):
    """A request that still failed with a server or transport error after retries."""


async def post_json(session: Any, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """POST JSON payload with the endpoint's key, if one is set (base.endpoint_auth_headers), and
    return the decoded response dict, raising HTTPStatusError on non-200."""
    from .base import endpoint_auth_headers
    async with session.post(url, json=payload, headers=endpoint_auth_headers()) as resp:
        text = await resp.text()
        if resp.status != 200:
            raise HTTPStatusError(resp.status, text)
        return json.loads(text)


async def post_one_choice(
    session: Any,
    url: str,
    payload: Dict[str, Any],
    semaphore: Any,
    *,
    retries: int = DEFAULT_RETRIES,
    retry_client_errors: bool = True,
) -> Dict[str, Any]:
    """POST payload and return choices[0] with exponential backoff on transient failures."""
    last_err: Optional[Exception] = None
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            async with semaphore:
                data = await post_json(session, url, payload)
            choices = data.get("choices") or []
            if len(choices) != 1:
                raise ValueError(f"expected 1 choice, got {len(choices)}")
            return choices[0]
        except ValueError:
            raise
        except HTTPStatusError as e:
            if not retry_client_errors and 400 <= e.status < 500 and e.status not in (408, 429):
                raise
            last_err = e
            await asyncio.sleep(2 ** attempt)
        except Exception as e:
            last_err = e
            await asyncio.sleep(2 ** attempt)
    raise RequestFailed(f"{type(last_err).__name__}: {last_err}")


# --------------------------------------------------------------------------- #
# Primitive 1: Single-token next-token log-probabilities
# --------------------------------------------------------------------------- #
def next_token_payload(
    model_name: str,
    context_ids: List[int],
    target_ids: List[int],
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Build a 1-token /v1/completions request asking for target token log-probabilities."""
    return dict(
        model=model_name,
        prompt=[context_ids],
        max_tokens=1,
        temperature=temperature,
        seed=LM_EVAL_SEED,
        logprobs=NEXT_TOKEN_TOP_LOGPROBS,
        logprob_token_ids=sorted(set(target_ids)),
        return_tokens_as_token_ids=True,
    )


def parse_next_token_logprobs(
    choice: Dict[str, Any],
    target_ids: List[int],
) -> Optional[List[float]]:
    """Read each target token id's log-probability from top_logprobs[0], or None if incomplete."""
    tops = (choice.get("logprobs") or {}).get("top_logprobs")
    if not isinstance(tops, list) or len(tops) != 1 or not isinstance(tops[0], dict):
        return None
    values = [tops[0].get(TOKEN_ID_KEY.format(t)) for t in target_ids]
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
        return None
    return [float(v) for v in values]


async def score_next_token_choices(
    session: Any,
    url: str,
    model_name: str,
    pairs: Sequence[Tuple[List[int], List[int]]],
    semaphore: Any,
    *,
    temperature: float = 0.0,
    retries: int = DEFAULT_RETRIES,
) -> Optional[List[float]]:
    """Score single-token continuations sharing one context in a single request.

    Returns None when any continuation is multi-token, contexts differ, or the server
    rejects or omits any requested token id.
    """
    if not pairs:
        return []
    ctx = pairs[0][0]
    if any(len(cont) != 1 or c != ctx for c, cont in pairs):
        return None
    targets = [cont[0] for _, cont in pairs]
    try:
        choice = await post_one_choice(
            session,
            url,
            next_token_payload(model_name, ctx, targets, temperature),
            semaphore,
            retries=retries,
            retry_client_errors=False,
        )
    except (ValueError, HTTPStatusError):
        return None
    return parse_next_token_logprobs(choice, targets)


# --------------------------------------------------------------------------- #
# Primitive 2: Echoed continuation log-likelihood & multiple-choice scoring
# --------------------------------------------------------------------------- #
def echo_payload(
    model_name: str,
    prompt_ids: List[int],
    temperature: float = 0.0,
    logprobs: int = LM_EVAL_LOGPROBS,
) -> Dict[str, Any]:
    """Build an lm-eval echo=True, max_tokens=0 /v1/completions request."""
    return dict(
        model=model_name,
        prompt=[prompt_ids],
        echo=True,
        max_tokens=0,
        temperature=temperature,
        logprobs=logprobs,
        seed=LM_EVAL_SEED,
    )


def continuation_token_logprobs(
    choice: Dict[str, Any],
    ctxlen: int,
    n_cont: int,
) -> List[float]:
    """Extract per-token log-probabilities for the continuation slice [ctxlen : ctxlen + n_cont]."""
    lp = (choice.get("logprobs") or {}).get("token_logprobs")
    if not isinstance(lp, list) or len(lp) < ctxlen + n_cont:
        raise ValueError(
            "the response does not carry echoed prompt log-probabilities "
            f"(got {len(lp) if isinstance(lp, list) else 'none'}, need at least {ctxlen + n_cont})"
        )
    vals = lp[ctxlen:ctxlen + n_cont]
    if any(v is None or isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
        raise ValueError("a continuation token has no log-probability")
    return [float(v) for v in vals]


def continuation_logprob_sum(choice: Dict[str, Any], ctxlen: int, n_cont: int) -> float:
    """Sum continuation token log-probabilities from an echoed completion choice."""
    return float(sum(continuation_token_logprobs(choice, ctxlen, n_cont)))


async def _echo_pair(
    session: Any,
    url: str,
    model_name: str,
    ctx_ids: List[int],
    cont_ids: List[int],
    semaphore: Any,
    *,
    temperature: float = 0.0,
    logprobs: int = LM_EVAL_LOGPROBS,
    retries: int = DEFAULT_RETRIES,
) -> Tuple[float, Optional[Dict[str, Any]]]:
    """Echo one (context, continuation) pair and return (logprob_sum, raw_choice)."""
    if not cont_ids:
        return 0.0, None
    choice = await post_one_choice(
        session,
        url,
        echo_payload(model_name, ctx_ids + cont_ids, temperature, logprobs=logprobs),
        semaphore,
        retries=retries,
    )
    return continuation_logprob_sum(choice, len(ctx_ids), len(cont_ids)), choice


async def score_continuation_echo(
    session: Any,
    url: str,
    model_name: str,
    ctx_ids: List[int],
    cont_ids: List[int],
    semaphore: Any,
    *,
    temperature: float = 0.0,
    logprobs: int = LM_EVAL_LOGPROBS,
    retries: int = DEFAULT_RETRIES,
) -> float:
    """Score one (context, continuation) pair with echo=True, max_tokens=0."""
    ll, _ = await _echo_pair(
        session,
        url,
        model_name,
        ctx_ids,
        cont_ids,
        semaphore,
        temperature=temperature,
        logprobs=logprobs,
        retries=retries,
    )
    return ll


async def _score_merged_multiple_choice_echo(
    session: Any,
    url: str,
    model_name: str,
    enc: TokenEncoder,
    base_ctx_ids: List[int],
    pairs: Sequence[Tuple[List[int], List[int]]],
    prefix_lens: Sequence[int],
    semaphore: Any,
    *,
    temperature: float = 0.0,
    retries: int = DEFAULT_RETRIES,
) -> Tuple[Optional[List[float]], Optional[str]]:
    """Echo multiple-choice pairs when >=1 choice merged across the context boundary.

    Non-merging choices (prefix_len == len(base_ctx_ids)) keep their exact conditional
    log-likelihood log P(cont | base_ctx_ids) unchanged. Each merging choice j has raw
    echo logprob log P(whole_j[p_j:] | anchor_j), from which we subtract the absorbed
    context-tail logprob log P(base_ctx_ids[p_j:] | anchor_j) so every choice evaluates
    log [P(whole_j) / P(base_ctx_ids)] on the same scale without shifting non-merging
    choices or distorting acc_norm.
    """
    base_len = len(base_ctx_ids)
    # Any non-merging choice that sends an echo already carries token_logprobs for
    # base_ctx_ids[1:base_len], avoiding an extra context echo request.
    reuse_idx = next(
        (i for i, (p, (_, cont)) in enumerate(zip(prefix_lens, pairs)) if p == base_len and cont),
        None,
    )
    base_has_bos = bool(
        enc.bos_prepended and base_len > 0 and base_ctx_ids[0] == enc.bos_token_id
    )
    has_p0 = any(p == 0 for p in prefix_lens)
    need_prefixed = bool(has_p0 and not base_has_bos and enc.prefix_token_id is not None)
    unprefixed_starts = [p for p in prefix_lens if 1 <= p < base_len]
    if has_p0 and base_has_bos and base_len > 1:
        unprefixed_starts.append(1)
    need_unprefixed = bool(unprefixed_starts)
    need_unprefixed_echo = need_unprefixed and reuse_idx is None

    tasks: List[Any] = [
        _echo_pair(
            session, url, model_name, ctx, cont, semaphore,
            temperature=temperature, retries=retries,
        )
        for ctx, cont in pairs
    ]
    unprefixed_task_idx: Optional[int] = None
    prefixed_task_idx: Optional[int] = None
    if need_unprefixed_echo:
        unprefixed_task_idx = len(tasks)
        tasks.append(
            post_one_choice(
                session,
                url,
                echo_payload(model_name, base_ctx_ids, temperature),
                semaphore,
                retries=retries,
            )
        )
    if need_prefixed:
        assert enc.prefix_token_id is not None
        prefixed_task_idx = len(tasks)
        tasks.append(
            post_one_choice(
                session,
                url,
                echo_payload(model_name, [enc.prefix_token_id] + base_ctx_ids, temperature),
                semaphore,
                retries=retries,
            )
        )

    got = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [g for g in got if isinstance(g, BaseException)]
    if errors:
        if not all(isinstance(e, (ValueError, RequestFailed)) for e in errors):
            raise next(e for e in errors if not isinstance(e, (ValueError, RequestFailed)))
        return None, str(errors[0])

    raw_lls = [float(got[i][0]) for i in range(len(pairs))]
    unprefixed_tail_lps: Optional[List[float]] = None
    unprefixed_min_p = 0
    prefixed_ctx_ll: Optional[float] = None
    try:
        if need_unprefixed:
            unprefixed_min_p = min(unprefixed_starts)
            if reuse_idx is not None:
                ctx_choice = got[reuse_idx][1]
            else:
                assert unprefixed_task_idx is not None
                ctx_choice = got[unprefixed_task_idx]
            assert ctx_choice is not None
            unprefixed_tail_lps = continuation_token_logprobs(
                ctx_choice, unprefixed_min_p, base_len - unprefixed_min_p
            )
        if need_prefixed:
            assert prefixed_task_idx is not None
            prefixed_ctx_ll = continuation_logprob_sum(
                got[prefixed_task_idx], 1, base_len
            )
    except ValueError as e:
        return None, str(e)

    lls: List[float] = []
    for raw_ll, p in zip(raw_lls, prefix_lens):
        if p == base_len:
            lls.append(raw_ll)
        elif p >= 1:
            assert unprefixed_tail_lps is not None
            absorbed = float(sum(unprefixed_tail_lps[p - unprefixed_min_p:]))
            lls.append(raw_ll - absorbed)
        elif base_has_bos:
            absorbed = (
                float(sum(unprefixed_tail_lps[1 - unprefixed_min_p:]))
                if unprefixed_tail_lps is not None
                else 0.0
            )
            lls.append(raw_ll - absorbed)
        elif prefixed_ctx_ll is not None:
            lls.append(raw_ll - prefixed_ctx_ll)
        else:
            lls.append(raw_ll)
    return lls, None


async def score_multiple_choice(
    session: Any,
    url: str,
    model_name: str,
    enc: TokenEncoder,
    context: str,
    choices: Sequence[str],
    semaphore: Any,
    *,
    delimiter: str = "",
    temperature: float = 0.0,
    retries: int = DEFAULT_RETRIES,
    echo_semaphore: Optional[Any] = None,
) -> Dict[str, Any]:
    """Score multiple-choice continuations using next-token fast path with echo fallback.

    Returns both raw log-likelihood argmax (`pred_acc`) and character-length normalized argmax
    (`pred_acc_norm`, matching lm-evaluation-harness acc_norm).
    """
    continuations = [f"{delimiter}{c}" for c in choices]
    base_ctx_ids = enc.encode(context.rstrip())
    base_len = len(base_ctx_ids)
    split_pairs = [
        enc._split_pair(base_ctx_ids, enc.encode(context + cont))
        for cont in continuations
    ]
    pairs = [(ctx, cont) for ctx, cont, _ in split_pairs]
    prefix_lens = [p for _, _, p in split_pairs]
    any_merged = any(p < base_len for p in prefix_lens)
    failed = {
        "loglikelihoods": None,
        "loglikelihoods_norm": None,
        "pred_acc": None,
        "pred_acc_norm": None,
        "status": "FAILED",
    }
    lls: Optional[List[float]] = None
    request_kind = NEXT_TOKEN
    if not any_merged:
        try:
            lls = await score_next_token_choices(
                session, url, model_name, pairs, semaphore,
                temperature=temperature, retries=retries,
            )
        except RequestFailed as e:
            return {**failed, "request": NEXT_TOKEN, "error": str(e)}

    if lls is None:
        request_kind = ECHO
        echo_sem = echo_semaphore if echo_semaphore is not None else semaphore
        if not any_merged:
            got = await asyncio.gather(
                *[
                    score_continuation_echo(
                        session, url, model_name, ctx, cont, echo_sem,
                        temperature=temperature, retries=retries,
                    )
                    for ctx, cont in pairs
                ],
                return_exceptions=True,
            )
            errors = [g for g in got if isinstance(g, BaseException)]
            if errors:
                if not all(isinstance(e, (ValueError, RequestFailed)) for e in errors):
                    raise next(e for e in errors if not isinstance(e, (ValueError, RequestFailed)))
                return {**failed, "request": ECHO, "error": str(errors[0])}
            lls = [float(g) for g in got]
        else:
            merged_lls, merged_err = await _score_merged_multiple_choice_echo(
                session, url, model_name, enc, base_ctx_ids, pairs, prefix_lens,
                echo_sem, temperature=temperature, retries=retries,
            )
            if merged_lls is None:
                return {**failed, "request": ECHO, "error": merged_err}
            lls = merged_lls

    # lm-evaluation-harness acc_norm divides each choice log-likelihood by len(choice_str).
    lls_norm = [ll / max(1, len(c)) for ll, c in zip(lls, choices)]
    pred_acc = max(range(len(lls)), key=lambda i: lls[i])
    pred_acc_norm = max(range(len(lls_norm)), key=lambda i: lls_norm[i])
    return {
        "loglikelihoods": [round(x, 6) for x in lls],
        "loglikelihoods_norm": [round(x, 6) for x in lls_norm],
        "pred_acc": pred_acc,
        "pred_acc_norm": pred_acc_norm,
        "status": "OK",
        "error": None,
        "request": request_kind,
    }


# --------------------------------------------------------------------------- #
# Primitive 3: Bounded-window rolling log-likelihood, perplexity, and BPB
# --------------------------------------------------------------------------- #
def rolling_windows(
    token_ids: Sequence[int],
    window: int = DEFAULT_PPL_WINDOW,
    stride: int = DEFAULT_PPL_STRIDE,
    *,
    prefix_token_id: Optional[int] = None,
) -> List[Tuple[List[int], int]]:
    """Split token_ids into bounded windows so every scored token is evaluated exactly once.

    Returns a list of (chunk_token_ids, score_from_index) tuples. Each chunk has length <= window.
    When prefix_token_id is provided and not already at position 0, it is prepended so token 0
    receives a conditional log-probability.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if stride < 1 or stride >= window:
        raise ValueError(f"stride must satisfy 1 <= stride < window, got stride={stride}, window={window}")
    seq = list(token_ids)
    if prefix_token_id is not None and (not seq or seq[0] != prefix_token_id):
        seq = [prefix_token_id] + seq
    if len(seq) < 2:
        return []

    windows: List[Tuple[List[int], int]] = []
    end = min(len(seq), window)
    windows.append((seq[0:end], 1))
    prev_end = end
    while prev_end < len(seq):
        end = min(len(seq), prev_end + stride)
        begin = max(0, end - window)
        score_from = prev_end - begin
        windows.append((seq[begin:end], score_from))
        prev_end = end
    return windows


def compute_ppl_metrics(
    total_loglikelihood: float,
    total_tokens: int,
    total_words: int,
    total_bytes: int,
) -> Dict[str, Optional[float]]:
    """Compute bits-per-byte (BPB), token perplexity, and word perplexity from summed log-likelihood."""
    nll = -float(total_loglikelihood)
    bpb = round(nll / (math.log(2.0) * total_bytes), 6) if total_bytes > 0 else None
    token_ppl = round(math.exp(min(nll / total_tokens, 700.0)), 4) if total_tokens > 0 else None
    word_ppl = round(math.exp(min(nll / total_words, 700.0)), 4) if total_words > 0 else None
    return {
        "total_loglikelihood": round(float(total_loglikelihood), 6),
        "total_tokens": int(total_tokens),
        "total_words": int(total_words),
        "total_bytes": int(total_bytes),
        "bpb": bpb,
        "token_perplexity": token_ppl,
        "word_perplexity": word_ppl,
    }


def ppl_metrics_of_traces(traces: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """compute_ppl_metrics over the documents that were scored (a failed one has no sums)."""
    ok = [t for t in traces if t["status"] == "OK"]
    return compute_ppl_metrics(*(sum(t[k] for t in ok) for k in (
        "loglikelihood", "scored_tokens", "words", "bytes")))


def merge_own_loop_shards(
    suite: str,
    results: List[Dict[str, Any]],
    noncanon_reasons: Callable[[Optional[int], int, int], List[str]],
) -> Dict[str, Any]:
    """The generic merge for a suite whose headline is not correct / scored, with the reasons
    (`noncanon_reasons(limit, total, failed)`, the run's own) and the status stated again over
    the union. The caller sets the headline and headline_metrics."""
    from ...merge import generic_merge, other_reasons
    from .vqa_common import own_loop_status

    merged = generic_merge(suite, [dict(r, accuracy=None) for r in results])
    limit = merged.get("eval_limit")
    reasons = noncanon_reasons(limit, merged["total_questions"], merged["failed_requests"])
    for r in results:
        own = noncanon_reasons(limit, r["total_questions"], r["failed_requests"])
        reasons += [x for x in other_reasons(r, own) if x not in reasons]
    merged["leaderboard_comparable"] = not reasons
    merged["leaderboard_comparable_reason"] = "; ".join(reasons) or None
    merged["status"], merged["status_reason"], _ = own_loop_status(merged["sample_traces"])
    if not merged["effective_n"]:
        merged["accuracy_withheld_reason"] = merged["status_reason"]
    # recomputed over the union by the caller; every other disagreement stays recorded
    unreconciled = merged.get("merge_unreconciled_fields") or {}
    for field in ("headline_metrics", "ppl_metrics"):
        unreconciled.pop(field, None)
    if not unreconciled:
        merged.pop("merge_unreconciled_fields", None)
    return merged


def merge_ppl_shards(
    suite: str,
    results: List[Dict[str, Any]],
    noncanon_reasons: Callable[[Optional[int], int, int], List[str]],
) -> Dict[str, Any]:
    """The merged result of a corpus perplexity suite: BPB and perplexities computed again from
    the summed log-likelihoods of the union's documents, never averaged over shards."""
    merged = merge_own_loop_shards(suite, results, noncanon_reasons)
    metrics = ppl_metrics_of_traces(merged["sample_traces"])
    merged.pop("category_accuracy", None)
    merged.update(
        correct_answers=merged["effective_n"],
        accuracy=metrics["bpb"],
        headline_metrics={k: metrics[k] for k in ("bpb", "word_perplexity", "token_perplexity")},
        ppl_metrics=metrics,
    )
    return merged


async def score_rolling_loglikelihood(
    session: Any,
    url: str,
    model_name: str,
    token_ids: Sequence[int],
    semaphore: Any,
    *,
    window: int = DEFAULT_PPL_WINDOW,
    stride: int = DEFAULT_PPL_STRIDE,
    prefix_token_id: Optional[int] = None,
    temperature: float = 0.0,
    retries: int = DEFAULT_RETRIES,
) -> Dict[str, Any]:
    """Evaluate total log-likelihood over a long token sequence using bounded rolling windows."""
    chunks = rolling_windows(token_ids, window=window, stride=stride, prefix_token_id=prefix_token_id)
    if not chunks:
        return {
            "loglikelihood": 0.0,
            "scored_tokens": 0,
            "windows": 0,
            "status": "OK",
            "error": None,
        }
    total_ll = 0.0
    total_tokens = 0
    try:
        for chunk, score_from in chunks:
            n_scored = len(chunk) - score_from
            if n_scored <= 0:
                continue
            choice = await post_one_choice(
                session,
                url,
                echo_payload(model_name, chunk, temperature=temperature, logprobs=1),
                semaphore,
                retries=retries,
            )
            total_ll += continuation_logprob_sum(choice, score_from, n_scored)
            total_tokens += n_scored
    except (ValueError, RequestFailed) as e:
        return {
            "loglikelihood": None,
            "scored_tokens": total_tokens,
            "windows": len(chunks),
            "status": "FAILED",
            "error": str(e),
        }
    return {
        "loglikelihood": total_ll,
        "scored_tokens": total_tokens,
        "windows": len(chunks),
        "status": "OK",
        "error": None,
    }


# --------------------------------------------------------------------------- #
# Primitive 4: Raw /v1/completions generation (no chat template)
# --------------------------------------------------------------------------- #
def raw_completion_payload(
    model_name: str,
    prompt: str,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    stop: Optional[Sequence[str]] = None,
    seed: Optional[int] = LM_EVAL_SEED,
) -> Dict[str, Any]:
    """Build a raw /v1/completions generation request without chat formatting."""
    payload: Dict[str, Any] = dict(
        model=model_name,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if stop:
        payload["stop"] = list(stop)
    if seed is not None:
        payload["seed"] = seed
    return payload


async def generate_raw_completion(
    session: Any,
    url: str,
    model_name: str,
    prompt: str,
    semaphore: Any,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    stop: Optional[Sequence[str]] = None,
    retries: int = DEFAULT_RETRIES,
) -> Dict[str, Any]:
    """Generate a raw text completion from /v1/completions with retries."""
    try:
        choice = await post_one_choice(
            session,
            url,
            raw_completion_payload(
                model_name, prompt, max_tokens=max_tokens, temperature=temperature, stop=stop,
            ),
            semaphore,
            retries=retries,
        )
    except (ValueError, RequestFailed) as e:
        return {"text": None, "finish_reason": None, "status": "FAILED", "error": str(e)}
    return {
        "text": str(choice.get("text") or ""),
        "finish_reason": choice.get("finish_reason"),
        "status": "OK",
        "error": None,
    }
