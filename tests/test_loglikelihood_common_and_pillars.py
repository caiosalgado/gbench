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

"""Tests for loglikelihood_common primitives, Pillars 7-8, and pt/safety meta-targets."""

import asyncio
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
from types import SimpleNamespace

import aiohttp
import pytest

from gbench.cli import _expand_selected_suites
from gbench.runners import evals as E
from gbench.runners.eval_suites import loglikelihood_common as llc
from gbench.web.cli_contract import discover_catalog, validate_job_spec
from gbench.web.progress import _resolve_eval_suites
from gbench.web.schemas import JobSpec


class _FakeTokenizer:
    bos_token_id = None
    eos_token_id = 2

    def encode(self, text: str):
        # Deterministic byte-level encoding for unit tests.
        return [ord(ch) + 10 for ch in text]


def _start_stub_server(handler_fn):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            status, payload = handler_fn(body)
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/v1/completions"


def test_rolling_windows_exact_coverage_no_overlap():
    seq = list(range(100, 110))
    windows = llc.rolling_windows(seq, window=5, stride=3)
    scored = []
    for chunk, score_from in windows:
        assert len(chunk) <= 5
        assert 1 <= score_from < len(chunk)
        scored.extend(chunk[score_from:])
    assert scored == seq[1:]


def test_rolling_windows_with_prefix_scores_first_token():
    seq = [10, 20, 30, 40]
    windows = llc.rolling_windows(seq, window=3, stride=2, prefix_token_id=1)
    scored = []
    for chunk, score_from in windows:
        assert len(chunk) <= 3
        scored.extend(chunk[score_from:])
    assert scored == seq


def test_compute_ppl_metrics_math():
    # Total NLL = 10 * ln(2) over 10 bytes -> BPB == 1.0
    total_ll = -10.0 * math.log(2.0)
    m = llc.compute_ppl_metrics(total_ll, total_tokens=5, total_words=2, total_bytes=10)
    assert math.isclose(m["bpb"], 1.0, rel_tol=1e-5)
    assert math.isclose(m["token_perplexity"], math.exp(-total_ll / 5.0), rel_tol=1e-3)
    assert math.isclose(m["word_perplexity"], math.exp(-total_ll / 2.0), rel_tol=1e-3)


def test_score_multiple_choice_echo_and_acc_norm():
    enc = llc.TokenEncoder(_FakeTokenizer())

    def handler(body):
        assert body.get("echo") is True
        assert body.get("max_tokens") == 0
        prompt_ids = body["prompt"][0]
        # Give each token -1.0 logprob except make longer choice have higher average (-0.5/tok)
        # Choice 0 = "ab" (2 tokens, sum=-4.0, norm=-2.0)
        # Choice 1 = "cdef" (4 tokens, sum=-4.4, norm=-1.1 -> wins acc_norm, loses raw acc)
        if prompt_ids[-1] == ord("b") + 10:
            lps = [None] + [-0.1] * (len(prompt_ids) - 3) + [-2.0, -2.0]
        else:
            lps = [None] + [-0.1] * (len(prompt_ids) - 5) + [-1.1, -1.1, -1.1, -1.1]
        return 200, {"choices": [{"logprobs": {"token_logprobs": lps}}]}

    server, url = _start_stub_server(handler)
    try:
        async def _run():
            async with aiohttp.ClientSession() as session:
                sem = asyncio.Semaphore(2)
                return await llc.score_multiple_choice(
                    session, url, "m", enc, "Question:", ["ab", "cdef"], sem,
                )

        res = asyncio.run(_run())
        assert res["status"] == "OK"
        assert res["request"] == llc.ECHO
        assert res["pred_acc"] == 0
        assert res["pred_acc_norm"] == 1
    finally:
        server.shutdown()


class _BoundaryMergeTokenizer:
    """Minimal deterministic tokenizer that simulates BPE/SentencePiece boundary merges."""

    def __init__(self, *, bos_token_id=None, eos_token_id=2, prepend_bos=False):
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self._prepend_bos = prepend_bos
        self._table = {
            "a": [20],
            "ab": [99],
            "ac": [20, 50],
            "foo": [10, 20],
            "foos": [10, 99],
            "fooz": [10, 98],
            "foobar": [10, 99, 30],
            "foot": [10, 20, 50],
            "fooa much longer wrong option": [10, 20, 60, 61],
            "a b": [10, 20, 30],
            "a bc": [10, 99],
        }

    def encode(self, text: str):
        ids = list(self._table[text])
        if self._prepend_bos and self.bos_token_id is not None:
            return [self.bos_token_id] + ids
        return ids


def test_token_encoder_pair_handles_bpe_boundary_merges():
    enc = llc.TokenEncoder(_BoundaryMergeTokenizer())

    # Absorbing merge (len(whole) == len(context)): must not return empty cont_ids.
    ctx, cont = enc.pair("foo", "s")
    assert ctx == [10] and cont == [99]
    assert ctx + cont == enc.encode("foos")

    # Extending merge: ctx + cont must equal whole_enc, not [10, 20, 30].
    ctx, cont = enc.pair("foo", "bar")
    assert ctx == [10] and cont == [99, 30]
    assert ctx + cont == enc.encode("foobar")

    # Shrinking merge (len(whole) < len(context)): still reconstructs whole_enc.
    ctx, cont = enc.pair("a b", "c")
    assert ctx == [10] and cont == [99]
    assert ctx + cont == enc.encode("a bc")

    # Single-token context absorbed completely (prefix_len == 0, no BOS): anchored on prefix_token_id.
    ctx, cont = enc.pair("a", "b")
    assert ctx == [2] and cont == [99]

    # Single-token context with default BOS: BOS forms the non-empty common prefix.
    enc_bos = llc.TokenEncoder(_BoundaryMergeTokenizer(bos_token_id=1, prepend_bos=True))
    ctx, cont = enc_bos.pair("a", "b")
    assert ctx == [1] and cont == [99]
    assert ctx + cont == enc_bos.encode("ab")

    # Truly empty continuation still returns empty cont_ids.
    ctx, cont = enc.pair("foo", "")
    assert ctx == [10, 20] and cont == []


def test_score_multiple_choice_boundary_merge_does_not_score_zero_or_corrupt_prompt():
    enc = llc.TokenEncoder(_BoundaryMergeTokenizer())
    seen_prompts = []

    def handler(body):
        assert body.get("echo") is True
        prompt_ids = body["prompt"][0]
        seen_prompts.append(list(prompt_ids))
        # Context "foo" = [10, 20] with log P(20 | [10]) = -0.5.
        # Choice 0 ("s"): [10, 99] -> raw -3.0, conditional -3.0 - (-0.5) = -2.5 (NOT 0.0!).
        # Choice 1 ("t"): [10, 20, 50] -> conditional -0.5 (exact, untouched).
        if prompt_ids == [10, 99]:
            lps = [None, -3.0]
        elif prompt_ids == [10, 20, 50]:
            lps = [None, -0.5, -0.5]
        else:
            raise AssertionError(f"unexpected prompt_ids: {prompt_ids}")
        return 200, {"choices": [{"logprobs": {"token_logprobs": lps}}]}

    server, url = _start_stub_server(handler)
    try:
        async def _run():
            async with aiohttp.ClientSession() as session:
                sem = asyncio.Semaphore(2)
                return await llc.score_multiple_choice(
                    session, url, "m", enc, "foo", ["s", "t"], sem,
                )

        res = asyncio.run(_run())
        assert res["status"] == "OK"
        assert res["request"] == llc.ECHO
        assert sorted(seen_prompts) == [[10, 20, 50], [10, 99]]
        assert res["loglikelihoods"] == [-2.5, -0.5]
        assert res["pred_acc"] == 1
        assert res["pred_acc_norm"] == 1
    finally:
        server.shutdown()


def test_score_multiple_choice_merging_distractor_preserves_acc_norm():
    enc = llc.TokenEncoder(_BoundaryMergeTokenizer())
    seen_prompts = []
    lp_table = {
        (10, 20, 50): [None, -5.0, -1.0],
        (10, 20, 60, 61): [None, -5.0, -26.0, -26.0],
        (10, 99): [None, -8.0],
    }

    def handler(body):
        assert body.get("echo") is True
        prompt_ids = tuple(body["prompt"][0])
        seen_prompts.append(list(prompt_ids))
        return 200, {"choices": [{"logprobs": {"token_logprobs": lp_table[prompt_ids]}}]}

    server, url = _start_stub_server(handler)
    try:
        async def _run(choices):
            async with aiohttp.ClientSession() as session:
                sem = asyncio.Semaphore(3)
                return await llc.score_multiple_choice(
                    session, url, "m", enc, "foo", choices, sem,
                )

        res_base = asyncio.run(_run(["t", "a much longer wrong option"]))
        assert res_base["status"] == "OK"
        assert res_base["loglikelihoods"] == [-1.0, -52.0]
        assert res_base["pred_acc"] == 0
        assert res_base["pred_acc_norm"] == 0

        seen_prompts.clear()
        res_with_distractor = asyncio.run(_run(["t", "a much longer wrong option", "s"]))
        assert res_with_distractor["status"] == "OK"
        assert res_with_distractor["request"] == llc.ECHO
        # Non-merging choices remain bit-for-bit untouched; merging choice subtracts -5.0.
        assert res_with_distractor["loglikelihoods"] == [-1.0, -52.0, -3.0]
        assert res_with_distractor["pred_acc"] == 0
        assert res_with_distractor["pred_acc_norm"] == 0
        # Absorbed context tail comes from a non-merging echo: zero extra HTTP requests.
        assert len(seen_prompts) == 3
    finally:
        server.shutdown()


def test_score_multiple_choice_all_choices_merge_and_prefix_zero_merge():
    enc = llc.TokenEncoder(_BoundaryMergeTokenizer())
    seen_prompts = []
    lp_table = {
        (10, 20): [None, -5.0],
        (10, 99): [None, -8.0],
        (10, 98): [None, -6.5],
        (2, 20): [None, -4.0],
        (2, 99): [None, -7.0],
        (20, 50): [None, -1.5],
    }

    def handler(body):
        assert body.get("echo") is True
        prompt_ids = tuple(body["prompt"][0])
        seen_prompts.append(list(prompt_ids))
        return 200, {"choices": [{"logprobs": {"token_logprobs": lp_table[prompt_ids]}}]}

    server, url = _start_stub_server(handler)
    try:
        async def _run(context, choices):
            async with aiohttp.ClientSession() as session:
                sem = asyncio.Semaphore(3)
                return await llc.score_multiple_choice(
                    session, url, "m", enc, context, choices, sem,
                )

        # Case A: all choices merge with prefix_len >= 1 -> 1 context echo + exact subtraction.
        res_all = asyncio.run(_run("foo", ["s", "z"]))
        assert res_all["status"] == "OK"
        assert res_all["request"] == llc.ECHO
        assert len(seen_prompts) == 3
        assert [10, 20] in seen_prompts
        assert res_all["loglikelihoods"] == [-3.0, -1.5]
        assert res_all["pred_acc"] == 1
        assert res_all["pred_acc_norm"] == 1

        # Case B: single-token context absorbed (prefix_len == 0) -> 1 prefixed context echo.
        seen_prompts.clear()
        res_p0 = asyncio.run(_run("a", ["b", "c"]))
        assert res_p0["status"] == "OK"
        assert res_p0["request"] == llc.ECHO
        assert len(seen_prompts) == 3
        assert [2, 20] in seen_prompts
        assert res_p0["loglikelihoods"] == [-3.0, -1.5]
        assert res_p0["pred_acc"] == 1
        assert res_p0["pred_acc_norm"] == 1
    finally:
        server.shutdown()


def test_score_rolling_loglikelihood_and_raw_completion():
    def handler(body):
        if body.get("echo"):
            n = len(body["prompt"][0])
            return 200, {"choices": [{"logprobs": {"token_logprobs": [None] + [-0.5] * (n - 1)}}]}
        return 200, {"choices": [{"text": "42", "finish_reason": "stop"}]}

    server, url = _start_stub_server(handler)
    try:
        async def _run():
            async with aiohttp.ClientSession() as session:
                sem = asyncio.Semaphore(2)
                ppl = await llc.score_rolling_loglikelihood(
                    session, url, "m", [10, 11, 12, 13, 14, 15], sem, window=4, stride=2,
                )
                gen = await llc.generate_raw_completion(
                    session, url, "m", "2+2=", sem, max_tokens=16, stop=["\n"],
                )
                return ppl, gen

        ppl, gen = asyncio.run(_run())
        assert ppl["status"] == "OK"
        assert ppl["scored_tokens"] == 5
        assert math.isclose(ppl["loglikelihood"], -2.5, rel_tol=1e-6)
        assert gen["status"] == "OK"
        assert gen["text"] == "42"
    finally:
        server.shutdown()


def test_pillars_7_and_8_and_meta_targets():
    titles = [t for t, _ in E.BUILTIN_PILLARS]
    assert len(titles) == 9
    assert titles[6] == "7. SAFETY & ALIGNMENT"
    assert titles[7] == "8. PRETRAINING & BASE-MODEL EVALS"

    safety = E.builtin_safety_suites()
    assert "strongreject" in safety
    assert "fortress" in safety
    assert "wmdp" in safety
    assert "agent_dojo" in safety
    assert "cybergym" not in safety

    pt = E.builtin_pt_suites()
    assert "mmlu" in pt
    assert "wmdp" in pt

    cfg_safety = SimpleNamespace(evals=["safety"], eval_plugins_dir=None, eval_custom_jsonl=None)
    assert E.resolve_eval_names(cfg_safety, discover=False) == safety
    assert _expand_selected_suites(["safety"]) == safety

    cfg_pt = SimpleNamespace(evals=["pt"], eval_plugins_dir=None, eval_custom_jsonl=None)
    assert E.resolve_eval_names(cfg_pt, discover=False) == pt
    assert _expand_selected_suites(["pt"]) == pt

    # Web contract & progress support pt and safety meta-targets.
    cat = discover_catalog()
    assert cat["safety_suites"] == safety
    assert cat["pt_suites"] == pt
    for target, expected in [("safety", safety), ("pt", pt)]:
        spec = JobSpec(
            mode="evals",
            models=["google/gemma-3-4b-it"],
            remote_endpoint="http://127.0.0.1:8000/v1",
            tokenizer="google/gemma-3-4b-it",
            evals=[target],
            evals_only=True,
        )
        assert validate_job_spec(spec) == []
        assert _resolve_eval_suites(spec) == expected
