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

"""A server can answer HTTP 200, stream partial text, then report that generation failed.

Every perf path counts that request as failed, not as a completed reply: the serving,
stress and speculative-decoding runners read the failure through one check in
`gbench.runners.sse`, so they agree.
"""

import asyncio
import json
import socket
import threading

import aiohttp
import pytest
from aiohttp import web

from gbench.runners import sse
from gbench.runners.stress import _stress_client_worker

TOKENS = 16  # tokens in a reply that completes


def _chunk(text=None, finish=None):
    delta = {"content": text} if text is not None else {}
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _usage(n):
    return {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": n}}


def _events(mode):
    """The stream for one request; the mode is named in the request's prompt."""
    if mode == "ok":
        return ([_chunk("tok ") for _ in range(TOKENS - 1)]
                + [_chunk("tok ", "stop"), _usage(TOKENS), sse.DONE])
    if mode == "done_text":
        # A literal [DONE] inside the text is a token, not the end of the stream.
        return ([_chunk("[DONE] ") for _ in range(TOKENS - 1)]
                + [_chunk("[DONE] ", "length"), _usage(TOKENS), sse.DONE])
    if mode == "abort":
        return [_chunk("tok "), _chunk("tok "), _chunk("", "abort"), _usage(2), sse.DONE]
    if mode == "empty":
        return [_chunk("", "stop"), _usage(0), sse.DONE]
    if mode == "error":
        # vLLM: a top-level error event after partial text, then [DONE].
        return [_chunk("tok "), _chunk("tok "),
                {"error": {"message": "engine died", "type": "InternalServerError",
                           "code": 500}},
                sse.DONE]
    raise ValueError(mode)


def _mode(body):
    text = json.dumps(body)
    for mode in ("done_text", "abort", "error", "empty", "ok"):
        if f"mode:{mode}" in text:
            return mode
    return "ok"


class _ScriptedServer:
    """Streams `_events(mode)` for every POST, in a background thread."""

    def __init__(self):
        self.port = None
        self._loop = None
        self._runner = None
        self._ready = threading.Event()

    async def _handle(self, request):
        body = await request.json()
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for event in _events(_mode(body)):
            payload = event if isinstance(event, str) else json.dumps(event)
            await resp.write(f"data: {payload}\n\n".encode())
        await resp.write_eof()
        return resp

    def _serve(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        app = web.Application()
        app.router.add_post("/{tail:.*}", self._handle)
        self._runner = web.AppRunner(app)
        self._loop.run_until_complete(self._runner.setup())
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self._loop.run_until_complete(web.TCPSite(self._runner, "127.0.0.1", self.port).start())
        self._ready.set()
        self._loop.run_forever()

    def __enter__(self):
        threading.Thread(target=self._serve, daemon=True).start()
        assert self._ready.wait(10)
        return f"http://127.0.0.1:{self.port}/v1"

    def __exit__(self, *exc):
        asyncio.run_coroutine_threadsafe(self._runner.cleanup(), self._loop).result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)


@pytest.mark.parametrize("event, reason", [
    ({"error": {"message": "boom"}}, "stream_error"),
    (_chunk("", "abort"), "finish_abort"),
    (_chunk("", "error"), "finish_error"),
])
def test_stream_failure_names_a_failed_generation(event, reason):
    assert sse.stream_failure(event) == reason


@pytest.mark.parametrize("event", [
    _chunk("tok "), _chunk("", "stop"), _chunk("", "length"), _usage(3),
    {"error": None}, {"choices": None}, [], "x", None,
])
def test_stream_failure_leaves_ordinary_events_alone(event):
    assert sse.stream_failure(event) is None


def _serving_run(base, modes):
    from gbench.core.config import BenchmarkConfig
    from gbench.runners.serving import ServingBenchmarkRunner
    cfg = BenchmarkConfig()
    cfg.remote_endpoint = base
    reqs = [type("Q", (), {"prompt": f"mode:{m} {i}", "expected_output_len": TOKENS})()
            for i, m in enumerate(modes)]
    return asyncio.run(ServingBenchmarkRunner(cfg)._run_lightweight_remote_benchmark(
        base, "stub", reqs, batch_size=len(reqs)))


def test_serving_counts_failed_streams_as_failures():
    with _ScriptedServer() as base:
        m = _serving_run(base, ["ok", "abort", "ok", "error"])
    assert (m["completed"], m["failed"], m["empty"]) == (2, 2, 0)
    assert m["total_output_tokens"] == 2 * TOKENS
    assert m["error_reasons"] == {"finish_abort": 1, "stream_error": 1}


def test_serving_with_only_failed_streams_reports_no_success():
    with _ScriptedServer() as base:
        m = _serving_run(base, ["error"] * 4)
    assert (m["completed"], m["failed"], m["empty"]) == (0, 4, 0)
    assert m["total_output_tokens"] == 0


def test_serving_keeps_normal_finishes_and_done_text():
    with _ScriptedServer() as base:
        m = _serving_run(base, ["ok", "done_text"])
    assert (m["completed"], m["failed"], m["empty"]) == (2, 0, 0)
    assert m["total_output_tokens"] == 2 * TOKENS


def _mm_run(tmp_path, monkeypatch, modes):
    from gbench.core.config import BenchmarkConfig
    from gbench.core.models import ModelConfig, ModelFormat
    from gbench.runners.serving import ServingBenchmarkRunner

    def prompt(tokenizer, length, prefix, phase, rep, batch, request_id):
        if modes[rep] == "setup":
            raise RuntimeError("prompt construction failed")
        return f"mode:{modes[rep]} {request_id}", {}

    with _ScriptedServer() as base:
        cfg = BenchmarkConfig()
        cfg.remote_endpoint = base
        cfg.warmup_iterations = 0
        cfg.num_iterations = len(modes)
        cfg.output_lengths = [TOKENS]
        runner = ServingBenchmarkRunner(cfg)
        runner._mm_tokenizer = object()
        monkeypatch.setattr(runner, "_resolve_model_id", lambda *args: "stub")
        monkeypatch.setattr(runner, "_assert_mm_images_processed", lambda *args: 256)
        monkeypatch.setattr(runner, "_metrics_snapshot", lambda: None)
        monkeypatch.setattr(runner, "_get_output_path", lambda *args: tmp_path / "mm.json")
        monkeypatch.setattr(runner.payloads, "filler_prompt", prompt)
        monkeypatch.setattr(runner.payloads, "unique_image_jpeg", lambda *args: b"stub")
        model = ModelConfig(short_name="stub", hf_model_id="stub", total_params_b=4.0)
        return runner._run_mm_with_iterations(model, ModelFormat.REMOTE, 4, 4, manage_server=False)


@pytest.mark.parametrize("modes, offered, completed, empty, failed, iterations_ok", [
    (("ok", "ok"), 8, 8, 0, 0, 2),
    (("ok", "error"), 8, 4, 0, 4, 1),
    (("ok", "error", "ok"), 12, 8, 0, 4, 2),
    (("error", "ok"), 8, 4, 0, 4, 1),
    (("ok", "empty"), 8, 4, 4, 0, 1),
    (("ok", "setup"), 4, 4, 0, 0, 1),
])
def test_mm_measured_iteration_outcomes(tmp_path, monkeypatch, modes, offered, completed,
                                         empty, failed, iterations_ok):
    m = _mm_run(tmp_path, monkeypatch, modes)
    assert not m.get("failed")
    assert m["iterations_requested"] == len(modes)
    assert m["iterations_ok"] == iterations_ok
    assert m["offered_requests"] == offered
    assert m["completed_requests"] == completed
    assert m["empty_requests"] == empty
    assert m["failed_requests"] == failed
    assert m["failure_rate"] == failed / offered
    assert m["empty_rate"] == empty / offered
    assert m["error_reasons"] == ({"stream_error": failed} if failed else {})
    assert m["pooled_sample_count"] == completed
    assert m["ttft_n"] == m["e2el_n"] == m["tpot_n"] == completed
    assert m["itl_n"] == completed * (TOKENS - 1)
    assert m["ignore_eos_observed"] == {"n": completed, "of": completed + empty}
    for metric in ("request_throughput", "output_throughput"):
        assert m[metric] > 0
        assert (m[f"{metric}_cv_percent"] is None) == (iterations_ok == 1)
    if iterations_ok == 1:
        assert m["repeatability_valid"] is None
        assert "p99_ttft_run_to_run_cv_percent" not in m
    else:
        assert isinstance(m["repeatability_valid"], bool)


@pytest.mark.parametrize("mode", ["error", "empty"])
def test_mm_no_successful_iterations_fail(tmp_path, monkeypatch, mode):
    m = _mm_run(tmp_path, monkeypatch, (mode, mode))
    assert m["failed"] is True
    assert m["failure_kind"] == "harness"
    assert m["failure_rate"] == (1.0 if mode == "error" else 0.0)
    assert m["empty_rate"] == (1.0 if mode == "empty" else 0.0)
    assert m["error_reasons"] == ({"stream_error": 8} if mode == "error" else {})
    assert "no usable serving samples" in m["error"]
    assert m["offered_requests"] == 8
    assert m["iterations_ok"] == m["completed_requests"] == 0
    assert m["failed_requests"] == (8 if mode == "error" else 0)
    assert m["empty_requests"] == (8 if mode == "empty" else 0)
    assert "request_throughput" not in m


def _stress_records(base, modes):
    out = _stress_client_worker({
        "payloads": [{"model": "stub", "max_tokens": TOKENS, "stream": True,
                      "messages": [{"role": "user", "content": f"mode:{m}"}],
                      "stream_options": {"include_usage": True}} for m in modes],
        "api_url": base + "/chat/completions", "content_field": "delta",
        "request_timeout": 30, "max_point_s": 30, "itl_cap": 64,
    })
    return sorted(out["records"], key=lambda r: r["idx"])


def test_stress_counts_failed_streams_as_failures():
    with _ScriptedServer() as base:
        recs = _stress_records(base, ["ok", "abort", "error", "done_text"])
    assert [r["ok"] for r in recs] == [True, False, False, True]
    assert [r["stream_failure"] for r in recs] == [None, "finish_abort", "stream_error", None]
    # Failed requests stay in the records, so they stay in the denominator.
    assert len(recs) == 4


def test_specdec_surfaces_a_failed_turn():
    from gbench.runners.specdec import _run_streaming_turn

    async def turn(base, mode):
        async with aiohttp.ClientSession() as session:
            return await _run_streaming_turn(
                session, base + "/chat/completions", "stub",
                [{"role": "user", "content": f"mode:{mode}"}], TOKENS, 0.0, {})

    with _ScriptedServer() as base:
        ok = asyncio.run(turn(base, "ok"))
        for mode in ("abort", "error"):
            with pytest.raises(RuntimeError, match="failed generation"):
                asyncio.run(turn(base, mode))
    assert ok["output_tokens"] == TOKENS and ok["reply"] == "tok " * TOKENS
