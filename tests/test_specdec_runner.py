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

"""Offline unit tests for the native speculative decoding and MTP benchmark."""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gbench.analysis.perf_method import parse_metrics, specdec_metrics_from_deltas
from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig
from gbench.runners.specdec import (
    SpecDecBenchmarkRunner,
    build_vllm_speculative_config,
    load_specdec_dataset,
)
from gbench.web.cli_contract import build_argv, validate_job_spec
from gbench.web.schemas import JobSpec


def test_build_vllm_speculative_config_all_algorithms():
    assert build_vllm_speculative_config(None) is None
    assert build_vllm_speculative_config("mtp", draft_length=3) == {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }
    assert build_vllm_speculative_config("mtp", draft_model="org/mtp", draft_length=2) == {
        "method": "mtp",
        "num_speculative_tokens": 2,
        "model": "org/mtp",
    }
    assert build_vllm_speculative_config("eagle3", draft_model="org/eagle3", draft_length=4) == {
        "method": "eagle3",
        "num_speculative_tokens": 4,
        "model": "org/eagle3",
    }
    assert build_vllm_speculative_config("ngram", draft_length=5) == {
        "method": "ngram",
        "num_speculative_tokens": 5,
        "prompt_lookup_max": 4,
    }

    with pytest.raises(ValueError, match="--draft-model is required"):
        build_vllm_speculative_config("eagle", draft_model=None, draft_length=3)
    with pytest.raises(ValueError, match="--draft-length"):
        build_vllm_speculative_config("mtp", draft_length=0)
    with pytest.raises(ValueError, match="Unsupported --specdec-algorithm"):
        build_vllm_speculative_config("unknown_alg", draft_length=3)


def test_parse_metrics_and_specdec_deltas_math():
    before_text = """
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{model_name="m"} 10
vllm:spec_decode_num_draft_tokens_total{model_name="m"} 30
vllm:spec_decode_num_accepted_tokens_total{model_name="m"} 15
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="0"} 8
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="1"} 5
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="2"} 2
"""
    after_text = """
vllm:spec_decode_num_drafts_total{model_name="m"} 110
vllm:spec_decode_num_draft_tokens_total{model_name="m"} 330
vllm:spec_decode_num_accepted_tokens_total{model_name="m"} 215
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="0"} 98
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="1"} 75
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="2"} 42
"""
    before = parse_metrics(before_text)
    after = parse_metrics(after_text)
    res = specdec_metrics_from_deltas(before, after)

    assert res["num_drafts"] == 100.0
    assert res["num_draft_tokens"] == 300.0
    assert res["num_accepted_tokens"] == 200.0
    assert res["mean_accepted_draft_tokens"] == 2.0
    assert res["mean_acceptance_length"] == 3.0
    assert res["draft_acceptance_rate_pct"] == pytest.approx(66.667, abs=1e-3)
    assert res["per_pos_accepted"] == {"0": 90.0, "1": 70.0, "2": 40.0}
    assert res["per_pos_acceptance_rate_pct"] == {"0": 90.0, "1": 70.0, "2": 40.0}
    assert res["per_pos_sum_matches_total"] is True

    # Negative delta (server restart) must yield None rather than negative tau.
    reset_res = specdec_metrics_from_deltas(after, before)
    assert reset_res["mean_acceptance_length"] is None
    assert reset_res["draft_acceptance_rate_pct"] is None


def test_load_specdec_dataset_random_and_local_speed(tmp_path):
    rand_items = load_specdec_dataset("random", random_isl=128, limit=5)
    assert len(rand_items) == 5
    assert all(len(it.turns) == 1 for it in rand_items)
    assert rand_items[0].turns[0] != rand_items[1].turns[0]

    # Local parquet SPEED-Bench split
    split_dir = tmp_path / "qualitative"
    split_dir.mkdir()
    table = pa.table({
        "question_id": ["q1", "q2"],
        "category": ["coding", "math"],
        "turns": [["Write quicksort.", "Analyze complexity."], ["Solve x^2=4."]],
    })
    pq.write_table(table, split_dir / "test.parquet")
    items = load_specdec_dataset("speed", dataset_path=str(tmp_path), speed_split="qualitative")
    assert len(items) == 2
    assert items[0].category == "coding"
    assert len(items[0].turns) == 2

    # Unresolved TURNS_PLACEHOLDER must fail closed.
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(
        json.dumps({"question_id": "bad1", "category": "coding", "turns": ["TURNS_PLACEHOLDER"]})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="TURNS_PLACEHOLDER"):
        load_specdec_dataset("speed", dataset_path=str(bad_file), speed_split="qualitative")


def test_specdec_runner_end_to_end_against_stub_server(tmp_path):
    state = {"drafts": 0, "draft_tokens": 0, "accepted": 0, "p0": 0, "p1": 0, "p2": 0}
    lock = threading.Lock()

    class StubHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "stub-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/metrics":
                with lock:
                    p = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
                    lines = [
                        f'vllm:spec_decode_num_drafts_total{{m="s"}} {state["drafts"]}',
                        f'vllm:spec_decode_num_draft_tokens_total{{m="s"}} {state["draft_tokens"]}',
                        f'vllm:spec_decode_num_accepted_tokens_total{{m="s"}} {state["accepted"]}',
                        f'{p}{{position="0"}} {state["p0"]}',
                        f'{p}{{position="1"}} {state["p1"]}',
                        f'{p}{{position="2"}} {state["p2"]}',
                    ]
                    text = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(text)))
                self.end_headers()
                self.wfile.write(text)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with lock:
                state["drafts"] += 10
                state["draft_tokens"] += 30
                state["accepted"] += 18
                state["p0"] += 9
                state["p1"] += 6
                state["p2"] += 3

            chunks = [
                {"choices": [{"delta": {"content": "Hello "}}]},
                {"choices": [{"delta": {"content": "world"}}]},
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 16}},
            ]
            payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            raw = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        ds_file = tmp_path / "mt.jsonl"
        ds_file.write_text(
            "\n".join([
                json.dumps({"prompt_id": "1", "category": "coding", "prompt": ["Turn 1", "Turn 2"]}),
                json.dumps({"prompt_id": "2", "category": "math", "prompt": ["Solve 2+2"]}),
            ]) + "\n",
            encoding="utf-8",
        )
        cfg = BenchmarkConfig(
            remote_endpoint=f"http://127.0.0.1:{port}/v1",
            results_dir=str(tmp_path / "out"),
            specdec=True,
            specdec_algorithm="mtp",
            specdec_draft_length=3,
            specdec_dataset="mtbench",
            specdec_dataset_path=str(ds_file),
            specdec_concurrency=2,
            specdec_warmup=1,
            specdec_max_output_tokens=64,
        )
        model = ModelConfig(name="stub-model", short_name="stub-model", hf_model_id="stub-model")
        res = SpecDecBenchmarkRunner(cfg).run(model)

        assert res["benchmark_type"] == "specdec"
        assert res["failed"] is False
        assert res["metrics_available"] is True
        assert res["num_conversations"] == 2
        assert res["overall"]["num_turns"] == 3
        assert res["overall"]["total_output_tokens"] == 48
        assert res["overall"]["mean_acceptance_length"] == pytest.approx(2.8, abs=1e-3)
        assert res["overall"]["draft_acceptance_rate_pct"] == pytest.approx(60.0, abs=1e-3)
        assert res["overall"]["per_pos_sum_matches_total"] is True
        assert set(res["per_category"]) == {"coding", "math"}
        assert (tmp_path / "out" / "specdec_stub-model.json").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_web_specdec_schema_argv_and_validation():
    spec = JobSpec(
        mode="specdec",
        models=["org/model"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/model",
        specdec_algorithm="mtp",
        draft_length=3,
        specdec_dataset="mtbench",
        specdec_concurrency=4,
        specdec_verify_golden=True,
    )
    argv = build_argv(spec)
    assert "--specdec-only" in argv
    assert "--specdec-algorithm=mtp" in argv
    assert "--draft-length" in argv and argv[argv.index("--draft-length") + 1] == "3"
    assert "--specdec-concurrency" in argv and argv[argv.index("--specdec-concurrency") + 1] == "4"
    assert "--specdec-verify-golden" in argv
    assert validate_job_spec(spec) == []

    bad_spec = JobSpec(
        mode="specdec",
        models=["org/model"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/model",
        specdec_algorithm="eagle3",
        draft_length=3,
    )
    errs = validate_job_spec(bad_spec)
    assert any("--draft-model is required" in e for e in errs)


def test_compute_specdec_speedup():
    from gbench.runners.specdec import compute_specdec_speedup

    sp = compute_specdec_speedup(
        {"output_tok_s": 100.0, "tpot_p50_ms": 10.0, "e2e_p50_ms": 2000.0, "ttft_p50_ms": 40.0},
        {"output_tok_s": 180.0, "tpot_p50_ms": 5.0, "e2e_p50_ms": 1000.0, "ttft_p50_ms": 44.0},
    )
    assert sp["output_tok_s_speedup"] == 1.8
    assert sp["tpot_p50_speedup"] == 2.0
    assert sp["e2e_p50_speedup"] == 2.0
    assert sp["ttft_p50_ratio"] == 1.1


def test_paired_managed_baseline_and_specdec_run(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from gbench.core.config import BenchmarkConfig
    from gbench.core.models import ModelConfig
    from gbench.runners.specdec import SpecDecBenchmarkRunner

    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm="mtp",
        specdec_draft_model="test/m-assistant",
        specdec_draft_length=4,
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    seen_cfgs = []

    def fake_start(model_cfg, spec_cfg):
        seen_cfgs.append(spec_cfg)
        return MagicMock(), "http://127.0.0.1:8000/v1", 8000

    async def fake_exec(base_url, model_id, items, **kw):
        is_base = len(seen_cfgs) == 1
        return {
            "overall": {
                "output_tok_s": 100.0 if is_base else 175.0,
                "tpot_p50_ms": 10.0 if is_base else 5.5,
                "e2e_p50_ms": 2000.0 if is_base else 1100.0,
                "ttft_p50_ms": 40.0,
                "mean_acceptance_length": None if is_base else 2.2,
                "num_drafts": None if is_base else 40,
            },
            "per_category": {},
            "num_conversations": len(items),
            "metrics_available": not is_base,
        }

    monkeypatch.setattr(runner, "_start_managed_vllm_server", fake_start)
    monkeypatch.setattr(runner, "_stop_managed_server", lambda p: None)
    monkeypatch.setattr(runner, "_execute_workload", fake_exec)
    monkeypatch.setattr(
        "gbench.runners.specdec._endpoint.resolve_served_model",
        lambda *a, **k: "test/m",
    )

    res = runner.run(ModelConfig(name="m", short_name="m", hf_model_id="test/m"))
    assert len(seen_cfgs) == 2
    assert seen_cfgs[0] is None
    assert seen_cfgs[1] == {
        "method": "mtp",
        "num_speculative_tokens": 4,
        "model": "test/m-assistant",
    }
    assert res["specdec_config"]["paired_baseline"] is True
    assert res["baseline"]["overall"]["output_tok_s"] == 100.0
    assert res["speedup"]["output_tok_s_speedup"] == 1.75


def test_multi_gamma_and_multi_concurrency_sweep(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from gbench.core.config import BenchmarkConfig
    from gbench.core.models import ModelConfig
    from gbench.runners.specdec import SpecDecBenchmarkRunner

    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm="mtp",
        specdec_draft_model="test/m-assistant",
        specdec_draft_length=4,
        specdec_draft_lengths=[4, 5],
        specdec_concurrency=1,
        specdec_concurrencies=[1, 4],
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    launches = []

    def fake_start(model_cfg, spec_cfg):
        launches.append(spec_cfg)
        return MagicMock(), "http://127.0.0.1:8000/v1", 8000

    async def fake_exec(base_url, model_id, items, **kw):
        conc = kw["concurrency"]
        cur = launches[-1]
        gamma = 0 if cur is None else cur["num_speculative_tokens"]
        tok_s = 100.0 * conc * (1.0 if gamma == 0 else (1.8 if gamma == 4 else 1.9))
        return {
            "overall": {
                "output_tok_s": tok_s,
                "tpot_p50_ms": 10.0 / (1.0 if gamma == 0 else 1.8),
                "e2e_p50_ms": 1000.0 / (1.0 if gamma == 0 else 1.8),
                "ttft_p50_ms": 30.0,
                "mean_acceptance_length": None if gamma == 0 else (2.5 if gamma == 4 else 2.7),
                "num_drafts": None if gamma == 0 else 40,
            },
            "per_category": {},
            "num_conversations": len(items),
            "metrics_available": gamma > 0,
        }

    monkeypatch.setattr(runner, "_start_managed_vllm_server", fake_start)
    monkeypatch.setattr(runner, "_stop_managed_server", lambda p: None)
    monkeypatch.setattr(runner, "_execute_workload", fake_exec)
    monkeypatch.setattr(
        "gbench.runners.specdec._endpoint.resolve_served_model",
        lambda *a, **k: "test/m",
    )

    res = runner.run(ModelConfig(name="m", short_name="m", hf_model_id="test/m"))
    # 1 baseline server + 2 gamma servers (4 and 5), reusing each across concurrencies [1, 4]
    assert len(launches) == 3
    assert launches[0] is None
    assert launches[1]["num_speculative_tokens"] == 4
    assert launches[2]["num_speculative_tokens"] == 5
    assert len(res["runs"]) == 4
    pairs = [(r["draft_length"], r["concurrency"]) for r in res["runs"]]
    assert pairs == [(4, 1), (4, 4), (5, 1), (5, 4)]
    assert res["runs"][0]["speedup"]["output_tok_s_speedup"] == 1.8
    assert res["runs"][2]["speedup"]["output_tok_s_speedup"] == 1.9


def test_resolve_specdec_algorithm_from_vllm_and_strict_fallback(monkeypatch):
    import sys
    import types
    from gbench.runners.specdec import resolve_specdec_algorithm_from_vllm

    def _install_fake_vllm(detected_method):
        fake_model_mod = types.ModuleType("vllm.config.model")
        fake_parallel_mod = types.ModuleType("vllm.config.parallel")
        fake_spec_mod = types.ModuleType("vllm.config.speculative")

        class FakeMC:
            def __init__(self, **kw):
                self.kw = kw

        class FakePC:
            def __init__(self, **kw):
                self.kw = kw

        class FakeSC:
            def __init__(self, **kw):
                self.kw = kw
                self.method = detected_method

        fake_model_mod.ModelConfig = FakeMC
        fake_parallel_mod.ParallelConfig = FakePC
        fake_spec_mod.SpeculativeConfig = FakeSC
        monkeypatch.setitem(sys.modules, "vllm.config.model", fake_model_mod)
        monkeypatch.setitem(sys.modules, "vllm.config.parallel", fake_parallel_mod)
        monkeypatch.setitem(sys.modules, "vllm.config.speculative", fake_spec_mod)

    _install_fake_vllm("mtp")
    assert resolve_specdec_algorithm_from_vllm("org/target", "org/assistant", draft_length=4) == "mtp"

    _install_fake_vllm("draft_model")
    with pytest.raises(ValueError, match="did not match draft model"):
        resolve_specdec_algorithm_from_vllm("org/target", "org/unrecognized", draft_length=4)

    _install_fake_vllm(None)
    with pytest.raises(ValueError, match="did not match draft model"):
        resolve_specdec_algorithm_from_vllm("org/target", "org/unrecognized", draft_length=4)


def test_specdec_runner_autodetects_algorithm_without_flag(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm=None,
        specdec_draft_model="test/m-assistant",
        specdec_draft_length=4,
        specdec_draft_lengths=[4, 5],
        specdec_concurrency=1,
        specdec_concurrencies=[1],
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    launches = []

    monkeypatch.setattr(
        "gbench.runners.specdec.resolve_specdec_algorithm_from_vllm",
        lambda **kw: "mtp",
    )

    def fake_start(model_cfg, spec_cfg):
        launches.append(spec_cfg)
        return MagicMock(), "http://127.0.0.1:8000/v1", 8000

    async def fake_exec(base_url, model_id, items, **kw):
        cur = launches[-1]
        gamma = 0 if cur is None else cur["num_speculative_tokens"]
        return {
            "overall": {
                "output_tok_s": 100.0 if gamma == 0 else 185.0,
                "tpot_p50_ms": 10.0 if gamma == 0 else 5.4,
                "e2e_p50_ms": 1000.0 if gamma == 0 else 540.0,
                "ttft_p50_ms": 30.0,
                "mean_acceptance_length": None if gamma == 0 else 2.6,
                "num_drafts": None if gamma == 0 else 40,
            },
            "per_category": {},
            "num_conversations": len(items),
            "metrics_available": gamma > 0,
        }

    monkeypatch.setattr(runner, "_start_managed_vllm_server", fake_start)
    monkeypatch.setattr(runner, "_stop_managed_server", lambda p: None)
    monkeypatch.setattr(runner, "_execute_workload", fake_exec)
    monkeypatch.setattr(
        "gbench.runners.specdec._endpoint.resolve_served_model",
        lambda *a, **k: "test/m",
    )

    res = runner.run(ModelConfig(name="m", short_name="m", hf_model_id="test/m"))
    assert res["specdec_config"]["algorithm"] == "mtp"
    assert res["specdec_config"]["draft_lengths"] == [4, 5]
    assert len(launches) == 3
    assert launches[0] is None
    assert launches[1] == {"method": "mtp", "num_speculative_tokens": 4, "model": "test/m-assistant"}
    assert launches[2] == {"method": "mtp", "num_speculative_tokens": 5, "model": "test/m-assistant"}


def test_specdec_runner_cancels_before_server_launch_on_unmatched_draft(monkeypatch, tmp_path):
    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm=None,
        specdec_draft_model="test/unknown-draft",
        specdec_draft_length=4,
        specdec_draft_lengths=[4, 5],
        specdec_concurrency=1,
        specdec_concurrencies=[1],
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    started = []

    def fail_detect(**kw):
        raise ValueError("vLLM did not match draft model")

    monkeypatch.setattr(
        "gbench.runners.specdec.resolve_specdec_algorithm_from_vllm",
        fail_detect,
    )
    monkeypatch.setattr(
        runner,
        "_start_managed_vllm_server",
        lambda *a, **k: started.append(True),
    )

    with pytest.raises(ValueError, match="did not match draft model"):
        runner.run(ModelConfig(name="m", short_name="m", hf_model_id="test/m"))
    assert started == []


def test_specdec_start_server_port_error_tp_size_and_list_serve_args(monkeypatch, tmp_path):
    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm="mtp",
        specdec_draft_model="org/draft",
        specdec_tp_size=None,
        tensor_parallel_size=4,
        num_gpus=1,
        vllm_serve_args=["--enforce-eager", "--enable-prefix-caching"],
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="m", short_name="m", hf_model_id="test/m")

    # Bug #9: resolve_server_port returning (None, reason) must raise RuntimeError(reason).
    monkeypatch.setattr(
        "gbench.runners.specdec.resolve_server_port",
        lambda: (None, "port 8000 already in use"),
    )
    with pytest.raises(RuntimeError, match="port 8000 already in use"):
        runner._start_managed_vllm_server(model, None)

    # Bugs #4 & #7: tensor_parallel_size and list[str] vllm_serve_args must be forwarded cleanly.
    captured = {}

    class _FakeProc:
        def poll(self):
            return None

    class _FakeResp:
        status_code = 200

    monkeypatch.setattr(
        "gbench.runners.specdec.resolve_server_port",
        lambda: (18123, "auto"),
    )
    monkeypatch.setattr(
        "gbench.runners.specdec.subprocess.Popen",
        lambda cmd, **kw: captured.setdefault("cmd", list(cmd)) and _FakeProc(),
    )
    monkeypatch.setattr(
        "gbench.runners.specdec.requests.get",
        lambda *a, **kw: _FakeResp(),
    )
    proc, base_url, port = runner._start_managed_vllm_server(model, None)
    assert port == 18123
    assert base_url == "http://127.0.0.1:18123/v1"
    cmd = captured["cmd"]
    tp_idx = cmd.index("--tensor-parallel-size")
    assert cmd[tp_idx + 1] == "4"
    assert "--enforce-eager" in cmd
    assert "--enable-prefix-caching" in cmd
    proc._gbench_log_fh.close()


def test_specdec_server_env_uses_selected_gpus_and_falls_back_to_config_gpus(monkeypatch, tmp_path):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)

    # 1. selected_gpus (UUIDs) wins over config.gpus.
    cfg = BenchmarkConfig(
        specdec=True,
        selected_gpus=["GPU-uuid-1"],
        gpus="0",
        num_gpus=1,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    gpu_ids = runner._resolve_server_gpus(1)
    assert gpu_ids == ["GPU-uuid-1"]
    env = runner._server_env(gpu_ids)
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-uuid-1"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"

    # 2. Direct Python construction with config.gpus as str, list[int], list[str].
    for raw_gpus, tp, expected in (
        ("1", 1, ["1"]),
        ("1,2", 2, ["1", "2"]),
        ([1, 2], 2, ["1", "2"]),
        (["0,1"], 2, ["0", "1"]),
    ):
        r = SpecDecBenchmarkRunner(BenchmarkConfig(specdec=True, gpus=raw_gpus, num_gpus=tp))
        g = r._resolve_server_gpus(tp)
        assert g == expected
        e = r._server_env(g)
        assert e["CUDA_VISIBLE_DEVICES"] == ",".join(expected)

    # 3. Inherited shell CUDA_VISIBLE_DEVICES preserved when both selected_gpus and gpus are None.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    r_env = SpecDecBenchmarkRunner(BenchmarkConfig(specdec=True, num_gpus=1))
    g_env = r_env._resolve_server_gpus(1)
    assert g_env is None
    assert r_env._server_env(g_env)["CUDA_VISIBLE_DEVICES"] == "3"


def test_specdec_server_gpu_cardinality_fewer_raises_and_more_slices(monkeypatch):
    # Fewer selected GPUs than tp_size fails fast.
    r_few = SpecDecBenchmarkRunner(BenchmarkConfig(specdec=True, selected_gpus=["GPU-1"]))
    with pytest.raises(ValueError, match="requires tensor_parallel_size=2"):
        r_few._resolve_server_gpus(2)

    # More selected GPUs than tp_size slices to first tp_size.
    r_many = SpecDecBenchmarkRunner(
        BenchmarkConfig(specdec=True, selected_gpus=["GPU-0", "GPU-1", "GPU-2"])
    )
    assert r_many._resolve_server_gpus(2) == ["GPU-0", "GPU-1"]

    # Empty CUDA_VISIBLE_DEVICES="" fails fast.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    r_empty = SpecDecBenchmarkRunner(BenchmarkConfig(specdec=True))
    with pytest.raises(ValueError, match="0 GPUs visible"):
        r_empty._resolve_server_gpus(1)

    # Inherited CUDA_VISIBLE_DEVICES with > tp_size slices cleanly.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert r_empty._resolve_server_gpus(1) == ["2"]


def test_specdec_server_env_and_workload_api_key_parity(monkeypatch):
    from gbench.runners.eval_suites.base import endpoint_auth_headers

    runner = SpecDecBenchmarkRunner(BenchmarkConfig(specdec=True, selected_gpus=["GPU-1"]))

    # Placeholder VLLM_API_KEY must be removed from server env and not sent by client.
    monkeypatch.setenv("VLLM_API_KEY", "EMPTY")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env = runner._server_env(["GPU-1"])
    assert "VLLM_API_KEY" not in env
    assert runner.server_key_enforced is False
    assert endpoint_auth_headers() == {}

    # Whitespace-padded real VLLM_API_KEY stripped identically and wins over OPENAI_API_KEY.
    monkeypatch.setenv("VLLM_API_KEY", "  sk-real-vllm-key  ")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-personal-openai-key")
    env2 = runner._server_env(["GPU-1"])
    assert env2["VLLM_API_KEY"] == "sk-real-vllm-key"
    assert runner.server_key_enforced is True
    assert endpoint_auth_headers() == {"Authorization": "Bearer sk-real-vllm-key"}


def test_specdec_server_process_group_tracking_and_signal_cleanup(monkeypatch, tmp_path):
    cfg = BenchmarkConfig(
        specdec=True,
        selected_gpus=["GPU-1"],
        num_gpus=1,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="m", short_name="m", hf_model_id="test/m")

    popen_kwargs = {}
    tracked = []
    stopped = []

    class _FakeProc:
        pid = 424242

        def poll(self):
            return None

    monkeypatch.setattr("gbench.runners.specdec.resolve_server_port", lambda: (18222, "auto"))
    monkeypatch.setattr(
        "gbench.runners.specdec.subprocess.Popen",
        lambda cmd, **kw: popen_kwargs.update(kw) or _FakeProc(),
    )
    monkeypatch.setattr("gbench.runners.specdec._process_groups.track", tracked.append)
    monkeypatch.setattr(
        "gbench.runners.specdec._process_groups.stop_group",
        lambda p, grace_s=10.0: stopped.append((p.pid, grace_s)),
    )
    monkeypatch.setattr(
        "gbench.runners.specdec.requests.get",
        lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c during boot")),
    )

    with pytest.raises(KeyboardInterrupt):
        runner._start_managed_vllm_server(model, None)

    assert popen_kwargs.get("start_new_session") is True
    assert popen_kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-1"
    assert len(tracked) == 1 and tracked[0].pid == 424242
    assert stopped and stopped[0][0] == 424242
    assert (tmp_path / "logs" / "specdec_server_m_baseline.log").exists()


def test_extract_vllm_crash_summary_v1_enginecore_prefixed_tb_before_wrapper_and_noise():
    from gbench.runners.specdec import extract_vllm_crash_summary

    enginecore_tb = "\n".join(
        [
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498] EngineCore failed to start.",
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498] Traceback (most recent call last):",
            '(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498]   File "/opt/vllm/v1/engine/core.py", line 1480, in run_engine_core',
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498]     engine_core = EngineCoreProc(*args, **kwargs)",
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498] ValueError: Free memory on device cuda:0 (4.1/79.2 GiB) is less than desired GPU memory utilization (0.9).",
        ]
    )
    wrapper_and_noise = "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "/opt/vllm/entrypoints/openai/api_server.py", line 900, in build_async_engine_client',
            "    async with build_async_engine_client_from_engine_args(...) as client:",
            "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {'EngineCore_DP0': 1}",
        ]
        + [f"multiprocessing.resource_tracker: There appear to be {i} leaked semaphore objects" for i in range(40)]
    )
    full_log = "INFO 12-16 14:21:55 [cli.py:10] Starting server\n" + enginecore_tb + "\n" + wrapper_and_noise
    summary = extract_vllm_crash_summary(full_log)
    assert "Free memory on device cuda:0" in summary
    assert "Engine core initialization failed. See root cause above." not in summary
    assert "leaked semaphore" not in summary


def test_extract_vllm_crash_summary_chained_pydantic_and_non_traceback_cases():
    from gbench.runners.specdec import extract_vllm_crash_summary

    # Chained exception + Pydantic multi-line ValidationError (both bare and vLLM-prefixed).
    chained = "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "/a.py", line 1, in load',
            "    parse()",
            "KeyError: 'bad_key'",
            "",
            "During handling of the above exception, another exception occurred:",
            "",
            "Traceback (most recent call last):",
            '  File "/b.py", line 2, in validate',
            "    SpecConfig(**cfg)",
            "pydantic_core._pydantic_core.ValidationError: 1 validation error for SpecConfig",
            "  method",
            "    Input should be 'mtp' [type=literal_error, input_value='bogus']",
        ]
    )
    s1 = extract_vllm_crash_summary(chained)
    assert "KeyError: 'bad_key'" in s1
    assert "Input should be 'mtp'" in s1

    prefixed_pydantic = "\n".join(
        [
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498] Traceback (most recent call last):",
            '(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498]   File "/b.py", line 2, in validate',
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498]     SpecConfig(**cfg)",
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498] pydantic_core._pydantic_core.ValidationError: 1 validation error for SpecConfig",
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498]   method",
            "(EngineCore_DP0 pid=123) ERROR 12-16 14:22:01 [core.py:1498]     Input should be 'mtp' [type=literal_error, input_value='bogus']",
        ]
    )
    s1_pref = extract_vllm_crash_summary(prefixed_pydantic)
    assert "Input should be 'mtp'" in s1_pref

    # Non-traceback argparse / NCCL / ANSI + tqdm carriage return noise.
    no_tb = (
        "\x1b[32mLoading weights: 10%|█| 1/10 [00:01<00:09, 1.0it/s]\r"
        "Loading weights: 100%|██████████| 10/10 [00:10<00:00, 1.0it/s]\x1b[0m\n"
        "vllm serve: error: unrecognized arguments: --bogus-flag\n"
    )
    s2 = extract_vllm_crash_summary(no_tb)
    assert "\x1b[" not in s2
    assert "unrecognized arguments: --bogus-flag" in s2

    # Silent SIGKILL fallback keeps last non-noise progress stage.
    silent = "INFO Loading checkpoint shards\nINFO Initializing KV cache\n"
    s3 = extract_vllm_crash_summary(silent)
    assert "Initializing KV cache" in s3


def test_specdec_server_crash_and_timeout_persist_logs_and_redact_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_API_KEY", "sk-super-secret-token-12345678")
    cfg = BenchmarkConfig(
        specdec=True,
        selected_gpus=["GPU-1"],
        num_gpus=1,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="m", short_name="m", hf_model_id="test/m")

    class _CrashingProc:
        pid = 515151
        returncode = -9

        def poll(self):
            return -9

    def fake_popen(cmd, **kw):
        kw["stdout"].write(
            "(EngineCore_DP0 pid=1) ERROR 12-16 14:22:01 [core.py:1] Traceback (most recent call last):\n"
            '(EngineCore_DP0 pid=1) ERROR 12-16 14:22:01 [core.py:1]   File "x.py", line 1, in f\n'
            "(EngineCore_DP0 pid=1) ERROR 12-16 14:22:01 [core.py:1] RuntimeError: boom with sk-super-secret-token-12345678\n"
        )
        kw["stdout"].flush()
        return _CrashingProc()

    monkeypatch.setattr("gbench.runners.specdec.resolve_server_port", lambda: (18223, "auto"))
    monkeypatch.setattr("gbench.runners.specdec.subprocess.Popen", fake_popen)
    monkeypatch.setattr("gbench.runners.specdec._process_groups.track", lambda p: None)
    monkeypatch.setattr("gbench.runners.specdec._process_groups.stop_group", lambda p, grace_s=10.0: None)

    with pytest.raises(RuntimeError) as exc_info:
        runner._start_managed_vllm_server(model, {"method": "mtp", "num_speculative_tokens": 4})

    msg = str(exc_info.value)
    log_file = tmp_path / "logs" / "specdec_server_m_mtp_g4.log"
    assert log_file.exists()
    assert "SIGKILL" in msg and "OOM-killed" in msg
    assert str(log_file) in msg
    assert "RuntimeError: boom" in msg
    assert "sk-super-secret-token-12345678" not in msg
    assert len(msg) <= 2000

    # 2. Realistic 15-frame EngineCore OOM traceback must stay <= 2000 chars so
    #    cli._pillar_failure (msg[:2000]) preserves the terminal OOM exception line!
    #    Also exercise total_params_b=None (must not TypeError in server_startup_timeout).
    model_none_params = ModelConfig(name="m2", short_name="m2", hf_model_id="test/m2")
    model_none_params.total_params_b = None  # type: ignore[assignment]

    def fake_popen_15frames(cmd, **kw):
        frames = [
            "(EngineCore_DP0 pid=1) ERROR 12-16 14:22:01 [core.py:1498] Traceback (most recent call last):"
        ]
        for idx in range(15):
            frames.append(
                f'(EngineCore_DP0 pid=1) ERROR 12-16 14:22:01 [core.py:1498]   File "/opt/vllm/v1/engine/layer_{idx}.py", line {100 + idx}, in init_step_{idx}'
            )
            frames.append(
                f"(EngineCore_DP0 pid=1) ERROR 12-16 14:22:01 [core.py:1498]     run_very_long_engine_initialization_helper_step_{idx}(arg_a=1, arg_b=2)"
            )
        frames.append(
            "(EngineCore_DP0 pid=1) ERROR 12-16 14:22:01 [core.py:1498] ValueError: Free memory on device cuda:0 (4.1/79.2 GiB) is less than desired GPU memory utilization (0.9)."
        )
        kw["stdout"].write("\n".join(frames) + "\n")
        kw["stdout"].flush()
        return _CrashingProc()

    monkeypatch.setattr("gbench.runners.specdec.subprocess.Popen", fake_popen_15frames)
    with pytest.raises(RuntimeError) as exc_15:
        runner._start_managed_vllm_server(model_none_params, None)
    msg_15 = str(exc_15.value)
    assert len(msg_15) <= 2000
    assert "ValueError: Free memory on device cuda:0" in msg_15[:2000]

    # 3. TimeoutError branch: persists log, stops process group, closes log_fh, redacts secrets.
    stopped_pids = []
    monkeypatch.setattr(
        "gbench.runners.specdec._process_groups.stop_group",
        lambda p, grace_s=10.0: stopped_pids.append(p.pid),
    )

    class _HangingProc:
        pid = 616161
        returncode = None

        def poll(self):
            return None

    hanging_holders = {}

    def fake_popen_hang(cmd, **kw):
        kw["stdout"].write("INFO Loading weights with sk-super-secret-token-12345678\n")
        kw["stdout"].flush()
        p = _HangingProc()
        hanging_holders["proc"] = p
        hanging_holders["fh"] = kw["stdout"]
        return p

    monkeypatch.setattr("gbench.runners.specdec.subprocess.Popen", fake_popen_hang)
    ticks = iter([0.0, 999999.0])
    monkeypatch.setattr("gbench.runners.specdec.time.monotonic", lambda: next(ticks, 999999.0))

    with pytest.raises(TimeoutError) as exc_to:
        runner._start_managed_vllm_server(model, None)
    to_msg = str(exc_to.value)
    assert len(to_msg) <= 2000
    assert "specdec_server_m_baseline.log" in to_msg
    assert "INFO Loading weights" in to_msg
    assert "sk-super-secret-token-12345678" not in to_msg
    assert 616161 in stopped_pids
    assert hanging_holders["fh"].closed is True


def test_specdec_runner_autodetect_tp_size_trust_remote_code_and_provenance(monkeypatch, tmp_path):
    from gbench.core.models import ModelFormat
    from gbench.core.scaffold import Pillar, build_condition

    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm=None,
        specdec_draft_model="org/draft-mtp",
        specdec_draft_lengths=[4],
        specdec_concurrencies=[1],
        specdec_dataset="random",
        specdec_limit=1,
        specdec_warmup=0,
        specdec_no_baseline=True,
        tensor_parallel_size=2,
        num_gpus=2,
        eval_thinking=True,
        vllm_serve_args=["--trust-remote-code"],
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="org/target", short_name="target", hf_model_id="org/target")

    detect_calls = []

    def fake_detect(**kw):
        detect_calls.append(kw)
        return "mtp"

    monkeypatch.setattr("gbench.runners.specdec.resolve_specdec_algorithm_from_vllm", fake_detect)
    monkeypatch.setattr(runner, "_start_managed_vllm_server", lambda m, s: (None, "http://127.0.0.1:18224/v1", 18224))
    monkeypatch.setattr(runner, "_stop_managed_server", lambda p: None)
    monkeypatch.setattr("gbench.runners.specdec._endpoint.resolve_served_model", lambda *a, **kw: "org/target")

    captured_thinking = []

    async def fake_exec(**kw):
        captured_thinking.append(kw.get("thinking"))
        return {
            "overall": {
                "output_tok_s": 50.0,
                "ttft_p50_ms": 10.0,
                "tpot_p50_ms": 20.0,
                "num_drafts": 12,
            },
            "per_category": {},
            "num_conversations": 1,
            "metrics_available": True,
        }

    monkeypatch.setattr(runner, "_execute_workload", fake_exec)
    res = runner.run(model, serving_format=ModelFormat.HF)

    assert len(detect_calls) == 1
    assert detect_calls[0]["tensor_parallel_size"] == 2
    assert detect_calls[0]["trust_remote_code"] is True
    assert captured_thinking == [True]
    assert res["specdec_config"]["thinking"] is True

    # Provenance must match the RESOLVED algorithm ("mtp"), NOT algorithm=None.
    import copy

    cfg_mtp = copy.copy(cfg)
    cfg_mtp.specdec_algorithm = "mtp"
    expected_cond = build_condition(Pillar.SPECDEC, model, ModelFormat.HF, config=cfg_mtp)
    unres_cond = build_condition(Pillar.SPECDEC, model, ModelFormat.HF, config=cfg)
    assert res["scaffold_id"] == expected_cond.scaffold.scaffold_id
    assert res["scaffold_id"] != unres_cond.scaffold.scaffold_id
    assert res["subject_id"] == expected_cond.subject.subject_id
    assert isinstance(res["gbench"], dict) and "commit" in res["gbench"]

    on_disk = json.loads((tmp_path / "specdec_org_target.json").read_text(encoding="utf-8"))
    assert on_disk["scaffold_id"] == res["scaffold_id"]
    assert on_disk["subject_id"] == res["subject_id"]


def test_specdec_runner_stamps_remote_format_subject_id(monkeypatch, tmp_path):
    from gbench.core.models import ModelFormat
    from gbench.core.scaffold import Pillar, build_condition

    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        remote_endpoint="http://127.0.0.1:18225/v1",
        specdec_dataset="random",
        specdec_limit=1,
        specdec_warmup=0,
        specdec_no_baseline=True,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="org/target", short_name="target", hf_model_id="org/target")
    monkeypatch.setattr("gbench.runners.specdec._endpoint.resolve_served_model", lambda *a, **kw: "org/target")

    async def fake_exec(**kw):
        return {
            "overall": {"output_tok_s": 50.0, "ttft_p50_ms": 10.0, "tpot_p50_ms": 20.0},
            "per_category": {},
            "num_conversations": 1,
            "metrics_available": False,
        }

    monkeypatch.setattr(runner, "_execute_workload", fake_exec)
    res = runner.run(model)

    cond_remote = build_condition(Pillar.SPECDEC, model, ModelFormat.REMOTE, config=cfg)
    cond_hf = build_condition(Pillar.SPECDEC, model, ModelFormat.HF, config=cfg)
    assert res["subject_id"] == cond_remote.subject.subject_id
    assert res["subject_id"] != cond_hf.subject.subject_id
    assert res["scaffold_id"] == cond_remote.scaffold.scaffold_id


def test_cli_tp_size_and_ep_size_validation():
    from gbench.cli import _flag_range_errors
    import types

    errs = _flag_range_errors(types.SimpleNamespace(tp_size=0, ep_size=-1))
    assert any("--tp-size" in e for e in errs)
    assert any("--ep-size" in e for e in errs)


def test_gcs_sync_compare_runs_specdec_uses_record_scaffold_id(tmp_path):
    from gbench.web.gcs_sync import GcsSyncManager

    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    base_rec = {
        "benchmark_type": "specdec",
        "model": "gemma-4-E2B-it",
        "model_short": "gemma-4-E2B-it",
        "format": "hf",
        "scaffold_id": "sc_11111111",
        "subject_id": "sb_37560700",
        "gbench": {"commit": "abc1234", "dirty": False},
        "overall": {"output_tok_s": 100.0},
    }
    for run_id, sc_id in (
        ("12-16-010000", "sc_11111111"),
        ("12-16-020000", "sc_11111111"),
        ("12-16-030000", "sc_22222222"),
    ):
        d = res_dir / run_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(
            json.dumps({"models": [{**base_rec, "scaffold_id": sc_id}], "failures": []}),
            encoding="utf-8",
        )

    cmp_same = mgr.compare_runs(["12-16-010000", "12-16-020000"])
    assert cmp_same["comparable"] is True
    assert cmp_same["scaffold_ids"] == ["sc_11111111"]
    cmp_diff = mgr.compare_runs(["12-16-010000", "12-16-030000"])
    assert cmp_diff["comparable"] is False
    assert "scaffold_id" in cmp_diff["divergences"]





class _PrefixCacheStub:
    """An OpenAI-compatible server with a prefix cache keyed on cache_salt, like vLLM's.

    Prefill time is proportional to the uncached prompt words, so a warm cache shows up in TTFT.
    `requests` holds every payload with the words it queried and the words the cache served.
    `metrics` is what /metrics exposes: "all", "no_prefix_cache" (counters missing) or None (404).
    """

    BLOCK = 4
    PREFILL_S = 0.001   # per uncached prompt word

    def __init__(self, owned_by="vllm", metrics="all"):
        stub = self
        self.requests, self._cache, self._lock = [], set(), threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def _send(self, status, body, ctype="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send(200, json.dumps(
                        {"data": [{"id": "stub-model", "owned_by": owned_by}]}).encode())
                elif self.path == "/metrics" and metrics:
                    lines = [f"vllm:spec_decode_num_drafts_total {len(stub.requests)}"]
                    if metrics == "all":
                        lines += [f'vllm:prefix_cache_{k}_total{{engine="0"}} '
                                  f"{sum(r[k] for r in stub.requests)}" for k in ("hits", "queries")]
                    self._send(200, "\n".join(lines).encode(), "text/plain")
                else:
                    self._send(404, b"")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                words = " ".join(m["content"] for m in body["messages"]).split()
                time.sleep((len(words) - stub._lookup(body, words)) * stub.PREFILL_S)
                chunks = [{"choices": [{"delta": {"content": "ok "}}]}] * 4 + [
                    {"choices": [], "usage": {"prompt_tokens": len(words), "completion_tokens": 4}}]
                self._send(200, "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode()
                           + b"data: [DONE]\n\n", "text/event-stream")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def _lookup(self, body, words):
        with self._lock:
            hits = 0
            for end in range(self.BLOCK, len(words) + 1, self.BLOCK):
                key = (body.get("cache_salt"), tuple(words[:end]))
                if key in self._cache:
                    hits = end
                self._cache.add(key)
            self.requests.append({"payload": body, "hits": hits, "queries": len(words)})
            return hits

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()

    def salts(self):
        return [r["payload"].get("cache_salt") for r in self.requests]


_CONVERSATIONS = 8
_TURNS = 2 * _CONVERSATIONS


def _run_sweep(stub, tmp_path, concurrencies, warmup=0):
    """The real runner over two-turn conversations that share no opening words."""
    ds_file = tmp_path / "mt.jsonl"
    ds_file.write_text("".join(
        json.dumps({"prompt_id": str(c), "category": "qa", "prompt": [
            " ".join(f"c{c}w{w}" for w in range(60)), f"follow up {c}"]}) + "\n"
        for c in range(_CONVERSATIONS)), encoding="utf-8")
    cfg = BenchmarkConfig(
        remote_endpoint=stub.url, results_dir=str(tmp_path / "out"), specdec=True,
        specdec_dataset="mtbench", specdec_dataset_path=str(ds_file),
        specdec_concurrencies=concurrencies, specdec_warmup=warmup,
        specdec_max_output_tokens=4,
    )
    model = ModelConfig(name="stub-model", short_name="stub-model", hf_model_id="stub-model")
    return SpecDecBenchmarkRunner(cfg).run(model)


def test_each_concurrency_point_sends_its_own_cache_salt(tmp_path):
    with _PrefixCacheStub() as stub:
        _run_sweep(stub, tmp_path, [1, 4])
        _run_sweep(stub, tmp_path, [1, 4])      # a repeat against a still-warm server
    salts = stub.salts()
    points = [set(salts[i:i + _TURNS]) for i in range(0, len(salts), _TURNS)]
    assert len(points) == 4
    # one salt per point, both turns of every conversation included
    assert all(len(p) == 1 and None not in p for p in points)
    assert len(set.union(*points)) == 4


def test_non_vllm_server_gets_no_cache_salt(tmp_path):
    with _PrefixCacheStub(owned_by="sglang") as stub:
        _run_sweep(stub, tmp_path, [1, 4], warmup=2)
    assert len(stub.requests) == 2 * (_TURNS + 2)
    assert all("cache_salt" not in r["payload"] for r in stub.requests)


def test_sweep_order_does_not_change_a_points_result(tmp_path):
    seen = {}
    for order in ([1, 4], [4, 1]):
        with _PrefixCacheStub() as stub:
            res = _run_sweep(stub, tmp_path, order)
        for i, run in enumerate(res["runs"]):
            reqs = stub.requests[i * _TURNS:(i + 1) * _TURNS]
            seen[tuple(order), run["concurrency"]] = (
                sum(r["hits"] for r in reqs), sum(r["queries"] for r in reqs), run["overall"])
    for conc in (1, 4):
        first, second = seen[(1, 4), conc], seen[(4, 1), conc]
        assert first[:2] == second[:2]
        # turn 2 still reuses the 60 opening words of its own conversation, and nothing else
        assert first[0] == 60 * _CONVERSATIONS
        ttfts = sorted(s[2]["ttft_p95_ms"] for s in (first, second))
        assert ttfts[0] > 0.5 * ttfts[1]        # a warm cache makes this about 10x
    for order in ((1, 4), (4, 1)):              # the real effect of concurrency stays
        assert (seen[order, 4][2]["output_tok_s"] > 1.5 * seen[order, 1][2]["output_tok_s"])


def test_warmup_cannot_warm_the_measured_prompts(tmp_path):
    warmup = 2
    with _PrefixCacheStub() as stub:
        _run_sweep(stub, tmp_path, [1, 4], warmup=warmup)
    size = warmup + _TURNS
    assert len(stub.requests) == 2 * size
    salts = set()
    for i in range(0, len(stub.requests), size):
        warm, measured = stub.requests[i:i + warmup], stub.requests[i + warmup:i + size]
        # warmup sends the first measured prompts, unchanged
        assert [r["payload"]["messages"][0]["content"].split()[0] for r in warm] == ["c0w0", "c1w0"]
        warm_salts = {r["payload"].get("cache_salt") for r in warm}
        measured_salts = {r["payload"].get("cache_salt") for r in measured}
        assert len(warm_salts) == len(measured_salts) == 1
        salts |= warm_salts | measured_salts
        assert sum(r["hits"] for r in warm) == 0
        # first turns are all cold; second turns still reuse their own conversation
        by_turn = {n: {r["hits"] for r in measured if len(r["payload"]["messages"]) == n}
                   for n in (1, 3)}
        assert by_turn == {1: {0}, 3: {60}}
    assert len(salts) == 4 and None not in salts    # warmup and measured, per point


_CACHE_FIELDS = ("prefix_cache_hits", "prefix_cache_queries", "prefix_cache_hit_rate_pct")


def test_prefix_cache_counters_are_each_points_own(tmp_path):
    warmup = 2
    with _PrefixCacheStub() as stub:
        res = _run_sweep(stub, tmp_path, [1, 4], warmup=warmup)
    size = warmup + _TURNS
    for i, run in enumerate(res["runs"]):
        measured = stub.requests[i * size + warmup:(i + 1) * size]
        hits, queries = (sum(r[k] for r in measured) for k in ("hits", "queries"))
        assert hits > 0
        assert [run["overall"][k] for k in _CACHE_FIELDS] == [
            hits, queries, round(100.0 * hits / queries, 3)]
    assert res["specdec_config"]["cache_salt_sent"] is True
    assert "specdec_payload3" in res["methodology_version"]


@pytest.mark.parametrize("metrics", ["no_prefix_cache", None])
def test_missing_prefix_cache_counters_are_null_not_zero(tmp_path, metrics):
    with _PrefixCacheStub(metrics=metrics) as stub:
        res = _run_sweep(stub, tmp_path, [1])
    assert res["status"] == "success"
    assert res["overall"]["num_turns"] == _TURNS
    assert [res["overall"][k] for k in _CACHE_FIELDS] == [None, None, None]


@pytest.mark.parametrize("before,after,expected", [
    ((10, 100), (10, 150), (0.0, 50.0, 0.0)),       # a measured zero stays a zero
    ((10, 100), (10, 100), (0.0, 0.0, None)),       # no queries: no rate
    ((10, 100), (2, 20), (None, None, None)),       # counters reset by a server restart
])
def test_prefix_cache_metrics_edges(before, after, expected):
    from gbench.runners.specdec import _prefix_cache_metrics

    def snap(v):
        return {"prefix_cache_hits": float(v[0]), "prefix_cache_queries": float(v[1])}

    assert tuple(_prefix_cache_metrics(snap(before), snap(after)).values()) == expected


def test_managed_baseline_and_specdec_points_are_isolated_too(tmp_path, monkeypatch):
    cfg = BenchmarkConfig(
        results_dir=str(tmp_path), specdec=True, specdec_algorithm="mtp",
        specdec_dataset="random", specdec_random_isl=32, specdec_limit=2,
        specdec_concurrencies=[1, 2], specdec_warmup=1, specdec_max_output_tokens=4,
    )
    runner = SpecDecBenchmarkRunner(cfg)
    with _PrefixCacheStub() as stub:
        monkeypatch.setattr(
            runner, "_start_managed_vllm_server", lambda *a: (None, stub.url, 0))
        res = runner.run(
            ModelConfig(name="stub-model", short_name="stub-model", hf_model_id="stub-model"))
    # (baseline + specdec) x 2 concurrencies, each with a warmup and a measured salt
    assert len(set(stub.salts())) == 8 and None not in stub.salts()
    for run in res["runs"]:
        for overall in (run["overall"], run["baseline"]["overall"]):
            assert overall["prefix_cache_hits"] == 0
            assert overall["prefix_cache_queries"] > 0


def _run_workload(categories, concurrency, reply):
    """_execute_workload on one single-turn conversation per category, against a local stub that
    calls reply(i) before it answers conversation i."""
    from gbench.runners.specdec import SpecDecPromptItem

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply(int(body["messages"][0]["content"]))
            chunks = [{"choices": [{"delta": {"content": "Hi"}}]},
                      {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 16}}]
            raw = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(raw.encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        items = [SpecDecPromptItem(item_id=str(i), category=cat, turns=[str(i)])
                 for i, cat in enumerate(categories)]
        return asyncio.run(SpecDecBenchmarkRunner(BenchmarkConfig())._execute_workload(
            f"http://127.0.0.1:{server.server_port}/v1", "m", items, concurrency=concurrency,
            max_output_tokens=16, temperature=0.0, warmup_requests=0, timeout_s=60))
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("conversations, concurrency", [(4, 1), (4, 4), (4, 64), (12, 8)])
def test_the_only_category_is_as_fast_as_the_run(conversations, concurrency):
    res = _run_workload(["coding"] * conversations, concurrency,
                        lambda i: time.sleep(0.05 * (1 + i % 3)))
    assert res["overall"]["total_output_tokens"] == 16 * conversations
    assert res["per_category"]["coding"]["output_tok_s"] == pytest.approx(
        res["overall"]["output_tok_s"], rel=1e-3)


def test_category_times_add_up_to_the_run_and_keep_their_order():
    res = _run_workload(["fast", "slow"] * 3, 64, lambda i: time.sleep(0.4 if i % 2 else 0.1))
    fast, slow = res["per_category"]["fast"], res["per_category"]["slow"]
    assert fast["wall_time_s"] + slow["wall_time_s"] == pytest.approx(
        res["overall"]["wall_time_s"], abs=0.002)
    assert fast["output_tok_s"] > res["overall"]["output_tok_s"] > slow["output_tok_s"]


def test_more_than_100_streams_run_at_once():
    everyone = threading.Barrier(110)       # no reply until all 110 requests have arrived
    res = _run_workload(["coding"] * 110, 110, lambda i: everyone.wait(timeout=20))
    assert res["overall"]["total_output_tokens"] == 16 * 110
