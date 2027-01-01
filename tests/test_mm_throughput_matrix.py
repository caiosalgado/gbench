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

"""Offline throughput workload and artifact tests with a fake engine."""

import json
import sys
from pathlib import Path

import pytest

from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig, ModelFormat
from gbench.runners import throughput
from gbench.utils.log_manager import LogManager


@pytest.fixture
def offline_runner(tmp_path, monkeypatch):
    monkeypatch.setenv("GBENCH_RESULTS_DIR", str(tmp_path))
    log_manager = LogManager(tmp_path)
    config = BenchmarkConfig(
        input_lengths=[128, 512],
        output_lengths=[64],
        batch_sizes=[1, 4],
        num_prompts_throughput=2,
        num_iterations=1,
    )
    config.log_manager = log_manager
    runner = throughput.ThroughputBenchmarkRunner(config)
    model = ModelConfig(
        name="org/vlm", short_name="vlm", hf_model_id="org/vlm"
    )
    monkeypatch.setattr(runner, "_wait_for_gpu_memory", lambda: None)
    monkeypatch.setattr(
        runner, "_mm_image_tokens", lambda *_: (64, "processor")
    )
    monkeypatch.setattr(runner, "_operator_engine_args", lambda: ([], []))
    monkeypatch.setattr(throughput, "vllm_cli", lambda: ["vllm"])
    monkeypatch.setattr(throughput, "vllm_engine_record", lambda: {})
    monkeypatch.setattr(throughput, "tpu_host", lambda: None)
    monkeypatch.setitem(sys.modules, "vllm.benchmarks.datasets.datasets", None)
    try:
        yield runner, model, log_manager.results_dir
    finally:
        log_manager.release_run_lock()


def fake_mm_engine(
    monkeypatch, runner, *, fail_input=None, elapsed_times=(1.0,)
):
    calls = []

    def run(cmd, timeout):
        def value(flag):
            return cmd[cmd.index(flag) + 1]

        text_len = int(value("--random-input-len"))
        output_len = int(value("--random-output-len"))
        prompts = int(value("--num-prompts"))
        images = int(value("--random-mm-base-items-per-request"))
        elapsed = elapsed_times[len(calls) % len(elapsed_times)]
        calls.append((text_len, output_len, prompts))
        stdout = f"fake engine call {len(calls)}"
        if text_len == fail_input:
            return 1, stdout, "synthetic engine failure"
        tokens = prompts * (text_len + images * 64 + output_len)
        Path(value("--output-json")).write_text(
            json.dumps(
                {
                    "elapsed_time": elapsed,
                    "total_num_tokens": tokens,
                    "tokens_per_second": tokens / elapsed,
                }
            ),
            encoding="utf-8",
        )
        return 0, stdout, ""

    monkeypatch.setattr(runner, "_run_offline_subprocess", run)
    return calls


@pytest.mark.parametrize(
    ("inputs", "outputs", "expected"),
    [
        ([128, 512], [64], [(128, 64), (512, 64)]),
        ([512, 128], [64], [(512, 64), (128, 64)]),
        ([128], [64, 32], [(128, 64), (128, 32)]),
        (
            [128, 512, 128],
            [64, 32, 64],
            [(128, 64), (128, 32), (512, 64), (512, 32)],
        ),
    ],
)
def test_mm_sweeps_unique_workloads_in_requested_order(
    offline_runner, monkeypatch, inputs, outputs, expected
):
    runner, model, run_dir = offline_runner
    runner.config.input_lengths = inputs
    runner.config.output_lengths = outputs
    calls = fake_mm_engine(monkeypatch, runner)

    rows = runner.run_all(model, ModelFormat.HF, multimodal=True)

    assert calls == [(i, o, 2) for i, o in expected]
    assert [
        (row["input_length_nominal"], row["output_length"]) for row in rows
    ] == expected
    files = sorted((run_dir / "performance").glob("throughput_*.json"))
    assert [path.name for path in files] == sorted(
        f"throughput_vlm_hf_inmm{i}_out{o}_b1.json" for i, o in expected
    )
    for path in files:
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved in rows
        assert saved["batch_size"] == "N/A"
        assert saved["run_fingerprint"]["multimodal"] is True


def test_clamped_mm_inputs_keep_separate_artifacts_and_iterations(
    offline_runner, monkeypatch
):
    runner, model, run_dir = offline_runner
    runner.config.max_model_len = (
        544  # 544 - 4 * 64 image tokens - 64 output - 128 = 96
    )
    runner.config.num_iterations = 2
    calls = fake_mm_engine(
        monkeypatch, runner, elapsed_times=(1.0, 2.0, 2.0, 4.0)
    )

    rows = runner.run_all(model, ModelFormat.HF, multimodal=True)

    assert calls == [(96, 64, 2)] * 4
    assert [row["input_length_nominal"] for row in rows] == [128, 512]
    assert [row["input_length"] for row in rows] == [352, 352]
    assert [row["num_iterations"] for row in rows] == [2, 2]
    assert [row["output_tokens_per_second_mean"] for row in rows] == [
        96.0,
        48.0,
    ]
    for offset, (nominal, row) in enumerate(zip((128, 512), rows)):
        artifact = (
            run_dir
            / "performance"
            / f"throughput_vlm_hf_inmm{nominal}_out64_b1.json"
        )
        assert json.loads(artifact.read_text(encoding="utf-8")) == row
        for iteration in (1, 2):
            name = f"throughput_vlm_hf_inmm{nominal}_out64_bna_iter{iteration}"
            log = run_dir / "logs" / f"{name}.log"
            assert (
                f"fake engine call {2 * offset + iteration}\n"
                in log.read_text(encoding="utf-8")
            )


def test_mm_failure_does_not_discard_next_workload(
    offline_runner, monkeypatch
):
    runner, model, run_dir = offline_runner
    calls = fake_mm_engine(monkeypatch, runner, fail_input=128)

    failed, succeeded = runner.run_all(model, ModelFormat.HF, multimodal=True)

    assert calls == [(128, 64, 2), (512, 64, 2)]
    assert failed["failure_kind"] == "harness"
    assert failed["input_length"] == 128
    assert "synthetic engine failure" in failed["error"]
    assert succeeded["input_length_nominal"] == 512
    assert [
        path.name for path in (run_dir / "performance").glob("*.json")
    ] == ["throughput_vlm_hf_inmm512_out64_b1.json"]
    assert "synthetic engine failure" in (
        run_dir / "logs" / "throughput_vlm_hf_inmm128_out64_bna_iter1.log"
    ).read_text(encoding="utf-8")


def test_text_throughput_preserves_workloads_and_paths(
    offline_runner, monkeypatch
):
    runner, model, run_dir = offline_runner
    calls = []

    def run(
        _model,
        _format,
        input_length,
        output_length,
        batch_size,
        num_prompts,
        dataset,
    ):
        calls.append(
            (input_length, output_length, batch_size, num_prompts, dataset)
        )
        return {"output_tokens_per_second": 64.0}

    monkeypatch.setattr(runner, "run", run)
    rows = runner.run_all(model, ModelFormat.HF)

    assert calls == [(128, 64, 1, 2, "random"), (512, 64, 1, 2, "random")]
    assert [row["batch_size"] for row in rows] == ["N/A", "N/A"]
    assert sorted(
        path.name for path in (run_dir / "performance").glob("*.json")
    ) == [
        "throughput_vlm_hf_in128_out64_b1.json",
        "throughput_vlm_hf_in512_out64_b1.json",
    ]
