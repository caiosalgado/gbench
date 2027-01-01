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

"""Tests for gbench.web.progress and /api/jobs progress telemetry."""

import json
import sys

import pytest
from fastapi.testclient import TestClient

from gbench.core.config import GpuInfo
from gbench.runners.evals import builtin_all_suites
from gbench.web.app import create_app
from gbench.web.db import JobDatabase
from gbench.web.gcs_sync import GcsSyncManager
from gbench.web.progress import ProgressTracker
from gbench.web.queue_manager import QueueManager
from gbench.web.schemas import JobSpec


def test_perf_text_only_deterministic_total_and_phases(tmp_path):
    run_dir = tmp_path / "run-1"
    perf_dir = run_dir / "performance"
    perf_dir.mkdir(parents=True)

    spec = JobSpec(
        mode="performance",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        text_only=True,
        batch_sizes=[1, 4],
        campaigns=["chat-like", "decode-heavy"],
    )
    tracker = ProgressTracker(spec, run_dir)
    snap = tracker.snapshot()
    # Per campaign: 2 serving + 1 throughput + 1 stress = 4; x2 campaigns = 8
    assert snap.total == 8
    assert snap.completed == 0
    assert snap.unit == "configs"

    tracker.feed_line(
        "Running serving benchmarks (text) - campaign: chat-like..."
    )
    tracker.feed_line("Starting vLLM server for google/gemma-4-E4B-it (hf)")
    assert "serving" in (tracker.snapshot().phase or "")
    assert "starting vLLM server" in (tracker.snapshot().phase or "")

    tracker.feed_line("Waiting for server to be ready...")
    assert "waiting for server" in (tracker.snapshot().phase or "")

    tracker.feed_line("Benchmark [██░] 2/3 starting...")
    assert "iter 2/3" in (tracker.snapshot().phase or "")

    (perf_dir / "serve_gemma_hf_chat-like_b1.json").write_text("{}")
    (perf_dir / "serve_gemma_hf_chat-like_b4.json").write_text("{}")
    assert tracker.snapshot().completed == 2

    tracker.feed_line(
        "Running stress test (finding max sustainable throughput) "
        "- campaign: decode-heavy..."
    )
    tracker.feed_line("Sweep rep 2/3 (8 client procs)")
    assert tracker.snapshot().phase == "stress · decode-heavy · rep 2/3"

    tracker.feed_line("Certifying the median repeat's bracket [4, 8]")
    assert "certifying median" in (tracker.snapshot().phase or "")

    (perf_dir / "stress_gemma_hf_decode-heavy_text.json").write_text("{}")
    assert tracker.snapshot().completed == 3

    tracker.mark_completed()
    done = tracker.snapshot()
    assert done.completed == 8
    assert done.total == 8
    assert done.phase is None


def test_perf_mm_indeterminate_until_metadata_or_stdout(tmp_path):
    run_dir = tmp_path / "run-mm"
    run_dir.mkdir(parents=True)

    local_spec = JobSpec(
        mode="performance",
        models=["google/gemma-4-E4B-it"],
        num_gpus=1,
        batch_sizes=[1],
        serving_only=True,
    )
    tracker = ProgressTracker(local_spec, run_dir)
    assert tracker.snapshot().total is None

    # Metadata reveals MM support -> serving text + serving MM = 2 configs
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_metadata": [
                    {
                        "id": "google/gemma-4-E4B-it",
                        "supports_multimodal": True,
                    }
                ]
            }
        )
    )
    assert tracker.snapshot().total == 2

    # Remote probe resolves MM dynamically via stdout
    remote_spec = JobSpec(
        mode="performance",
        models=["gemma-4"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
        batch_sizes=[1, 2],
    )
    t_remote_mm = ProgressTracker(remote_spec)
    assert t_remote_mm.snapshot().total is None
    t_remote_mm.feed_line(
        "Remote model gemma-4 (gemma-4) supports multimodal requests."
    )
    # Remote skips throughput: serving (2 text + 2 mm) + stress (1 text + 1 mm)
    assert t_remote_mm.snapshot().total == 6

    t_remote_txt = ProgressTracker(remote_spec)
    t_remote_txt.feed_line(
        "gemma-4 does not support multimodal, skipping multimodal benchmarks"
    )
    # Serving (2 text) + stress (1 text) = 3
    assert t_remote_txt.snapshot().total == 3


def test_perf_personal_and_throughput_no_midrun_overcount(tmp_path):
    run_dir = tmp_path / "run-tp"
    perf_dir = run_dir / "performance"
    perf_dir.mkdir(parents=True)

    personal_spec = JobSpec(
        mode="performance",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
        personal=True,
        text_only=True,
    )
    assert ProgressTracker(personal_spec).snapshot().total == 1

    tp_spec = JobSpec(
        mode="performance",
        models=["m"],
        num_gpus=1,
        text_only=True,
        throughput_only=True,
        preset="default",
        num_iterations=3,
        input_lengths=[128, 512],
        output_lengths=[128],
    )
    tracker = ProgressTracker(tp_spec, run_dir)
    assert tracker.snapshot().total == 2

    # Even if throughput_*.json is written on disk mid-run, never count it!
    (perf_dir / "throughput_m_hf_in128_out128_b1.json").write_text("{}")
    assert tracker.snapshot().completed == 0

    tracker.feed_line("Running throughput benchmarks (text)...")
    tracker.feed_line("Iteration 1/3")
    tracker.feed_line(
        "Results: 12.10 req/s, 6100.00 total tok/s, 1500.00 output tok/s"
    )
    assert tracker.snapshot().completed == 0

    tracker.feed_line("Iteration 2/3")
    tracker.feed_line(
        "Results: 12.20 req/s, 6150.00 total tok/s, 1510.00 output tok/s"
    )
    assert tracker.snapshot().completed == 0

    tracker.feed_line("Iteration 3/3")
    tracker.feed_line(
        "Results: 12.30 req/s, 6200.00 total tok/s, 1520.00 output tok/s"
    )
    assert tracker.snapshot().completed == 1

    # Second config completes on final iteration
    tracker.feed_line("Iteration 1/3")
    tracker.feed_line(
        "Results: 8.10 req/s, 5100.00 total tok/s, 1000.00 output tok/s"
    )
    tracker.feed_line("Iteration 2/3")
    tracker.feed_line(
        "Results: 8.20 req/s, 5150.00 total tok/s, 1010.00 output tok/s"
    )
    tracker.feed_line("Iteration 3/3")
    tracker.feed_line(
        "Results: 8.30 req/s, 5200.00 total tok/s, 1020.00 output tok/s"
    )
    assert tracker.snapshot().completed == 2

    # Crash-recovered tracker (no stdout history): interim throughput_*.json
    # without run_fingerprint is ignored; finalized ones are counted.
    (perf_dir / "throughput_m_hf_in512_out128_b1.json").write_text(
        json.dumps({"run_fingerprint": {"engine": "vllm-bench-throughput"}})
    )
    recovered = ProgressTracker(tp_spec, run_dir)
    assert recovered.snapshot().completed == 1
    (perf_dir / "throughput_m_hf_in128_out128_b1.json").write_text(
        json.dumps({"run_fingerprint": {"engine": "vllm-bench-throughput"}})
    )
    assert recovered.snapshot().completed == 2


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            {
                "multimodal_only": True,
                "throughput_only": True,
                "input_lengths": [128, 512, 128],
                "output_lengths": [64, 32, 64],
            },
            4,
        ),
        (
            {
                "throughput_only": True,
                "input_lengths": [128, 512, 128],
                "output_lengths": [64, 32, 64],
            },
            8,
        ),
        (
            {
                "throughput_only": True,
                "campaigns": ["chat-like", "decode-heavy"],
            },
            4,
        ),
        (
            {
                "remote_endpoint": "http://127.0.0.1:18000/v1",
                "tokenizer": "org/m",
                "input_lengths": [128, 512],
                "output_lengths": [64, 32],
                "no_stress_test": True,
            },
            4,  # Only the 2 serving batch sizes in each modality.
        ),
    ],
)
def test_mm_throughput_planned_total(options, expected):
    spec = JobSpec(
        mode="performance",
        models=["m"],
        num_gpus=1,
        batch_sizes=[1, 4],
        **options,
    )
    tracker = ProgressTracker(spec)
    assert tracker.snapshot().total is None
    tracker.feed_line("Remote model m (m) supports multimodal requests.")
    assert tracker.snapshot().total == expected


@pytest.mark.parametrize("first_input_tag", ["mm128", "img"])
def test_mm_throughput_progress_recovers_finalized_artifacts(
    tmp_path, first_input_tag
):
    run_dir = tmp_path / "run"
    perf_dir = run_dir / "performance"
    perf_dir.mkdir(parents=True)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {"model_metadata": [{"id": "m", "supports_multimodal": True}]}
        ),
        encoding="utf-8",
    )
    spec = JobSpec(
        mode="performance",
        models=["m"],
        num_gpus=1,
        multimodal_only=True,
        throughput_only=True,
        input_lengths=[128, 512],
        output_lengths=[64],
    )
    first = perf_dir / f"throughput_m_hf_in{first_input_tag}_out64_b1.json"
    second = perf_dir / "throughput_m_hf_inmm512_out64_b1.json"
    first.write_text("{}", encoding="utf-8")
    tracker = ProgressTracker(spec, run_dir)
    assert tracker.snapshot().total == 2
    assert tracker.snapshot().completed == 0

    tracker.feed_line("Running throughput benchmarks (multimodal)...")
    tracker.feed_line("MM iteration 1/1")
    tracker.feed_line("output_tokens_per_second: 70.0")
    for path, nominal in ((first, 128), (second, 512)):
        path.write_text(
            json.dumps(
                {
                    "run_fingerprint": {"multimodal": True},
                    "input_length_nominal": nominal,
                }
            ),
            encoding="utf-8",
        )
        expected = 1 if path == first else 2
        assert (
            tracker.snapshot().completed == expected
        )  # A log and its artifact count once.
        assert ProgressTracker(spec, run_dir).snapshot().completed == expected

    detail = GcsSyncManager(tmp_path).get_run_detail("run")
    assert set(detail["files"]) >= {
        f"performance/{first.name}",
        f"performance/{second.name}",
    }
    assert {row["input_length_nominal"] for row in detail["results"]} == {
        128,
        512,
    }


def test_evals_serial_pool_and_preflight(tmp_path):
    run_dir = tmp_path / "run-evals"
    run_dir.mkdir(parents=True)

    preflight_spec = JobSpec(
        mode="evals",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
        evals=["mmlu"],
        max_output_tokens=1024,
        preflight=True,
    )
    assert ProgressTracker(preflight_spec).snapshot().total is None

    all_spec = JobSpec(
        mode="evals",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
        evals=[],
        max_output_tokens=1024,
    )
    assert ProgressTracker(all_spec).snapshot().total == len(
        builtin_all_suites()
    )

    serial_spec = JobSpec(
        mode="evals",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
        evals=["mmlu", "gsm8k"],
        max_output_tokens=1024,
    )
    serial = ProgressTracker(serial_spec, run_dir)
    assert serial.snapshot().total == 2
    assert serial.snapshot().unit == "suites"
    serial.feed_line("Running eval: MMLU against http://127.0.0.1:18000/v1")
    assert serial.snapshot().phase == "MMLU"
    serial.feed_line("Eval [MMLU]:  42%|████      | 50/120 [00:10<00:14]")
    assert serial.snapshot().phase == "MMLU · 50/120"
    serial.feed_line(
        "INFO [mmlu] progress: 60/120 (50.0%) | elapsed 30s | 2.00/s | eta 30s"
    )
    assert serial.snapshot().phase == "MMLU \u00b7 60/120"
    serial.feed_line(
        "[mmlu] progress: 60/120 (50.0%) | elapsed 30s | 2.00/s | eta 30s\r"
        "Eval [MMLU]:  75%|####  | 90/120 [00:45<00:15]"
    )
    assert serial.snapshot().phase == "MMLU \u00b7 90/120"
    serial.feed_line(
        "[mmlu] progress: 120/120 (100.0%) | elapsed 60s | 2.00/s | eta 0s"
    )
    assert serial.snapshot().phase == "MMLU \u00b7 120/120"
    assert serial.snapshot().completed == 0
    (run_dir / "eval_mmlu_m_remote-endpoint.json").write_text("{}")
    assert serial.snapshot().completed == 1

    pool_spec = JobSpec(
        mode="evals",
        models=["m"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
        evals=["mmlu", "gsm8k"],
        max_output_tokens=1024,
        parallel_suites=2,
    )
    pool = ProgressTracker(pool_spec)
    assert pool.snapshot().total == 2
    pool.feed_line("[pool] mmlu started (pid 123, 0 running beside it)")
    pool.feed_line(
        "[mmlu] progress: 60/120 (50.0%) | elapsed 30s | 2.00/s | eta 30s"
    )
    assert pool.snapshot().phase == "pool · mmlu"
    assert pool.snapshot().completed == 0
    pool.feed_line("[pool] mmlu finished: exit 0 after 12 s")
    assert pool.snapshot().completed == 1


def test_golden_and_quality_progress():
    golden_default = JobSpec(
        mode="golden",
        models=["m1", "m2"],
        remote_endpoint="http://127.0.0.1:18000/v1",
        tokenizer="google/gemma-4-E4B-it",
    )
    gt = ProgressTracker(golden_default)
    assert gt.snapshot().total == 98
    assert gt.snapshot().unit == "tasks"
    gt.feed_line(
        "Running Golden Set evaluation for m1 (12 tasks) against http://..."
    )
    assert gt.snapshot().total == 24
    assert gt.snapshot().completed == 0
    gt.feed_line("Golden Set FAIL for m1: 10/12 applicable cases passed")
    assert gt.snapshot().completed == 12
    gt.feed_line("Golden Set PASS for m2: 12/12 applicable cases passed")
    assert gt.snapshot().completed == 24

    gt_cap = ProgressTracker(
        JobSpec(
            mode="golden",
            models=["m1", "m2"],
            golden_track="capability",
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
        )
    )
    assert gt_cap.snapshot().total == 66

    gt_api = ProgressTracker(
        JobSpec(
            mode="golden",
            models=["m1", "m2"],
            golden_track="api_contract",
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
        )
    )
    assert gt_api.snapshot().total == 32

    q_indet = ProgressTracker(
        JobSpec(
            mode="quality",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
        )
    )
    assert q_indet.snapshot().total is None
    assert q_indet.snapshot().unit == "scenarios"
    q_indet.feed_line("Performing quality runner preflight checks...")
    assert q_indet.snapshot().phase == "preflight"
    q_indet.feed_line("Setting up gemmaclaw at https://... (ref: main)")
    assert q_indet.snapshot().phase == "setting up gemmaclaw"
    q_indet.feed_line("Building the quality image gbench-quality:abc")
    assert q_indet.snapshot().phase == "building quality image"
    q_indet.feed_line("Running gemmaclaw suite (container c1): ...")
    assert q_indet.snapshot().phase == "running gemmaclaw suite"
    q_indet.feed_line("QA suite summary: ok")
    assert q_indet.snapshot().phase == "summarizing QA suite"
    q_indet.feed_line(
        "Quality benchmark complete: Pass rate=80.0% (8/10 scenarios passed)"
    )
    snap_q = q_indet.snapshot()
    assert snap_q.completed == 10
    assert snap_q.total is None

    q_known = ProgressTracker(
        JobSpec(
            mode="quality",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
            scenarios=["s1", "s2", "s3"],
        )
    )
    assert q_known.snapshot().total == 3
    q_known.feed_line(
        "Quality benchmark complete: Pass rate=100.0% (3/3 scenarios passed)"
    )
    assert q_known.snapshot().completed == 3


def test_api_jobs_returns_progress_for_queued_and_finished_jobs(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    db = JobDatabase(tmp_path / "app.db")
    gcs = GcsSyncManager(results_dir=results_dir, db=db)

    script = (
        "import pathlib, sys; "
        "d = pathlib.Path(sys.argv[1]); "
        "p = d / 'performance'; "
        "p.mkdir(parents=True, exist_ok=True); "
        "print(f'Results directory: {d}', flush=True); "
        "print('Running serving benchmarks (text)...', flush=True); "
        "(p / 'serve_m_remote-endpoint_b1.json').write_text('{}'); "
    )
    qm = QueueManager(
        db=db,
        results_dir=results_dir,
        gpu_provider=lambda: [GpuInfo(0, "GPU-000", 80.0, 79.0, ())],
        port_checker=lambda p: True,
        process_cmd_prefix=[sys.executable, "-c", script],
        gcs_sync=gcs,
    )
    app = create_app(
        results_dir=results_dir,
        db=db,
        queue_manager=qm,
        gcs_sync=gcs,
        auth_token="bootstrap-secret-token-1234567890",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    headers = {
        "Authorization": "Bearer bootstrap-secret-token-1234567890"
    }

    with client:
        pause_res = client.post("/api/queue/pause", headers=headers)
        assert pause_res.status_code == 200
        queued_resp = client.post(
            "/api/jobs",
            headers=headers,
            json={
                "spec": {
                    "mode": "performance",
                    "models": ["m"],
                    "remote_endpoint": "http://127.0.0.1:18000/v1",
                    "tokenizer": "google/gemma-4-E4B-it",
                    "text_only": True,
                    "batch_sizes": [1, 4],
                }
            },
        )
        assert queued_resp.status_code == 201
        queued_job = queued_resp.json()
        # 2 serving + 1 stress = 3 planned configs even while queued
        assert queued_job["progress"] == {
            "completed": 0,
            "total": 3,
            "phase": None,
            "unit": "configs",
        }

        jobs_list = client.get("/api/jobs", headers=headers).json()["jobs"]
        assert jobs_list[0]["progress"]["total"] == 3

        # Also verify indeterminate MM queued job stays total=None
        mm_resp = client.post(
            "/api/jobs",
            headers=headers,
            json={
                "spec": {
                    "mode": "performance",
                    "models": ["m"],
                    "remote_endpoint": "http://127.0.0.1:18000/v1",
                    "tokenizer": "google/gemma-4-E4B-it",
                    "text_only": False,
                }
            },
        )
        assert mm_resp.status_code == 201
        assert mm_resp.json()["progress"]["total"] is None
        assert mm_resp.json()["progress"]["completed"] == 0

        # Cancel queued jobs, enqueue a job with explicit run_dir arg, resume
        mm_id = mm_resp.json()["id"]
        assert (
            client.post(
                f"/api/jobs/{queued_job['id']}/cancel", headers=headers
            ).status_code
            == 200
        )
        assert (
            client.post(f"/api/jobs/{mm_id}/cancel", headers=headers)
            .status_code
            == 200
        )
        # Re-create a job with explicit run_dir arg so script writes inside it
        spec_run = JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
            text_only=True,
            batch_sizes=[1],
        )
        j_run = db.create_job(
            spec_run,
            [str(results_dir / "run-live")],
            str(results_dir),
        )
        resume_res = client.post("/api/queue/resume", headers=headers)
        assert resume_res.status_code == 200

        import time

        deadline = time.monotonic() + 5.0
        final_job = None
        while time.monotonic() < deadline:
            r = client.get(f"/api/jobs/{j_run['id']}", headers=headers)
            assert r.status_code == 200
            if r.json()["status"] == "succeeded":
                final_job = r.json()
                break
            time.sleep(0.03)
        assert final_job is not None
        assert final_job["progress"] == {
            "completed": 2,
            "total": 2,
            "phase": None,
            "unit": "configs",
        }


def _specdec_tracker(run_dir, models=("org/model-a", "org/model-b")):
    spec = JobSpec(mode="specdec", models=list(models), num_gpus=1)
    tracker = ProgressTracker(spec)
    tracker.set_run_dir(run_dir)
    return tracker


def _write_artifact(run_dir, text):
    path = run_dir / "specdec_org_model-a.json"
    path.write_text(text, encoding="utf-8")


def test_specdec_counts_models_and_recovers_from_artifacts(tmp_path):
    tracker = _specdec_tracker(tmp_path)
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    (tmp_path / "eval_mmlu_model-a.json").write_text("{}", encoding="utf-8")
    snap = tracker.snapshot()
    assert (snap.completed, snap.total, snap.unit) == (0, 2, "models")

    for line, phase in [
        ("Running Speculative Decoding / MTP benchmark...", "running specdec"),
        (
            "Auto-detected speculative decoding algorithm 'eagle3'",
            "detected eagle3",
        ),
        ("Launching managed vLLM server for specdec", "starting vLLM server"),
        ("specdec for org/model-a failed: OOM", "starting vLLM server"),
    ]:
        tracker.feed_line(line)
        assert tracker.snapshot().phase == phase
    assert tracker.snapshot().completed == 0

    # A finished artifact counts even if its log line was never seen.
    _write_artifact(tmp_path, json.dumps({"benchmark_type": "specdec"}))
    assert _specdec_tracker(tmp_path).snapshot().completed == 1

    for _ in range(5):
        tracker.feed_line("Saved specdec results to /tmp/specdec_x.json")
    snap = tracker.snapshot()
    assert snap.completed <= snap.total

    remote = JobSpec(
        mode="specdec",
        models=[],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/model-a",
    )
    assert ProgressTracker(remote).snapshot().total == 1


def test_specdec_repeated_save_line_counts_once(tmp_path):
    tracker = _specdec_tracker(tmp_path)
    for _ in range(2):
        tracker.feed_line("Saved specdec results to /tmp/specdec_x.json")
    assert tracker.snapshot().completed == 1


def test_specdec_unreadable_artifact_is_not_counted(tmp_path):
    _write_artifact(tmp_path, "{bad")
    assert _specdec_tracker(tmp_path).snapshot().completed == 0
