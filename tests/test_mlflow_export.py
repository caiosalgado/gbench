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

"""Tests for the standalone serving summary exporter."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from examples.mlflow_export import export
from gbench.mcp_server.metrics import record_metrics

SERVING = {
    "benchmark_type": "serving",
    "model": "small",
    "format": "hf",
    "campaign": "trial",
    "batch_size": 1,
    "input_length": 128,
    "output_length": 32,
    "output_throughput_mean": 30.5,
    "request_throughput": 2.5,
    "median_ttft_ms": 12,
    "p99_ttft_ms": 23,
    "median_tpot_ms_mean": 4,
    "completed_requests": 7,
    "failed_requests": 1,
    "scaffold_id": "sc_12345678",
    "subject_id": "sb_12345678",
    "methodology_version": "payload1.reporting2",
}


def summary(tmp_path, *records):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"models": records, "failures": [SERVING]}))
    return [str(path), "--experiment", "trial"]


@pytest.fixture
def client(monkeypatch):
    factory = Mock()
    monkeypatch.setitem(
        sys.modules, "mlflow", SimpleNamespace(MlflowClient=factory)
    )
    client = factory.return_value
    client.get_experiment_by_name.return_value = None
    client.create_experiment.return_value = "42"
    client.create_run.side_effect = [
        SimpleNamespace(info=SimpleNamespace(run_id=name))
        for name in ("first", "second")
    ]
    return client


def test_mixed_summary(tmp_path, client, capsys):
    args = summary(
        tmp_path,
        SERVING,
        dict(SERVING, benchmark_type="serving_multimodal", batch_size=4),
        dict(SERVING, benchmark_type="throughput"),
        dict(SERVING, status="error"),
        dict(SERVING, failed=True),
        dict(SERVING, completed_requests=0),
    )
    assert export.main(args) == 0
    assert "Exported 2 runs, 0 failed" in capsys.readouterr().out
    client.create_experiment.assert_called_once_with("trial")
    tags = {
        k: SERVING[k]
        for k in ("scaffold_id", "subject_id", "methodology_version")
    }
    assert client.create_run.call_args_list == [call("42", tags=tags)] * 2
    client.log_param.assert_any_call("first", "batch_size", 1)
    client.log_param.assert_any_call("second", "batch_size", 4)
    expected = {m["name"]: m["value"] for m in record_metrics(SERVING)}
    expected.update(completed_requests=7, failed_requests=1)
    for run in ("first", "second"):
        logged = {
            k: v
            for (r, k, v), _ in client.log_metric.call_args_list
            if r == run
        }
        assert logged == expected
        client.set_terminated.assert_any_call(run, status="FINISHED")


def test_missing_and_zero():
    assert export.metrics(
        {
            "benchmark_type": "serving",
            "median_ttft_ms": None,
            "mean_ttft_ms": 5,
            "median_tpot_ms": float("nan"),
            "output_throughput": float("inf"),
            "request_throughput": 0,
            "p99_ttft_ms": False,
            "failed": 0,
            "completed": 3,
        }
    ) == {
        "request_throughput": 0,
        "mean_ttft_ms": 5,
        "failed_requests": 0,
        "completed_requests": 3,
    }


def test_allowlist(tmp_path, client):
    record = dict(
        SERVING,
        prompt="private",
        responses=["private"],
        api_key="private",
        model="/private/model",
        campaign={"name": "private"},
        scaffold_id="https://private",
        subject_id="sk-private",
        input_length=["private"],
        output_length="private",
        server={
            "endpoint": "https://private",
            "gpus": ["private"],
            "serve_settings": {"token": "private"},
        },
    )
    assert export.main(summary(tmp_path, record)) == 0
    assert "private" not in repr(client.mock_calls)
    client.log_param.assert_any_call("first", "gpu_count", 1)
    assert "gpu_count" not in export.parameters(
        {"server": {"endpoint": "remote"}}
    )


def test_tracking_failure(tmp_path, client, capsys):
    args = summary(tmp_path, SERVING, SERVING)
    path = tmp_path / "summary.json"
    original = path.read_bytes()
    client.log_param.side_effect = [RuntimeError("private")] + [None] * 10
    assert export.main(args) == 1
    assert path.read_bytes() == original
    assert client.set_terminated.call_args_list == [
        call("first", status="FAILED"),
        call("second", status="FINISHED"),
    ]
    captured = capsys.readouterr()
    assert "private" not in captured.err
    assert "Exported 1 runs, 1 failed" in captured.out


@pytest.mark.parametrize("data", ["{", "[]", "{}", '{"models": [1]}'])
def test_invalid_summary(data, tmp_path, client):
    args = summary(tmp_path)
    (tmp_path / "summary.json").write_text(data)
    with pytest.raises(SystemExit) as exc:
        export.main(args)
    assert exc.value.code == 2
    assert not client.mock_calls


def test_missing_mlflow(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    assert export.main(summary(tmp_path)) == 0
    with pytest.raises(SystemExit):
        export.main(summary(tmp_path, SERVING))
    assert "pip install mlflow" in capsys.readouterr().err


def test_sqlite_round_trip(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path}/tracking.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    args = summary(tmp_path, SERVING)
    assert export.main(args) == 0
    assert export.main([*args, "--tracking-uri", uri]) == 0
    tracking = mlflow.MlflowClient(tracking_uri=uri)
    experiment = tracking.get_experiment_by_name("trial")
    runs = tracking.search_runs([experiment.experiment_id])
    assert len(runs) == 2
    for run in runs:
        assert run.info.status == "FINISHED"
        assert run.data.params["model"] == "small"
        assert run.data.tags["subject_id"] == SERVING["subject_id"]
        assert run.data.metrics == export.metrics(SERVING)
