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

"""Export completed gBench serving configurations to MLflow Tracking."""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from gbench.mcp_server.metrics import record_metrics

Record = dict[str, Any]


def eligible(record: Record) -> bool:
    """A failed request count is distinct from a failed configuration."""
    return (
        record.get("benchmark_type") in ("serving", "serving_multimodal")
        and record.get("status", "completed")
        in ("completed", "completed_with_errors", "success", "ok")
        and record.get("failed") is not True
        and record.get("completed_requests", record.get("completed")) != 0
    )


def label(value: Any) -> bool:
    """Accept short identifiers, excluding paths, URLs and free text."""
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,249}", value)
        is not None
        and not value.lower().startswith(("sk-", "hf_", "ghp_", "aiza"))
        and not re.fullmatch(r"\d+(?:\.\d+){3}", value)
    )


def parameters(record: Record) -> Record:
    params = {
        key: record[key]
        for key in ("model", "format", "benchmark_type", "campaign")
        if label(record.get(key))
    }
    for key in ("batch_size", "input_length", "output_length"):
        if type(record.get(key)) is int:
            params[key] = record[key]

    server = record.get("server")
    if isinstance(server, dict):
        gpus = server.get("gpus")
        if isinstance(gpus, list) and gpus:
            params["gpu_count"] = len(gpus)
        for key in ("tensor_parallel_size", "data_parallel_size"):
            if type(server.get(key)) is int:
                params[key] = server[key]
        accelerator = server.get("accelerator")
        if isinstance(accelerator, dict):
            if label(accelerator.get("accelerator_type")):
                params["accelerator_type"] = accelerator["accelerator_type"]
            if type(accelerator.get("chips")) is int:
                params["chips"] = accelerator["chips"]
    return params


def tags(record: Record) -> dict[str, str]:
    return {
        key: record[key]
        for key in ("scaffold_id", "subject_id", "methodology_version")
        if label(record.get(key))
    }


def metrics(record: Record) -> dict[str, float]:
    """Keep the MCP field names and units, including mean-only fallbacks."""
    values = {
        item["name"]: item["value"]
        for item in record_metrics(record)
        if type(item["value"]) in (int, float) and math.isfinite(item["value"])
    }
    for key in ("completed", "failed"):
        name = f"{key}_requests"
        count = record.get(name, record.get(key))
        if type(count) is int and count >= 0:
            values[name] = count
    return values


def read_summary(path: Path) -> list[Record]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    models = summary.get("models") if isinstance(summary, dict) else None
    if not isinstance(models, list) or any(
        not isinstance(r, dict) or not isinstance(r.get("benchmark_type"), str)
        for r in models
    ):
        raise ValueError("Expected a models list of benchmark records")
    return [record for record in models if eligible(record)]


def export_run(client: Any, experiment_id: str, record: Record) -> None:
    run = client.create_run(experiment_id, tags=tags(record))
    run_id = run.info.run_id
    try:
        for key, value in parameters(record).items():
            client.log_param(run_id, key, value)
        for key, value in metrics(record).items():
            client.log_metric(run_id, key, value)
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        try:
            client.set_terminated(run_id, status="FAILED")
        except Exception:
            print("Run may still be active in MLflow.", file=sys.stderr)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--experiment", required=True)
    parser.add_argument(
        "--tracking-uri", help="Defaults to MLFLOW_TRACKING_URI"
    )
    args = parser.parse_args(argv)
    if not args.experiment.strip():
        parser.error("--experiment must not be blank")

    try:
        records = read_summary(args.summary)
    except (OSError, ValueError, RecursionError):
        parser.error("Cannot read summary.json with a models list of records")

    if not records:
        print("Exported 0 runs, 0 failed (no completed serving records).")
        return 0

    try:
        from mlflow import MlflowClient
    except ImportError:
        parser.error("Install MLflow with 'python -m pip install mlflow'")

    try:
        client = MlflowClient(tracking_uri=args.tracking_uri)
        experiment = client.get_experiment_by_name(args.experiment)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else client.create_experiment(args.experiment)
        )
    except Exception as exc:
        # Exception text can contain the tracking URI and credentials.
        print(
            f"Cannot open MLflow experiment ({type(exc).__name__}). "
            f"Exported 0 runs, {len(records)} failed.",
            file=sys.stderr,
        )
        return 1

    failed = 0
    for index, record in enumerate(records, 1):
        try:
            export_run(client, experiment_id, record)
        except Exception as exc:
            failed += 1
            print(
                f"Serving run {index} failed ({type(exc).__name__}).",
                file=sys.stderr,
            )
    print(f"Exported {len(records) - failed} runs, {failed} failed.")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
