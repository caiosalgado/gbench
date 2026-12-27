# Export serving results to MLflow Tracking

Run this example after gBench has written a completed `summary.json`.
The exporter reads the file once and creates one MLflow run per completed
text or multimodal serving configuration. Tracking errors cannot interrupt
the benchmark.

## Try it locally

From the repository root, activate a separate Python 3.11 virtual environment
and install gBench and MLflow. Only this example needs MLflow.

```sh
python -m pip install -e . mlflow
python examples/mlflow_export/export.py \
  results/run-001/summary.json \
  --experiment gbench-serving \
  --tracking-uri sqlite:///mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Replace the sample path with your summary. Open the experiment in the UI
and compare runs by `batch_size`. The exporter creates the named experiment
if needed. Omit `--tracking-uri` to use `MLFLOW_TRACKING_URI` or the MLflow
client default. Configure authentication through MLflow.

**Each invocation creates new runs.** A retry can duplicate earlier successes.
The command reports exported and failed counts and exits nonzero on invalid
input or tracking errors. If logging fails, it tries to mark that run
`FAILED` and continues with the next configuration.

## What gets logged

Only `serving` and `serving_multimodal` entries in `models` are eligible.
The exporter skips the `failures` list, failed configurations and records
with zero completed requests. A few failed requests in a completed
configuration still count toward `failed_requests`.

| MLflow field | Values |
| --- | --- |
| Parameters | `model`, `format`, `benchmark_type`, `batch_size`, `input_length`, `output_length`, `campaign` |
| Hardware parameters | GPU count from the recorded device list, tensor and data parallel sizes, TPU accelerator type and chip count when recorded |
| Tags | `scaffold_id`, `subject_id`, `methodology_version` |
| Throughput | Output tokens per second and requests per second |
| Latency | Median and P99 time to first token and median time per output token, in milliseconds |
| Counts | `completed_requests` and `failed_requests` |

Throughput and latency use the field names, selection order and units from
[gBench MCP metrics](../../gbench/mcp_server/metrics.py). For example, a
mean-only TTFT stays `mean_ttft_ms`. Zero is preserved. Missing, withheld
and non-finite values are omitted. Remote hardware is never inferred from
the machine running the exporter.

The example sends only selected scalar fields. It leaves out prompts,
responses, endpoint URLs, credentials, paths, device IDs, raw server settings
and artifacts. Text labels must start with a letter or digit and contain
only ASCII letters, digits, dots, underscores and hyphens. This can omit
model names containing a slash. Check that your labels are safe to share
before exporting to a shared tracking server.
