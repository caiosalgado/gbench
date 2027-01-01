# gBench Web UI (`gbench-web`)

`gbench-web` provides a local workstation web interface, managed job queue, live redacted log stream, and results explorer for gBench. By default it binds strictly to loopback (`127.0.0.1`, `localhost`, or `::1`) and drives the standard `gbench` CLI contract directly.

[Back to the README](../README.md)

## Installation

Install the `web` optional extra in your existing gBench environment:

```bash
pip install -e ".[web]"
```

This adds `fastapi`, `starlette`, `uvicorn`, and `google-cloud-storage`, and exposes the `gbench-web` console script.

## Launching the Server

```bash
gbench-web --results-dir ./results
# or: python -m gbench.web --results-dir ./results
```

On startup, `gbench-web` prints the local URL (`http://127.0.0.1:8765`) and a one-time CSPRNG bootstrap authentication token to stdout (never written to disk). Paste that token into the browser session gate to exchange it for an `HttpOnly; SameSite=Strict` session cookie and an in-memory `X-GBench-CSRF` double-submit token. Page reloads restore the session via `GET /api/auth/session` while the cookie remains valid, without writing tokens to `localStorage` or `sessionStorage`.

### CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Loopback bind address (`127.0.0.1`, `localhost`, or `::1`; non-loopback addresses are refused unless an external `AuthProvider` sets `requires_loopback_bind=False` or both `GBENCH_WEB_AUTH_TOKEN` and `--allowed-hosts` are configured). |
| `--port` | `$PORT` or `8765` | TCP port to listen on; reads `$PORT` before falling back to `8765`. |
| `--results-dir` | `./results` | Directory scanned for local benchmark runs and used for newly queued jobs. |
| `--db-path` | `<results-dir>/.gbench_web.sqlite3` | SQLite WAL state file for jobs, hardware leases, and the unified runs index. |
| `--gcs-bucket` | `$GBENCH_GCS_BUCKET` | Optional private Google Cloud Storage bucket name for redacted run sync and unified indexing. |
| `--gcs-prefix` | `$GBENCH_GCS_PREFIX` or `gbench-runs` | Object prefix inside `--gcs-bucket`. |
| `--plugin` | `$GBENCH_WEB_PLUGIN` | Optional registered `gbench.web.plugins` entry-point name. |
| `--allowed-hosts` | `$GBENCH_WEB_ALLOWED_HOSTS` | Comma-separated allowed `Host` header hostnames, IP literals, or multi-label wildcard suffixes (for example `*.run.app`) in hosted `local_token` mode. |
| `--allowed-origins` | `$GBENCH_WEB_ALLOWED_ORIGINS` | Comma-separated allowed `http://` or `https://` CORS/Origin URLs in hosted `local_token` mode. |
| `--tls-enabled` | `$GBENCH_WEB_TLS_ENABLED` (`false`) | Enable `__Host-` `Secure` session cookies and HSTS headers (`1`, `true`, or `yes` enables it). |
| `--remote-only` | `$GBENCH_WEB_REMOTE_ONLY` (`false`, or `true` in `deploy/Dockerfile`) | Disable local vLLM serving, switch the composer to `Remote Endpoint` mode, and reject local vLLM jobs (`POST /api/jobs`, `POST /api/jobs/{job_id}/clone`, `POST /api/jobs/preflight` without `remote_endpoint`) with HTTP `422`. |
| `--open-browser` | `false` | Open the Web UI URL in the default browser after startup. |

## Running in Docker (local loopback)

Build the image from the repository root:

```bash
docker build -f deploy/Dockerfile -t gbench-web:oss .
```

The default container `CMD` passes `--host 0.0.0.0`, which refuses to start when neither `GBENCH_WEB_PLUGIN` nor `GBENCH_WEB_AUTH_TOKEN` + `GBENCH_WEB_ALLOWED_HOSTS` is set. For local loopback use, override the command with `--host 127.0.0.1`.

Because the container runs as non-root user `gbench`, mounting a host `results/` directory with restrictive permissions (such as `0750` or `0640`) causes SQLite to fail with `unable to open database file` unless you pass your host UID and GID via `--user "$(id -u):$(id -g)"`:

```bash
docker run --rm --network=host --user "$(id -u):$(id -g)" \
  -v "$PWD/results:/app/results" \
  gbench-web:oss \
  gbench-web --host 127.0.0.1 --port 8765 --results-dir /app/results
```

Running without `-v` uses the container's own `gbench`-owned `/app/results` directory. If another `gbench-web` instance is already listening on `8765` under `--network=host`, pass `--port 8766` (or another free port).

For hosted deployments using built-in token authentication (`GBENCH_WEB_AUTH_TOKEN` + `GBENCH_WEB_ALLOWED_HOSTS`) or an external authentication plugin (`GBENCH_WEB_PLUGIN`), see [Deploying on Cloud Run](cloud-run.md).

## Core Views

### Run Composer (`/submit`)

The composer guides you through selecting a benchmark mode (Performance and Stress, Public Evals, Golden Set, Agentic Quality, or SpecDec and MTP), choosing a target, and reviewing the generated CLI flags before queuing.

- **Target and hardware**: Pick local GPUs discovered via `/api/hardware` (`--calibrate` / `nvidia-smi`), or configure an OpenAI-compatible `/v1` endpoint (`--remote-endpoint`, required `--tokenizer`, optional `--served-model-id`). Switching between local serving and a remote endpoint clears target-incompatible flags (`--smoke`, `--parallel-suites`, `--eval-max-soft-tokens`, `--throughput-only`, and local parser/GPU options). When `--remote-only` (`GBENCH_WEB_REMOTE_ONLY=true`) is active, or when the server detects no local GPUs or no `vllm` package on a non-managed host, the UI automatically selects `Remote Endpoint` mode, disables `Local vLLM`, and the backend rejects local vLLM jobs on `POST /api/jobs`, `POST /api/jobs/{job_id}/clone`, and `POST /api/jobs/preflight` with HTTP `422`.
- **Mode matrix**: Choose among the 6 performance campaigns with `CAMPAIGN_SLOS` defaults, or select suites from the dynamically discovered 9-pillar eval matrix (`discover_catalog()`, all built-in suites in `--evals all` plus named-only suites, with quick-select presets for `Safety` (`--evals safety`), `Pretraining` (`--evals pt`), and `Audio` (`--evals audio`)) with `tools`, `Docker`, per-task network, `NC`, `GPL`, `gated`, and `named` badges, plus `--exclude-nc`, `--exclude-gated`, and `--exclude-undeclared` license guards. Leaving evals empty defaults to `--evals all`. `--max-output-tokens` defaults automatically by mode (`16384` for no-think, `32768` for `--eval-thinking`) and switches when toggling `--eval-thinking` unless overridden. All LLM judging uses Gemini models only (`catalog.judge_cascade`). Mutual-exclusion rules (`--personal` vs `--campaign`/`--stress-test`/`--throughput-only`; `--shard` vs `--smoke`/`--parallel-suites > 1`) are enforced before submission.
- **Advanced overrides and preview**: Set job priority (`-100` to `100`), run `--dry-run` or `--preflight`, and configure stress, timeout, vision, or memory flags (`--stress-client-procs`, `--stress-max-qps`, `--stress-max-prompts`, `--stress-min-samples`, `--stress-certify-budget`, `--suite-timeout`, `--eval-max-soft-tokens`, `--timeout`, `--mm-probe-timeout`, `--min-free-gb`) alongside a live CLI preview.

### Managed Queue and Live Telemetry (`/queue`)

The queue view tracks active GPU UUID leases (`CUDA_VISIBLE_DEVICES`), `GBENCH_SERVER_PORT` allocations, and Docker network pool budgets for `PER_TASK_NETWORK_SUITES` (`chartography`, `complex_constraints`, `deepswe`, `swe_atlas_qna`, `swe_bench_pro`, `swe_lancer`, `terminal_bench`, `terminal_bench_4`, `terminal_bench_science`).

Operators can pause or resume queue intake, reorder queued jobs, clone a job back into the composer, inspect GCS sync status, stream live redacted Server-Sent Events (SSE) logs, and cancel active jobs (`SIGTERM` with `SIGKILL` fallback across the process group). Exit codes distinguish passed runs (`0`), model or Golden Set failures (`1`), and harness or infrastructure errors (`2`).

### Results Explorer (`/runs`, `/runs/:runId`)

The explorer merges local runs and private GCS runs into one table tagged `Local`, `Synced`, or `GCS`.

- **Provenance and withheld scores**: Preserves `subject_id`, `scaffold_id`, and `leaderboard_comparable` with reasons. Suites with `accuracy: null` or failed/timed-out/unscored entries in `summary.failures` display `- (withheld)` with `accuracy_withheld_reason`, `error`, or `skip_reason` rather than `0%`.
- **Sample counts and headlines**: Shows `Questions (Nxk)` from `eval_limit_plan` and `attempts`, ratio-reconciled `Correct` counts (`-` when `accuracy` is a non-ratio composite score), `Effective N`, and `headline_metrics`.
- **Quality, Golden Set, SpecDec, and Performance**: Renders dedicated breakdowns for Agentic Quality (`pass_rate`, `pass_rate_withheld_reason`, and per-scenario status), Golden Set (`passed_cases`/`applicable_tasks` by track via `by_track`, per category, and `twin_diagnostics` attribution for paired chat-template cases, with `--golden-track` selection in `/submit`), and Speculative Decoding / MTP (paired speedup, mean `tau`, draft acceptance rate, per-position decay, sweep points, and `golden_verification` status). Serving and throughput tables (`serving`, `serving_multimodal`, `throughput`, `throughput_multimodal`) show latency, output `tok/s`, `repeatability_metric` CV% tiering (default `5%` or run `max_cv_percent`), stress certification (`CERTIFIED`, `CERTIFIED LOWER BOUND`, `UNCERTIFIED`, `CENSORED`, `REFUTED`, `CLIENT_BOUND`, `POOL FAILED`) with `itl_gated_ms` and `itl_slo_source`, lazy-loaded `sample_traces`, and artifact downloads.

### Compare View (`/compare`)

Compare certifies at least two distinct runs only when every aligned condition and result has matching scaffold provenance across runs and there are no run-shape or commit divergences. Different pillars can have different scaffold IDs. A matching condition can supply a missing result ID when it identifies a single scaffold. Single or incomplete runs show a *Provenance Incomplete / Single Run* banner instead of confirming comparability. Eval rows key by `(eval_name, model_short, thinking)` so multi-model and thinking/no-thinking runs stay separate, alongside Serving, Throughput, Stress, and SpecDec comparisons when present.

## Private GCS Bucket Sync and Fail-Closed Redaction

When `--gcs-bucket` (or `GBENCH_GCS_BUCKET`) is set, `gbench-web` authenticates via Application Default Credentials (ADC):

```bash
gcloud auth application-default login
export GBENCH_GCS_BUCKET="my-private-gbench-bucket"
export GBENCH_GCS_PREFIX="team-runs"
gbench-web --results-dir ./results
```

Every upload (`POST /api/runs/{run_id}/sync` or post-job `gcs_sync`) enforces a fail-closed redaction gate:

1. Verifies the run directory is not locked by an active `gbench` process (`run_dir_in_use()`).
2. Runs `gbench.utils.redaction.redact_tree()` across all files in the run directory before contacting GCS.
3. Aborts immediately with `status: "redaction_failed"` and uploads zero objects if `redact_tree()` raises an error or reports any `unwritable` files.

If `google-cloud-storage` is unconfigured or unavailable, `gbench-web` falls back to local-only mode without affecting local run inspection.

## Security Model

- **Loopback and DNS rebinding guard**: Refuses non-loopback bind hosts (`0.0.0.0`) in default `local_token` mode and rejects HTTP requests with non-loopback `Host` headers (`403`). For non-loopback containers without a plugin, set `GBENCH_WEB_AUTH_TOKEN` (env-only, at least 32 characters, never printed to stdout) together with `GBENCH_WEB_ALLOWED_HOSTS` (`--allowed-hosts`); see [Deploying on Cloud Run](cloud-run.md).
- **Session and CSRF protection**: Exchanges the per-launch CSPRNG bootstrap token (`POST /api/auth/session`) for an `HttpOnly; SameSite=Strict` cookie and an in-memory `X-GBench-CSRF` header required on mutating requests. Tokens are never stored in `localStorage` or `sessionStorage`.
- **SSRF and argument validation**: Rejects metadata IPs/hostnames, link-local addresses, embedded credentials (`@`), and unresolvable hosts on `--remote-endpoint`; blocks dash-prefixed tokens, `--trust-remote-code`, `--tokenizer-trust-remote-code`, and `--evals plugins`; and invokes `gbench.cli` exclusively via `asyncio.create_subprocess_exec` (`shell=False`).
- **Path containment and XSS prevention**: Validates `run_id` and artifact paths with `Path.resolve().is_relative_to()` and symlink-escape checks, serving downloads with `Content-Disposition: attachment` and `X-Content-Type-Options: nosniff`. Logs and `sample_traces` render strictly as plain text under a strict CSP (`script-src 'self'; object-src 'none'`).

## Frontend Development and Committed Static Bundle

The backend package lives in `gbench/web/` and serves the compiled React SPA from `gbench/web/static/`. `gbench/web/static/` is committed in git so `pip install "gbench[web] @ git+https://github.com/google-deepmind/gbench"` and editable installs work without Node.js installed.

Whenever you edit `web/src/`, `web/` build config, or public assets, rebuild the committed static bundle with Node 22 before committing so `gbench/web/static/` stays in sync with `web/src/`:

```bash
npm --prefix web run lint && npm --prefix web run build
```

`web/vite.config.ts` writes to `../gbench/web/static` with `emptyOutDir: true`, so each build removes stale hashed `index-*.js` and `index-*.css` files automatically.
