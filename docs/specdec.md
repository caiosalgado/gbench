# Speculative Decoding & MTP Benchmark

gBench includes a native `--specdec` benchmark pillar for measuring speculative decoding and Multi-Token Prediction (MTP) throughput, latency, and acceptance behavior on vLLM and compatible OpenAI serving endpoints.

## Supported Modes

- **Managed local vLLM**: gBench launches `vllm serve` with `--speculative-config` built from `--specdec-algorithm`, `--draft-model`, `--draft-length`, `--tp-size`, and `--ep-size`. Before starting a server, gBench validates that `--tp-size` does not exceed `--num-gpus`, pins the managed vLLM process to the selected `--gpus` (isolating `CUDA_VISIBLE_DEVICES` for each sweep), and when `--draft-model` is provided without `--specdec-algorithm`, queries vLLM's `SpeculativeConfig` detector per target model to resolve the exact speculator method (such as `mtp`, `eagle`, `eagle3`, `dflash`, or `dspark`), canceling before server launch if vLLM falls back to generic `draft_model` (pass `--specdec-algorithm draft_model` explicitly for standalone small draft models). If a managed vLLM server crashes during startup, gBench extracts and surfaces the relevant error summary from the server log. Whenever speculative decoding is active, gBench runs a paired autoregressive baseline (no `--speculative-config`) on the same prompts first and reports real wall-clock speedup (`output_tok_s_speedup`, `tpot_p50_speedup`, `e2e_p50_speedup`) alongside full draft-model and algorithm provenance in the saved JSON artifacts. Pass `--specdec-no-baseline` to skip the baseline pass, or omit both `--specdec-algorithm` and `--draft-model` to run a standalone autoregressive baseline.
- **Remote endpoint (`--remote-endpoint`)**: Runs directly against an already-serving vLLM or SGLang endpoint and scrapes `<endpoint>/metrics` before and after the workload.

## Algorithms

| `--specdec-algorithm` | Draft Model Required | vLLM `--speculative-config` method |
| :--- | :--- | :--- |
| `mtp` | Optional | `mtp` |
| `eagle` | Yes (`--draft-model`) | `eagle` |
| `eagle3` | Yes (`--draft-model`) | `eagle3` |
| `dflash` | Yes (`--draft-model`) | `dflash` |
| `dspark` | Yes (`--draft-model`) | `dspark` |
| `draft_model` | Yes (`--draft-model`) | `draft_model` |
| `ngram` | No | `ngram` |

## Workloads (`--specdec-dataset`)

- `mtbench` (default): `HuggingFaceH4/mt_bench_prompts` (Apache-2.0, ungated; 80 two-turn conversations across 8 categories).
- `speed`: `nvidia/SPEED-Bench` splits (`qualitative`, `throughput_1k`, `throughput_2k`, `throughput_8k`, `throughput_16k`, `throughput_32k`; upstream also publishes `throughput_100k`, which gBench does not expose as a preset split) selected with `--specdec-speed-split`. Pass `--specdec-dataset-path <dir>` to read locally prepared `.parquet` or `.jsonl` split files directly.
- `random`: Deterministic synthetic prompts sized by `--specdec-random-isl` (default `1024`) to isolate prefill and decode behavior without external downloads.

## Metrics Collected

Before and after the measured workload (following `--specdec-warmup` warmup requests), gBench scrapes vLLM's Prometheus `/metrics` endpoint for:

- `vllm:spec_decode_num_drafts_total`
- `vllm:spec_decode_num_draft_tokens_total`
- `vllm:spec_decode_num_accepted_tokens_total`
- `vllm:spec_decode_num_accepted_tokens_per_pos` (and `_total` suffix)

From those deltas and client-side SSE streaming timestamps, gBench reports:

- **Mean acceptance length (`tau`)**: `1.0 + (accepted_tokens / num_drafts)`. An autoregressive baseline is `1.0`.
- **Draft acceptance rate (%)**: `100 * accepted_tokens / draft_tokens`.
- **Per-position acceptance decay (%)**: `100 * accepted_at_pos[p] / num_drafts` for each draft position `0 .. draft_length - 1`.
- **Throughput and latency**: overall and per-category `output_tok_s`, `ttft_p50_ms`, `ttft_p95_ms`, `tpot_p50_ms`, `tpot_p95_ms`, `e2e_p50_ms`, and `e2e_p95_ms`. A category's `output_tok_s` divides its tokens by its share of the run's wall time, in proportion to its requests' summed latency, so the categories' times add up to the run's and a single category equals the overall figure.
- **Prefix cache (`prefix_cache_hits`, `prefix_cache_queries`, `prefix_cache_hit_rate_pct`)**: see below.
- **Quality gate (optional)**: pass `--specdec-verify-golden` to run the Golden Set against the first `--draft-length` server in the sweep (requires `--tool-call-parser` on local runs; a failed Golden Set verdict exits 1).

## Prefix cache isolation

A `--specdec-concurrency 1 4 8` sweep sends the same prompts to the same server at every concurrency, and vLLM caches prompt prefixes by default. Without isolation, every point after the first would skip prefill work an earlier point already did, and its result would depend on its place in the sweep. On vLLM, gBench separates the points with the `cache_salt` request field (vLLM reuses a cached prefix only between requests with the same salt):

- **Measured requests**: each point (one concurrency on one server, the paired baseline included) draws a new random salt and sends it with every measured request. The turns of a conversation share it, so turn 2 still reuses the prefix turn 1 cached, as in real use. Repeating a run against a server that is still warm draws new salts too.
- **Warmup requests**: `--specdec-warmup` sends the first measured prompts, so each point's warmup has a salt of its own. It warms the engine, not the measured prompts.
- **Prefix caching stays on**: gBench neither disables it nor restarts the server between points, so remote endpoints are isolated the same way.
- **Other servers**: `cache_salt` is a vLLM field. gBench sends it to the server it launched, and to a remote endpoint only when every model in its `/v1/models` listing says `owned_by: vllm`. Any other endpoint, including a proxy that hides that field, gets no salt, so its sweep points can still share cached prefixes. `specdec_config.cache_salt_sent` records which case a run was. To compare concurrencies on such an endpoint, run each one alone on a cold cache.

Each entry of `runs` (and its `baseline`) records in `overall` what the cache did during that point's measured requests, as before-and-after deltas of vLLM's `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total`:

- `prefix_cache_hits` and `prefix_cache_queries` count prompt tokens, not requests. `prefix_cache_hit_rate_pct` is `100 * hits / queries`.
- `null` means not known: the server does not expose the counter, the scrape failed, or a restart reset the counter. It is never reported as `0`, and it does not fail the run. The rate is also `null` when there were no queries.
- Hits above zero are expected: later turns reuse earlier ones, and prompts of one point can share a chat-template prefix.
- The counters are server-wide. On a shared endpoint they include other clients' requests during the point.

Results from before this isolation carry no `methodology_version`. Do not compare them with newer ones: a sweep's later points could be faster only because the cache was warm. The method is part of the SpecDec `scaffold_id`, so the id moved with it (see [scaffold-versioning.md](scaffold-versioning.md)).

## Examples

Run MTP against a managed local vLLM server on MT-Bench (vLLM auto-detects `mtp` from `--draft-model`; sweeps multiple gammas and concurrencies with a paired baseline):

```bash
gbench --models org/model --num-gpus 1 --specdec-only \
  --draft-model org/model-assistant \
  --draft-length 4 5 --specdec-concurrency 1 4 8 \
  --tp-size 1 --specdec-dataset mtbench
```

Run EAGLE3 against a locally prepared SPEED-Bench directory:

```bash
gbench --models org/model --num-gpus 1 --specdec-only \
  --specdec-algorithm eagle3 --draft-model org/eagle3-drafter --draft-length 4 \
  --specdec-dataset speed --specdec-speed-split qualitative \
  --specdec-dataset-path ./data/speed
```

Benchmark an existing remote vLLM server with Golden Set verification:

```bash
gbench --models org/model --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer org/model --specdec-only --specdec-dataset mtbench \
  --specdec-verify-golden
```
