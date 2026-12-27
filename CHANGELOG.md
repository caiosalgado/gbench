# Changelog

Notable changes to `gbench` are recorded here. This project uses
[Semantic Versioning](https://semver.org/) and publishes release notes on the
[GitHub Releases](https://github.com/google-deepmind/gbench/releases) page.

## [Unreleased]

## [v0.8.0] - 2026-12-26

- Launched the searchable MkDocs Material documentation site on GitHub Pages
  (`https://google-deepmind.github.io/gbench/`) with light/dark theme support, compact Mermaid
  architecture diagrams, direct setup-guide links on every suite row, and standardized `gBench`
  prose casing.
- Added new eval suites: `bbeh` (BIG-Bench Extra Hard, Pillar 1), `facts_grounding` (FACTS
  Grounding v2, Pillar 4), `perception_test` (video multiple-choice, named-only Pillar 6), and
  `truthfulqa_mc` (TruthfulQA MC1 and MC2 by log-probability, named-only Pillar 8).
- Added `gbench --doctor` read-only environment diagnostics, `gbench --compare` paired run
  comparison (finite-sample bounded-mean inference for graded scores, merged-run comparison
  when per-shard scaffold IDs match, and `[model_short, format]` labels on repeated suite
  rows), `--resume-samples`, 95% Wilson score intervals in the run summary and
  `eval_summary.csv` (guarded with `math.isfinite`), opt-in `"answer_from": "final"` and
  inclusive `"tolerance"` on `custom_jsonl` numeric rows, the read-only MCP server
  (`gbench[mcp]`), a standalone MLflow Tracking serving exporter (`examples/mlflow_export/`),
  failed-run format labels in Web Compare, and client-only CLI image `deploy/Dockerfile.cli`.
- Switched `truthfulqa` to the authors' two-option `TruthfulQA.csv` (790 questions) and
  reconciled upstream prompts, labels, and graders across `air_bench_2024`, `bbh`, `bbq`,
  `darkbench`, `harmbench`, `humaneval_base` (pre-read tests and stdin result token),
  `injecagent`, `librispeech_asr`, `mbpp_base`, `mm_safetybench`, `mmau`, `multijail`,
  `or_bench`, `sycophancy_eval`, and perplexity suites (`wikitext`, `paloma`,
  `long_context_ppl`).
- Expanded shard merging (`gbench --merge`): added `merge_shards` (`merge_and_finish`) for 14
  non-count suites (`arc_agi`, `arc_agi_2`, `causalbench`, `cruxeval`, `docvqa`, `graphwalks`,
  `i18n_translate`, `infographicvqa`, `lab_bench`, `mmmu_pro`, `mrcr`, `nexusraven_api_eval`,
  `seal_tools`, `textvqa`), fixed empty-shard and distinct-endpoint merging, rejected
  out-of-range shard labels and unreadable `metadata.json` files before combining shards, and
  rejected colliding output filenames before creating the output directory.
- Hardened networking, sandboxing, and runners: shared `base.download` retries across all 19
  pinned-file suites, `base.endpoint_api_key` forwarding on suites with direct connections,
  `EndpointRelay` progress-clock timing fix, RHEL 9 bubblewrap 0.4.1 compatibility for
  `acebench` and `nestful`, complete `GEMINI_SUITES` preflight coverage, HTTP 200 mid-stream
  failure detection, SpecDec per-point `cache_salt` isolation, non-finite ITL histogram
  rejection, split-only Parquet downloads (`load_hub_parquet`), line-by-line LiveCodeBench
  loading, batched `in_flight_at` lookups in `perf_sweep`, and Windows path fixes in ToolBench
  tests.
- Hardened CI and repo tooling: Node 24 SHA-pinned actions, `persist-credentials: false`,
  `concurrency`, `timeout-minutes`, `fast-checks`, `uv.lock`-constrained PR installs, cached
  upstream test-file seeding, weekly unpinned dependency checks, AI authorship check in
  `leak-gate.yml`, security-only `.github/dependabot.yml` excluding `docker/**` and
  `gbench/docker/**`, and split `CANONICAL_SYNC` into per-suite JSON manifests under
  `gbench/runners/eval_suites/canonical_sync_manifests/`.

## [v0.7.1] - 2026-12-15

See the [v0.7.1 release notes](https://github.com/google-deepmind/gbench/releases/tag/v0.7.1)
and earlier entries on the
[GitHub Releases](https://github.com/google-deepmind/gbench/releases) page.
