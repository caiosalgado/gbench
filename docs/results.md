# Results: output layout, provenance and exit codes

Where gBench writes its results, how they record what was measured, and what its exit codes mean.

[Back to the README](../README.md)

## Output directory structure and result schemas

All run outputs are written to timestamped directories under `--results-dir`:

```
results/07-31-160229/
|-- metadata.json                                           # Run metadata: models, tags, preset, scaffold conditions, gbench commit
|-- summary.json                                            # Every result of the run (golden set included) and every failure; an eval result's sample_traces stay in its eval_*.json (`sample_traces_omitted` names the file and count)
|-- eval_summary.csv                                        # Eval results and failures as a table (written when evals ran; includes an OVERALL row plus per-category rows whenever category_accuracy is present)
|-- eval_gpqa_gemma-4-12B-it_hf.json                        # One eval suite's result, with its sample-level traces
|-- specdec_gemma-4-12B-it.json                             # Speculative decoding / MTP throughput & acceptance results (written when --specdec / --specdec-only ran)
|-- performance/
|   |-- serve_gemma-4-12B-it_hf_b32.json                    # Serving metrics per batch size (_mm suffix: multimodal; with --campaign, serve_<model>_<fmt>_<campaign>_b<N>.json)
|   |-- throughput_gemma-4-12B-it_hf_in1024_out128_b32.json # Offline throughput per geometry
|   `-- stress_gemma-4-12B-it_hf_text.json                  # Stress sweep results (text or mm; with --campaign, stress_<model>_<fmt>_<campaign>_<mode>.json)
|-- quality/
|   `-- quality_gemma-4-12B-it_hf.json                      # GemmaClaw agentic scenario scores
`-- logs/
    |-- server_gemma-4-12B-it_hf.log                        # Local vLLM server process stdout/stderr
    |-- throughput_gemma-4-12B-it_hf_in128_out512_b1.log    # Offline throughput benchmark output
    `-- quality_gemma-4-12B-it_hf.log                       # GemmaClaw QA suite console output
```

Each run claims its own `<timestamp>` directory (`-2`, `-3`, ... when another run took the name
in the same second). A `--results-dir` that already is a run directory (metadata.json or an
eval_*.json in it) is continued in place by one run at a time: the run writing there holds an
exclusive lock on its `.gbench-run.lock` (pid, short host name and start time inside). A run
that finds it held (swarm nodes given one shared directory), or a filesystem without file locks,
writes its own `<timestamp>` directory inside it instead, logs why and records
`results_dir_not_shared` in its metadata.json, so two runs that overlap in time never write the
same directory. A later run pointed at a finished run's directory continues it in place (its
metadata.json and summary.json replace the earlier run's), so give every node of a sharded run
its own `--results-dir`. `--skip-existing` still searches all of `--results-dir`. A dry run
creates nothing.

Every eval result carries, besides its scores and `sample_traces`: `served_model_id` and
`served_model_id_source` (the id the requests went to and how it was matched), `run_shape` (what
it was measured under: temperature, `--max-output-tokens`, thinking, `--eval-limit`, shard,
`--eval-n-shot`, soft tokens, `--attempt-count`, routed categories, the served id and window, the
judge and search cascades, the serve settings, the suite's run-shaping env knobs), `scaffold_id`,
`subject_id`, `gbench` (the commit), `finished_at`, `eval_limit`, `canonical_sync`,
`served_max_model_len_source` when `--max-model-len`, not the endpoint, gave the window, and
`reused_from` when `--skip-existing` reused it. A run-level flag a suite did not apply is said on
the result: `max_output_tokens_note`, `attempts.not_applied`, `temperature_applied` /
`temperature_note`, `thinking_applied` / `thinking_note`, and `shard_applied` /
`shard_requested`. metadata.json also records `model_metadata` (each model's identity, derived
values, `metadata_source` / `metadata_origin`, `revision` / `revision_source` and
`vision_tokens_source`) and the serve settings.

### Provenance and comparability

A result is the pair (subject, scaffold): `subject_id` hashes the model's observable identity and
`scaffold_id` hashes everything the run pinned about how it asked (for evals: the suites and their
reconciled provenance, the decoding, dataset and serving settings, the run-shaping knobs that are
set). Holding `scaffold_id` while `subject_id` moves is a like-for-like model comparison.
metadata.json records every planned condition with both ids and the gBench commit; the contract and
what each pillar pins are in [docs/scaffold-versioning.md](scaffold-versioning.md).
`gbench --eval-provenance` prints when each suite was last reconciled with its upstream and whether
it is pinned to a revision or checksum (`--list evals` shows the same per suite). Each eval result
also says whether it is leaderboard-comparable (`leaderboard_comparable`, with every reason in
`leaderboard_comparable_reason`: a subset, a partial shard, a self-judged run, a substituted
service, a deviation from the official sampling, ...).

### Resuming an interrupted suite

A suite's result is written when the suite ends, so a run that is killed, times out or fails in
scoring loses every reply it received. With `--resume-samples` each reply is also appended to a
hidden journal in the run directory (`.journal_eval_<suite>_<model>_<format>.<session>.jsonl`).
Run the same command again and the suite takes that journal over, replays its replies and requests
only the missing samples. The journal is deleted once the suite's result is saved.

- **Turn it on from the first run.** Without the flag nothing is saved, so there is nothing to
  resume.
- **Rerun the same command.** A reply is replayed only for the identical request (model, messages
  with their media, tools, sampling and `max_tokens`) at the same sample and attempt, and only when
  the gBench version, the eval engine's code, `run_shape`, `canonical_sync`, `scaffold_id` and
  `subject_id` are unchanged. The scaffold pins the suite list and the concurrency.
- **Covered:** suites that send single-turn requests through the shared engine
  (`run_eval_suite`), in serial, sharded and `--parallel-suites` runs. **Not covered:** tool-loop
  suites, suites with their own request loop (`mmlu_pro`, the log-likelihood suites), container
  harnesses, and the extra requests a scorer sends itself. These run again in full. Judges run
  again too.
- **One owner, one host.** A run takes a journal only if it can lock the directory it is in, so
  never while the first run is alive (a suite abandoned at `--suite-timeout` keeps running until
  its process exits), never from another host and never on a filesystem without file locks. Only one
  run can take a journal. A free lock says the first client is gone, not that the server stopped
  generating for it.
- **What is replayed.** Wrong, empty and cut-off replies are replayed like right ones; a request
  that failed is asked again. `completed_with_errors` counts as finished.
- **What is stored.** The replies and hashes of the requests, never prompts, media, gold answers or
  the endpoint's address. A reply that contains a credential is not saved and is asked again.
- **Durability.** A killed process loses at most the replies in flight. A power loss can also cost
  the last second or so of replies, more if the suite was idle after them.

A result with replayed replies carries `resume`: `sessions`, `replies_replayed`,
`samples_requested`, `model_identity` and a note. `duration_s` covers the last session only, and the
pool does not learn it as the suite's duration. `model_identity` is `same_system_fingerprint` when
the endpoint named one backend throughout, `mixed` when it named several (the result is then not
leaderboard-comparable), and `unverified` otherwise: a server whose weights changed under the same
name cannot be detected.

A resumed run is not a reproduction of an uninterrupted one at temperature > 0. The requests in
flight at the interruption are drawn again, and long replies are the likeliest to be among them.

### Comparing two runs (`--compare`)

```bash
gbench --compare ./results/07-31-160229 ./results/08-01-090512 --results-dir ./results
```

pairs the samples of the two runs (A, then B) by question and prints, per suite, both scores, the
difference B-A with a 95% interval, the questions B wins, loses and ties, a p-value and a verdict:
`B higher`, `A higher` or `no clear difference`. The same report is written to
`compared-<timestamp>/comparison.json`. Nothing is re-scored and no saved headline changes.

- **Pairing.** A sample is its `sample_key` at its `global_idx`, as in `--merge`. The attempts of
  one question (`--attempt-count`) are averaged first and count as one observation. GPQA and GPQA
  Diamond ask each question in several option orders, each a sample of its own: those copies pair
  by source question, repeat and option order, and are averaged the same way. So are the languages
  one question is asked in, for `multijail`, `multipl_e` and a full `multilingual_mmlu` run. There N
  counts questions, and a question asked in more languages weighs more, so both scores stay the
  mean over samples. An `--eval-limit` draw that asks its questions in fewer than two languages on
  average keeps its samples as questions, as does any limited `multilingual_mmlu` draw, whose traces
  do not tie the languages together.
- **Test.** When every question scores 0 or 1 and weighs the same: the exact two-sided McNemar test
  with the Bonett-Price interval. Otherwise: a finite-sample bounded-mean betting test with an
  inverted 95% interval. This assumes independent question-level differences in [-1,1] with a common
  conditional mean, not symmetric differences. The test averages bets at fixed stakes from
  0.9 down to 0.01, so that small differences can be found when there are many questions; it can
  still be conservative. p-values are
  Holm-adjusted over the suites compared (`p Holm`); intervals are not adjusted. A verdict of
  `higher` needs an adjusted p below 0.05, and an interval, where there is one, without 0.
  gBench repeats this check over the same suites using only questions both runs fully scored.
  A suite with no such questions enters the second Holm adjustment with p = 1. If this check
  changes the verdict for a fully scored suite, its note gives the second adjusted p-value.
- **Perception Test.** Several questions about one video can succeed or fail together. When
  `perception_test` questions share a video, the test and interval assume independence between
  videos for the fixed set of questions. The scores, N and win counts still count questions.
  For the bounded test, divide each video's total paired difference by the largest question
  count on any video. Scale the interval back to the mean per question. The report includes
  the number of videos. With one question per video the usual test applies.
- **Unscored and lost samples** count as 0 and are counted (`unscored_*`, `missing_*`). A saved
  headline leaves unscored samples out, so the two numbers can differ; a note then gives both. A
  difference that disappears when those samples are left out is reported as `no clear difference`.
- **What is compared.** `is_correct`, or the graded field that makes the headline of `textvqa`,
  `spoken_squad` and `graphwalks`. For a suite whose headline is something else (a macro average, a
  rubric mean, pass@2, ...) a note says that the verdict is not about the headline.
- **Not comparable**, with the reason: a different `run_shape` (the served model id aside),
  `canonical_sync` or scaffold (the endpoint address aside; the list of suites a run selected is
  part of the scaffold); different questions; a single shard; a failed or smoke result; a suite
  whose headline is lower-is-better (word error rate, bits per byte); a suite that saves no traces
  or no `sample_key` in them (for example `gaia2`, `tau2`, `tau3`, `mcp_bench`, `toolbench`,
  `wildclawbench`).
- **Merged runs.** When `--merge` saves a separate `scaffold_id` for each shard, both runs must
  record the same number of shards and matching ids for every shard from `1/N` to `N/N`.
  An endpoint change that gives a shard a different id prevents comparison in this case.

`no clear difference` does not show that two runs are equal; the interval says how large a
difference the data still allow.

### Summary table (`eval_summary.csv`) and console reporting

When eval suites run, `eval_summary.csv` writes an `OVERALL` row plus per-category rows whenever `category_accuracy` is present, with 18 columns:
`Pillar`, `Model`, `Format`, `Eval Suite`, `Subcategory`, `Thinking`, `Questions`, `Attempts`, `Effective N`, `Correct`, `Accuracy (%)`, `Metric`, `Headline Metrics`, `Status`, `Reason`, `Duration (s)`, `CI95 Low (%)`, `CI95 High (%)`.

- **`Status` values**: `success` (clean scored run), `completed_with_errors` (scored run with partial harness/endpoint errors or `infra_required` sub-tabs; also tallied separately in `summary.json` as `completed_with_errors_configurations`), `infra_required` (missing prerequisite / gated access / unreachable external service), `error` (unhandled suite/harness failure), or `timeout` (`--suite-timeout` exceeded).
- **Retried requests**: a chat request that gets HTTP 408, 425, 429 or 5xx is sent up to three times. gBench waits 1 s, then 2 s, or as long as the server's `Retry-After` asks (at most 30 s), plus up to 1 s of jitter. Only a request that still fails is an endpoint error. Any other 4xx is not repeated, except to drop a field the server refuses or to fit the context window.
- **`Metric` polarity**: suites whose primary metric is lower-is-better (for example ASR WER/CER or pretraining BPB) label the `Metric` column with `(lower=better)`, while accuracy/score metrics report `accuracy_pct (higher=better)` or their named metric.
- **95% interval of a score**: 16 right of 20 is 80%, and so is 1,600 of 2,000; the first allows 58.40-91.93%, the second 78.19-81.69%. The summary prints this Wilson interval under the suite's row and the CSV has it on the suite's row (`-` where there is none). It is computed over the questions that were scored, when the summary is written; scores and `eval_*.json` do not change.
  - **Suites with an interval**: `arc_challenge`, `arc_easy`, `browsecomp`, `custom_jsonl`, `frames`, `gsm8k`, `gsm8k_base`, `humaneval_base`, `mbpp_base`, `nq_open`, `simpleqa` and `simpleqa_verified`: their headline is right / scored questions and each question stands alone. For `custom_jsonl` that is an assumption about your file: with several rows about one document the interval is too narrow.
  - **No interval**: every other suite (questions that share a passage or an image, twin or translated items, averages over categories, graded scores, suites not reviewed yet), plugins, category rows, a run with repeated questions (`--attempt-count`), a single shard, a smoke or failed result. `humanitys_last_exam` and `hle_diamond` keep their upstream's own `accuracy_ci95_half_width`.
  - It covers the choice of questions only: not a judge's mistakes, sampling at temperature > 0, or the questions left unscored. To compare two runs use `--compare`; two overlapping intervals do not show that runs are equal.
- **Console category breakdown**: eval suites with up to 25 subcategories print each subcategory inline; suites with more than 25 subcategories print `({N} categories - see eval_summary.csv)` so the full breakdown remains in the CSV without flooding stdout.
- **Golden Set category breakdown**: per-category console totals report `passed/applicable` (excluding `N/A` cases such as `unsupported_modality_rejection` on multimodal models that support both vision and audio) alongside an explicit `N/A` count when applicable.

### Exit codes

| Code | Meaning |
| :--- | :--- |
| `0` | Every planned pillar produced its result. |
| `1` | A model verdict failed: the Golden Set has failing cases. |
| `2` | A harness error, not a verdict on the model: a pillar that raised or whose server did not start, a performance configuration (text or multimodal) that failed, an eval suite without a score (`INFRA REQUIRED`, `ERROR`, `TIMEOUT`), a Golden Set error, an unreachable endpoint, a refused configuration (busy GPUs, an over-subscribed host, a model that cannot be served), or incomplete shards for `--merge`. A harness error outranks a Golden Set failure. |

Each pillar runs on its own: one that fails is recorded as a failed configuration (named in the
summary and in summary.json) and the model's next pillar still runs.
