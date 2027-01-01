# BioMysteryBench (`biomysterybench`)

* **Pillar:** 1. General Knowledge & Scientific Reasoning (`NAMED_ONLY_SUITES`)
* **Full dataset:** [`Anthropic/BioMysteryBench-full`](https://huggingface.co/datasets/Anthropic/BioMysteryBench-full) (`b5a889c4757214ec9a6ade876b734f920a7799db`, 90 problems, gated `auto`)
* **Preview dataset:** [`Anthropic/BioMysteryBench-preview`](https://huggingface.co/datasets/Anthropic/BioMysteryBench-preview) (`51c9024021b8989a0cb06ae623b02f90d14c2da3`, 5 problems, gated `auto`)
* **Sandbox:** Local Docker bioinformatics image `gbench-biomysterybench:b5a889c4` (`--network none`)
* **Scoring:** 0/1 rubric grading via gBench Gemini judge cascade (`answer_rubric` verbatim + anti-cheat audit). A judge reply that does not answer both criteria is left out of the score and counted in `judge_failures`

## Prerequisites

1. Build the local bioinformatics sandbox image:

   ```bash
   docker build -t gbench-biomysterybench:b5a889c4 \
     -f gbench/docker/biomysterybench.Dockerfile \
     gbench/docker
   ```

2. Export `GEMINI_API_KEY` (or `GEMINI_API_KEYS`) for rubric grading.
3. Authenticate with `HF_TOKEN` for `Anthropic/BioMysteryBench-full` (or `Anthropic/BioMysteryBench-preview` with `GBENCH_BIOMYSTERYBENCH_ALLOW_PREVIEW=1`; both HF repos are auto-gated and downloaded directly as `problems.parquet` + `data/<id>.zip` / `data.zip`), or point `GBENCH_BIOMYSTERYBENCH_DATA_DIR` at a local checkout.

## Running

```bash
gbench --evals-only --evals biomysterybench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --max-output-tokens 65536 --sandboxes 4
```

Each `run_bash` tool call executes inside an ephemeral hardened container (`--init`, `--network none`, `--cap-drop ALL`, `--security-opt no-new-privileges`, non-root `--user`, and a credential-free host environment). `--shard` and `--eval-limit` (stratified by `human_solvable`) are supported.

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GBENCH_BIOMYSTERYBENCH_DATA_DIR` | *(HF hub)* | Optional local directory containing `problems.parquet`, `problems.csv`, or `problems.jsonl` plus `data/<id>.zip` (full) or `data.zip` (preview). |
| `GBENCH_BIOMYSTERYBENCH_ALLOW_PREVIEW` | `0` | Set to `1` to run the 5-problem auto-gated preview (`leaderboard_comparable=False`). |
| `GBENCH_BIOMYSTERYBENCH_IMAGE` | `gbench-biomysterybench:b5a889c4` | Local bioinformatics sandbox image name. |
| `GBENCH_BIOMYSTERYBENCH_MAX_ROUNDS` | `30` | Maximum `run_bash` tool rounds per problem. |
| `GBENCH_BIOMYSTERYBENCH_CMD_TIMEOUT` | `120` | Timeout (seconds) per `run_bash` call. |
