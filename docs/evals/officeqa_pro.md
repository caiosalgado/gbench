# OfficeQA Pro (`officeqa_pro`)

* **Pillar:** 5. Tool Use & Agentic Workflows (`NAMED_ONLY_SUITES`)
* **Scoring reference:** [`databricks/officeqa`](https://github.com/databricks/officeqa) (`7b9a3c154ef9fb40215bb67934afc43e6799de16`, upstream's own `reward.py`, `tolerance=0.0`, no LLM judge)
* **Datasets (gated `auto`):**
  * `pro` (default): `databricks/officeqa` @ `763a8366abf2a3605c381d53586d844dc60fa756` (`officeqa_pro.csv`, 133 hard questions)
  * `full`: `databricks/officeqa` @ `763a8366abf2a3605c381d53586d844dc60fa756` (`officeqa_full.csv`, 246 questions)
  * `pro_v2`: `databricks/officeqa-pro-v2` @ `65a2b315780417bc50d7bfe6e5bdb904e63fda65` (90 questions)
* **Tools:** In-process read-only grounded corpus tools (`list_files`, `search_corpus`, `read_file`) + AST-validated `python_calc`

## Corpus tools

* `search_corpus` finds plain text (not a regex), ignores case, and returns one hit per file in file
  name order: 10 files by default, at most 50. An optional `pattern` limits it to matching file names,
  with the same rule as `list_files` (`*1960*` searches the 1960 bulletins).
* When more files match, `search_corpus` ends with a line naming the next one (raise `max_results`
  or use `pattern` to go on), and `list_files`, which lists at most 200 names, ends with the number
  left out.

Until 2026-12-26 both tools stopped without saying so, `search_corpus` had no `pattern`, and its
description promised a regex search. The tools are gBench's own and the model reads their output, so
older scores are not strictly comparable with new ones.

## Scoring

Each reply is scored by upstream's `reward.py`, vendored unchanged in `_officeqa_vendor`. The relative
tolerance is 0.0, the one the paper reports its results at
([arXiv:2603.08655](https://arxiv.org/abs/2603.08655), section 2.4). The scorer reads the last
`<FINAL_ANSWER>` tag and expects only the answer in it. It compares units and never converts them:
for the key `543 million`, `543` is right and `543,000,000` is wrong.

## Prerequisites

1. Accept the dataset gate on HuggingFace for `databricks/officeqa` (and `databricks/officeqa-pro-v2` if running `pro_v2`), export `HF_TOKEN`, and download the 697 U.S. Treasury Bulletins corpus (`treasury_bulletins_parsed/`) from the **HuggingFace dataset** `databricks/officeqa` (pinned `763a8366abf2a3605c381d53586d844dc60fa756`; the GitHub repo holds only `reward.py` and `corpus_scripts/`, not the parsed corpus):

   ```bash
   export HF_TOKEN=...
   hf download databricks/officeqa \
     --repo-type dataset \
     --revision 763a8366abf2a3605c381d53586d844dc60fa756 \
     --include "treasury_bulletins_parsed/transformed/**" \
     --local-dir /path/to/officeqa
   export GBENCH_OFFICEQA_CORPUS_DIR=/path/to/officeqa/treasury_bulletins_parsed/transformed
   ```

2. Keep `HF_TOKEN` exported so gBench can download the pinned CSV from `databricks/officeqa` (or point `GBENCH_OFFICEQA_DATASET_CSV` at a local CSV for offline runs).

## Running

```bash
export HF_TOKEN=...
export GBENCH_OFFICEQA_CORPUS_DIR=/path/to/officeqa/treasury_bulletins_parsed/transformed
gbench --evals-only --evals officeqa_pro --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --max-output-tokens 65536
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GBENCH_OFFICEQA_CORPUS_DIR` | *(required)* | Local directory containing the U.S. Treasury Bulletins corpus files. |
| `GBENCH_OFFICEQA_SPLIT` | `pro` | Dataset split: `pro` (133 hard), `full` (246), or `pro_v2` (90). |
| `GBENCH_OFFICEQA_DATASET_CSV` | *(HF hub)* | Optional local CSV override for offline runs. |
| `GBENCH_OFFICEQA_MAX_ROUNDS` | `25` | Maximum tool-calling rounds per question. |
