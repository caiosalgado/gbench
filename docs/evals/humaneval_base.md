# HumanEval Base (`humaneval_base`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `evalplus/humanevalplus` (`test` split, 164 tasks, pinned revision `d32357cf`)

HumanEval Base evaluates raw Python function completion over `/v1/completions` without a chat template. Each model completion is appended to the function signature and docstring, then executed against the task's unit tests inside gbench's `bubblewrap` sandbox.

## Prerequisites & Usage

Requires `bwrap`, or macOS, where Seatbelt stands in for it (`GBENCH_SANDBOX=required` by default).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals humaneval_base --max-output-tokens 16384
```
