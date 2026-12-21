# MBPP Base (`mbpp_base`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `evalplus/mbppplus` (`test` split, 378 tasks, pinned revision `b2d74c91`)

MBPP Base evaluates 3-shot raw Python function synthesis over `/v1/completions` without a chat template. Each completion is executed against the task's `test_list` assertions inside gbench's `bubblewrap` sandbox.

## Prerequisites & Usage

Requires `bwrap`, or macOS, where Seatbelt stands in for it (`GBENCH_SANDBOX=required` by default).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals mbpp_base --max-output-tokens 16384
```
