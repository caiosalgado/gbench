# MATH-Vision (`mathvision`)

**Pillar:** 6. Multimodal Vision & Grounding (`--evals all`)
**Dataset:** [`MathLLMs/MathVision`](https://huggingface.co/datasets/MathLLMs/MathVision), split `test`, 3,040 problems, pinned revision `11fe8804`. License: MIT. The download has 57 MB.

MATH-Vision ([arXiv 2402.14804](https://arxiv.org/abs/2402.14804), NeurIPS 2024 Datasets & Benchmarks) has problems with an image from math competitions for pupils, in 16 subjects and 5 levels of difficulty. 1,532 are multiple choice, the others have a free answer.

## Prompt & Scoring

- The model gets the image and the authors' step-by-step prompt (`models/Qwen-VL.py` in [their repository](https://github.com/mathllm/MATH-V)). It asks for one `\boxed{}`, with only the letter for a multiple-choice problem.
- Sampling is greedy with at most 4,096 output tokens, as in their `models/Gemini.py`. With `--thinking`, the temperature is 1.0 and the run's own token budget applies.
- The authors' scorer (commit `96ba5622`, vendored in `gbench/third_party/eval_suites/_mathvision_vendor/`) takes the last box, or what follows "the answer is" in a reply without a box. If the reply ends with a letter (" B.") or with "is" and a number, it takes that instead. The answer is right if it is the same as the key or has the same value after rounding to two decimals. For a multiple-choice problem, the text of the right option counts too. There is no judge.
- `accuracy` is the share of all problems answered correctly. `category_accuracy` has it for each subject, `level_accuracy` for each level.
- `leaderboard_comparable` is true for a full, greedy run without decoding penalties in which no request failed, came back empty or was cut off. A reply that stops at the 4,096 tokens is scored as it stands and isn't counted as cut off. A `--thinking` run also needs `--temperature 0`.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals mathvision --max-output-tokens 16384
```

## Requirements

The scorer runs in a local Docker image without network access, for two reasons. Its LaTeX parser (`latex2sympy2` 1.9.1) needs an older `antlr4-python3-runtime` than gBench. And it passes parts of the reply to Python's `eval`. So each reply is also scored in a process of its own.

```bash
docker build -t gbench-mathvision:96ba5622 -f docker/mathvision.Dockerfile docker
```

Without the image the suite stops with `infra_required` before the first request.

An answer such as `9^{9^{9^9}}` keeps `eval` busy forever. After 30 seconds gBench counts the reply as wrong and goes on with the next one. `replies_without_verdict` is the number of such replies and of those on which the scorer fails.

## Check against the authors' results

The authors publish 57,760 replies with their verdicts, in `outputs/` of their repository: those of 18 model runs and a random baseline. The suite gives the same verdict on 57,674 of them. For example:

| | gBench | Paper |
|---|---|---|
| GPT-4V, step by step | 23.98 | 23.98 |
| GPT-4V | 22.89 | 22.76 |
| Gemini Pro | 17.89 | 17.66 |
| InternLM-XComposer2-VL | 14.61 | 14.54 |

Of the other 86 replies, 84 are to 18 problems whose answer or options the authors have corrected since. With the first version of the data, the suite gives the published verdict on these too. The last two are right answers to problem 3013. The published files count them as wrong, but the authors' code doesn't.

Full runs of the suite, next to the model cards:

| | gBench | Model card |
|---|---|---|
| Qwen2.5-VL-7B-Instruct | 24.44 | 25.07 |
| Qwen2.5-VL-3B-Instruct | 22.60 | 21.2 |

Gemma 4 E2B with `--thinking` gets 36.35, far below the 52.4 of the [Gemma 4 report](https://arxiv.org/abs/2607.02770). Neither the model cards nor the report say which prompt and scorer they use.
