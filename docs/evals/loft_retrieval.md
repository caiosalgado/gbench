# LOFT text retrieval (`loft_retrieval`)

**Pillar:** 4. Long Context & Retrieval (named-only: `--evals loft_retrieval`)
**Dataset:** the 13 text-retrieval datasets of [LOFT](https://github.com/google-deepmind/loft) with corpora of 128k tokens, `test` split. LOFT leaves out the texts of four datasets. They come from [BEIR](https://github.com/beir-cellar/beir)'s archives, as with LOFT's own `preprocess.py`. Everything is pinned by sha256. Licenses: CC BY 4.0 (LOFT) and CC BY-SA 4.0 (BEIR). But TopiOCQA itself is CC BY-NC-SA 4.0, and MS MARCO is for non-commercial research only, so `--exclude-nc` skips the suite.

LOFT ([arXiv 2406.13121](https://arxiv.org/abs/2406.13121)) puts a whole corpus into the prompt, and the model names the passages that answer a query. [`loft_scifact`](loft_scifact.md) runs one of the text datasets, this suite all 13.

## Prompt & Scoring

- There are 1,144 samples: 100 queries for most datasets, 34 for Touche-2020 and 10 conversations for TopiOCQA. The prompts are byte for byte those of LOFT's registry (`retrieval_<dataset>_128k_test:few_shot_with_cot`).
- Each of the 100 turns in the conversations is a request of its own, after the model's replies to the turns before it, as the paper describes. (LOFT's public code puts something else there: the dataset's own IDs of the passages that the model named, such as `dev111t0`. The prompt never shows these IDs.)
- Each dataset gets the paper's metric: Recall@1, or MRecall@k where a query can have several gold passages (HotPotQA with k = 2, MuSiQue and QAMPARI with 5, QUEST with 3). MRecall@k counts a reply as right if its first k IDs have all gold passages, or k of them.
- TopiOCQA's corpus has copies of some passages. Each copy of a gold passage is right, as in LOFT's evaluation.
- A reply with an ID that no passage has is wrong, as in LOFT's code. (There, one such reply also drops the other turns of its conversation.)
- `accuracy` is the mean over the datasets, and `headline_metrics` has each of them.
- As in LOFT, requests have top_p 1.0 and no `max_tokens`, so `--max-output-tokens` has no effect. The temperature is 0, or 1.0 with `--thinking`.
- `leaderboard_comparable` is true for a full run at temperature 0, without `--thinking` or decoding penalties, in which no request failed, came back empty or was cut off.
- The results file has the queries without the corpora, which would add 0.5 GB.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals loft_retrieval --max-output-tokens 1024
```

## Requirements

- A context window of about 128,000 tokens. With Gemma 4's tokenizer the longest prompt has 123,351 tokens (Touche-2020).
- 1.4 GB of downloads for the first run, most of it MS MARCO. 18 MB stay in the cache.
- Prefix caching on the server, which is vLLM's default. The prompts of a dataset differ only in the query at their end, and gBench sends them one after the other. Without the cache each of them takes the time of a whole prompt of 128k tokens.

## Check against published scores

Full runs of the suite (greedy, no thinking), next to table 9 of the [Gemma 4 report](https://arxiv.org/abs/2607.02770):

| | Gemma 4 26B-A4B | Gemma 4 E2B |
|---|---|---|
| The suite | 60.9 | 48.9 |
| The same replies, k = 3 for all datasets | 66.4 | 50.7 |
| Gemma 4 report | 66.3 | 50.5 |

The report calls its metric Recall@k and doesn't say which k it has. The suite has the paper's: 1 for most datasets, 2 for HotpotQA, 3 for QUEST, and 5 for MuSiQue and QAMPARI. With k = 3 for all datasets the same replies come within 0.2 points of the report, for both models.

The 26B run took 12 minutes on one H200, with 98% of the prompt tokens from the prefix cache.
