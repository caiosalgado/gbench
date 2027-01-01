# MTOB (`mtob`)

**Pillar:** 4. Long Context & Retrieval (`--evals all`)
**Dataset:** [`lukemelas/mtob`](https://github.com/lukemelas/mtob) on GitHub, pinned commit `0f5c939d`. License: CC BY 4.0. The download has 0.9 MB.

MTOB, Machine Translation from One Book ([arXiv 2309.16575](https://arxiv.org/abs/2309.16575)), has sentences in Kalamang, a language with fewer than 200 speakers and almost no text on the web. The model has to learn it from the prompt. There are 50 sentences to translate from English into Kalamang (`eng_kgv`) and 50 others from Kalamang into English (`kgv_eng`).

## Prompt & Scoring

- The prompt is the one of the [Gemini 1.5 report](https://arxiv.org/abs/2403.05530) (section 12.16.13). It has a grammar book, a word list and 375 translated sentences. The report doesn't show how a line of the word list looks. In gBench it is `word (part of speech): meaning`, or `meaning: word` for the translation into Kalamang.
- By default the book is the authors' version of about 100,000 tokens, with the chapters they found most important (their `grammar_book_for_claude_long.txt`). The Gemini 1.5 and Gemma 4 reports also have half a book of about that length, but don't say which half. `GBENCH_MTOB_BOOK=full` takes the whole book.
- Each direction gets corpus chrF from sacreBLEU with its default options. The paper doesn't name its options, but with these the authors' human translations get the paper's scores (see below). `eval.py` in the authors' repository removes all punctuation first, which gives 57.35 and 52.55. `accuracy` is the mean of the two directions, and `headline_metrics` has both.
- The whole reply is scored. For the Gemini 1.5 report, text around the translation was removed by hand.
- Runs are greedy, or have temperature 1.0 with `--thinking` (the Gemini 1.5 report: default sampling). The suite sends no `max_tokens`, so `--max-output-tokens` has no effect on it.
- `leaderboard_comparable` is true for a full, greedy run without decoding penalties in which no request failed, came back empty or was cut off.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals mtob --max-output-tokens 1024
```

## Requirements

- A context window of about 128,000 tokens, or 256,000 for the full book. If the endpoint reports a window that is too small, the suite stops with `infra_required` before the first request. Each of the 100 prompts is processed in full, because it starts with the sentence to translate.
- `sacrebleu` (in the `evals` extra).

The authors encrypt their data to keep it out of training sets, and gBench stores it as it is. But the results file has the prompts and the sentences in plain text, so please don't publish it.

## Check against published scores

Full runs of the suite (greedy, no thinking), next to table 9 of the [Gemma 4 report](https://arxiv.org/abs/2607.02770), and the translations of a human who learned Kalamang from the same book:

| | English to Kalamang | Kalamang to English |
|---|---|---|
| The authors' human translations, scored by the suite | 57.04 | 51.58 |
| The paper's scores for them | 57.0 | 51.6 |
| Gemma 4 26B-A4B, half book | 48.98 | 43.64 |
| Gemma 4 report | 50.0 | 45.0 |
| Gemma 4 26B-A4B, full book | 47.79 | 43.48 |
| Gemma 4 report | 48.9 | 42.7 |
| Gemma 4 E2B, half book | 26.27 | 26.49 |
| Gemma 4 report | 15.4 | 28.2 |

The 26B model is within 1.4 points of the report in all four scores. A score over 50 sentences has a standard error of 2 to 3 points. E2B is close to the report from Kalamang to English, but 11 points above it from English to Kalamang. The reason for that isn't known.
