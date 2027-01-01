# CoVoST 2 Speech Translation (`covost2`)

**Pillar:** 9. Audio & Speech Understanding (named-only; included in `--evals audio`)
**Dataset:** [`fixie-ai/covost2`](https://huggingface.co/datasets/fixie-ai/covost2), test split, pinned revision `17c8c81e`. License: `cc0-1.0`, both the translations and the Common Voice clips.

CoVoST 2 ([arXiv 2007.10310](https://arxiv.org/abs/2007.10310)) has short recordings of single sentences with their translations. The suite takes the 21 languages with a translation into English and runs seven of them by default, those of the [Gemma 4 report](https://arxiv.org/abs/2607.02770) (table 7): German, Spanish, French, Italian, Japanese, Russian and Chinese. These are 62,325 clips, 103 hours of speech, and the first run downloads 2.9 GB.

The dataset is a copy with the audio included. Its test splits have the same clips and translations as the authors' files for all 21 languages (96,780 rows).

## Prompt & Scoring

- The model gets the "Automatic Speech Translation" prompt from the [Gemma 4 model card](https://huggingface.co/google/gemma-4-E2B-it): transcribe the clip first, then translate it after the string `English: `. The clip follows the text, as the card recommends.
- The clips go out as they are, 48 kHz MP3 files of at most 15 seconds (25 seconds for the other languages), so `GBENCH_AUDIO_MAX_DURATION_S` has no effect here.
- What follows `English:` in the reply is scored, or the whole reply if it doesn't have it.
- Each language gets corpus BLEU from sacreBLEU with its default options, as in the paper. `accuracy` is the mean over the languages, and `headline_metrics` has the score of each (`de_en_bleu`).
- Runs are greedy, or have temperature 1.0 with `--thinking`. The suite sends no `max_tokens`, so `--max-output-tokens` has no effect on it.
- `leaderboard_comparable` is true for a full, greedy run over the seven default languages, without decoding penalties, in which no request failed, came back empty or was cut off.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals covost2 --max-output-tokens 1024
```

`GBENCH_COVOST2_LANGS` chooses other languages, by the codes `ar`, `ca`, `cy`, `de`, `es`, `et`, `fa`, `fr`, `id`, `it`, `ja`, `lv`, `mn`, `nl`, `pt`, `ru`, `sl`, `sv-SE`, `ta`, `tr` and `zh-CN`:

```bash
GBENCH_COVOST2_LANGS=ja,ru gbench --evals-only \
  --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <hf_model_id> \
  --evals covost2 --max-output-tokens 1024
```

## Requirements

An endpoint that takes MP3 audio, checked with a short silent MP3 clip before the run, and `sacrebleu` (in the `evals` extra). Without either the suite stops with `infra_required`.

## Check against published scores

A full run with Gemma 4 E2B (greedy, no thinking) next to table 7 of the Gemma 4 report:

| | de | es | fr | it | ja | ru | zh | Mean |
|---|---|---|---|---|---|---|---|---|
| gBench | 37.20 | 40.82 | 37.79 | 38.19 | 23.07 | 44.42 | 16.37 | 33.98 |
| gBench, replies and references in lower case and without punctuation except apostrophes | 39.32 | 43.31 | 39.25 | 40.82 | 23.61 | 46.51 | 16.40 | 35.60 |
| Gemma 4 report | 39.2 | 43.2 | 39.2 | 40.8 | 21.4 | 46.4 | 17.9 | 35.4 |

The server of this run ended replies at 1,024 tokens, which three replies reached. Without such a limit, a reply that repeats itself goes on to the end of the context window and lowers the score of its language: in a run of 200 Chinese clips with vLLM and a window of 8,192 tokens, one such reply lowered it from 17.0 to 4.0.

The model card has only a mean, 33.47. Neither document says how its BLEU treats case and punctuation. The report seems to ignore both: for five of the seven languages, the second row is within 0.12 points of it. The CoVoST 2 paper counts both, and so does the suite.
