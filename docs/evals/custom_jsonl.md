# custom_jsonl

Run your own evaluation from a JSONL file (no plugin, no code).

> **Note:** `custom_jsonl` is *not* part of `--evals all` (it needs a file argument). Pass
> it explicitly with `--eval-custom-jsonl`, or see it listed via `gbench --list evals`.

## Usage
```bash
gbench --evals-only \
       --eval-custom-jsonl /path/to/my_eval.jsonl \
       --remote-endpoint http://127.0.0.1:8000/v1 \
       --tokenizer google/gemma-4-26B-A4B-it \
       --max-output-tokens 16384
```

## File format
One JSON object per line, in UTF-8 (a byte order mark is ignored). Either a chat-style `messages` list or a bare `prompt`:

```jsonl
{"prompt": "What is the capital of France?", "answer": "Paris", "category": "geography"}
{"messages": [{"role": "user", "content": "2+2?"}], "answer": "4"}
```

| Field | Required | Meaning |
|---|---|---|
| `prompt` *or* `messages` | yes | the request sent to the model (`question` or `input` is read as the prompt too); a line with none of these stops the run with an error naming the line (it would silently shrink the denominator) |
| `gold` / `answer` | no | expected answer (first present of `gold`, `answer`, `gold_answer`, `target`); without it the sample cannot be scored |
| `category` | no | groups rows in `category_accuracy` (`domain` is read when `category` is absent) |
| `eval_type` | no | how the row is scored (default `contains`); one of `contains`, `exact`, `numeric`, `multiple_choice` (also `mc`, `letter`): any other value stops the run with an error naming the line and the allowed values |
| `answer_from` | no | `numeric` rows only: `final` scores the final answer the response states, not every number in it. See [Final answer and tolerance](#final-answer-and-tolerance) |
| `tolerance` | no | `numeric` rows only: how far the number may be from the gold, in the gold's units (default: less than 1e-4) |

## Scoring
Deterministic, using the strategy the row declares in `eval_type`:

| `eval_type` | Passes when |
|---|---|
| `contains` *(default)* | the response equals the gold or contains it as a whole token (case-insensitive; no letter, digit or underscore right before or after it, so `Au` is not found in `because` and `4` not in `14`); failing that, a one-letter gold passes when the model's stated choice is that letter, and a gold that is only a number (a sign, thousands commas, a currency symbol and a percent sign are allowed: `$1,200`, `12%`) when some number in the response equals it within 1e-4. A gold with a unit or a word (`$2.5 million`, `30 days`, `Q3`) passes only as a whole token |
| `exact` | the whole response, surrounding whitespace stripped, equals the gold (case-insensitive), nothing else |
| `numeric` | some number in the response equals the gold within 1e-4. A number with commas is read both ways, as one number with comma-grouped thousands (`299,792,458`, `1,234.5`) and as a list (`85,90,100`, `(100,200)`), and passes when either reading holds the gold. See [Numeric golds](#numeric-golds) for signs, units and labels |
| `multiple_choice` (also `mc`, `letter`) | the model's *stated* choice is the gold letter A-J: a boxed letter, else the letter after the last answer anchor that has one, else a label that opens the reply (`B. Mars`) unless the reply then walks through the options in order or ends on another letter, else the last standalone letter. The article `a`, the pronoun `I` and the letters of `I'd` or `e.g.` are not options; `A` directly before a capitalized word with no punctuation (`A Venus`) is read as the article |

An `eval_type` outside those values is an error, never scored as `contains`. Under `contains` a
one-letter gold still passes a response that uses that letter as a word (`B` in `plan B`), so give
such rows `multiple_choice`; give numeric golds `numeric`.

### Numeric golds
How `numeric` reads the gold and the response:

- **Units** are not compared: `5 percent`, `3 years` and `$1,200` are 5, 3 and 1200. An exponent is
  part of the number (`1.2e6`).
- **A minus** counts directly before the number or its currency: `-1200`, `-$1,200`, `$-1,200`, and
  the same with the Unicode minus. Brackets do not make a number negative.
- **A hyphen after a digit, a letter or a percent sign** is not a minus, and the number after it is
  not read, comma groups included: `10-20` and `10-20,300` hold 10, `2025-12-23` holds 2025.
- **Digits in a word that starts with a letter** (`Q3`, `v1.2`, `GPT-4`) count only when the response
  has no other number. `5k`, `10x` and `3rd` hold 5, 10 and 3.
- **Thousands in a gold** are groups of exactly three digits with one separator throughout: `1,200`,
  `1 200`, `1'200`, `1_200`, `1{,}200`. `85,90,100`, `1,2`, `1 2`, `0,125` and `12,34,567` are not one
  number. Brackets do not change this: `(100,200)` is 100200, as `(1,200)` is 1200, so write a pair
  with a space, `(100, 200)`.
- **A gold that is not one number** (`10-20`, `85,90,100`, `Q3 2025`, `N/A`) passes when the response
  contains it as a whole token. The run logs a warning naming the lines of such golds.

### Final answer and tolerance
By default a `numeric` row passes when any number in the response is the gold, so a wrong answer
passes when the gold appears in its working, and a rounded answer fails. Two optional fields change
that for one row; rows without them score as before.

```jsonl
{"prompt": "We closed 120 deals and won 30. What is the win rate in percent? End with: Answer: <number>", "gold": 25, "eval_type": "numeric", "answer_from": "final"}
{"prompt": "2 of 3 renewals closed. What share is that in percent? End with: Answer: <number>", "gold": 66.67, "eval_type": "numeric", "answer_from": "final", "tolerance": 0.05}
```

**`"answer_from": "final"`** reads one text: the last `\boxed{}`, else the line after the last
`Answer:` (or `Final answer:`, or `answer is` directly before a number), else the whole response. That
text must hold exactly one number, and that number is compared with the gold.

| Response, gold 25 | Read as | Result |
|---|---|---|
| `30 of 120 were won. Answer: 25%` | 25 | passes |
| `25 of 100 were won. Answer: 30%` | 30 | fails |
| `The win rate is 25%.` | 25 | passes |
| `The win rate is 25%, from 120 deals` | no final answer | fails, counted |
| `Answer: 25% (30 of 120)` | no final answer | fails, counted |

- **A response that states no final answer** (no number in that text, or several) is scored as
  incorrect, and the result counts it in `no_final_answer_responses`. No number is picked from
  several, since that could pass a number of the working.
  End the prompt with `End with: Answer: <number>` to avoid it, and check the count before
  comparing models.
- `1,200` is one number here, never also 1 and 200. `1 200`, `10-20`, `1/2` and `10^6` are several.
  Signs, units and labels are read as [above](#numeric-golds): `- 1,200` with a space is 1200.

**`"tolerance": 0.05`** passes a number at most that far from the gold: with gold 66.67, 66.62 and
66.72 pass and 66.73 does not. It is absolute, not a share of the gold. Without `answer_from` it
applies to every number in the response, so a wide tolerance passes more of the working.

Either field on another `eval_type`, any other value, or a gold that is not one number stops the run
with an error naming the line. `null` is the same as leaving the field out.

Rows with no gold cannot be scored and are reported as incorrect rather than silently
passed. Supply a gold for every row you want measured.

The run summary prints a 95% interval under the score, for example `58.40-91.93%` for 16 right of 20.
It takes each row as an independent question: with several rows about one document, or one question
reworded, the true uncertainty is larger. A file with the same row twice gets no interval. See
[docs/results.md](../results.md).

## Run knobs
`--eval-limit N` draws up to N rows across categories. With `--shard`, gBench first
splits the nonblank rows round-robin, then draws up to N rows from this shard.
Renaming the file keeps the same sample. Even with a limit, gBench reads and
validates the whole file and holds all rows in memory.

`--eval-concurrency` (default `--batch-sizes[0]`) sets
the request concurrency; `--eval-thinking` enables the model's reasoning channel. With
`--eval-thinking`, set a `--max-output-tokens` large enough for the reasoning (e.g. 65536): a
reply cut off by that budget is scored on what arrived and counted in
`truncated_responses`.

The run logs its planned workload in one line at its start (for example `[<file stem>]
--eval-limit 5: 5 sample(s) x 1 attempt = 5 generations`) and records it in the result as
`eval_limit_plan` (`limit`, `samples`, `per_setting`, `attempts_per_sample`, `generations`).
