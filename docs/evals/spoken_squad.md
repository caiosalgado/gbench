# Spoken-SQuAD (`spoken_squad`)

Evaluates spoken extractive question answering on `AudioLLMs/spoken_squad_test` (`test` split), where the passage is audio and the question is text.

## Details

- **Pillar**: `9. AUDIO & SPEECH UNDERSTANDING` (named-only; included in `--evals audio`)
- **Dataset**: `AudioLLMs/spoken_squad_test` at revision `b55aab98` (ungated; no SPDX license declared on Hub)
- **Audio**: Passages run from 12 s to 305 s and are sent whole (for 42% of the questions the passage is longer than 60 s). For a model that rejects long clips, set `GBENCH_AUDIO_MAX_DURATION_S`; the result is then marked not leaderboard-comparable, because some answers are only spoken after the cut.
- **Metric**: SQuAD Token F1 (%, higher is better) as the headline score, plus Exact Match (`exact_match_pct`) in `headline_metrics`.
- **Prerequisites**: `pip install -e ".[evals]"` (provides `soundfile` for audio decoding) and an audio-capable endpoint (checked with a 0.1 s silent WAV probe; fails closed with `infra_required` if unsupported).
- **Sampling**: Follows the upstream protocol (`send_max_tokens=False`; `--max-output-tokens` is not sent so the server's context window applies).

## Example

```bash
gbench --models org/audio-model --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer org/audio-model --evals spoken_squad --eval-limit 50 \
  --max-output-tokens 1024
```
