# MMAU (`mmau`)

Evaluates audio reasoning across speech, environmental sounds, and music on the test-mini split of MMAU-v05.15.25 (1,000 questions).

## Details

- **Pillar**: `9. AUDIO & SPEECH UNDERSTANDING` (named-only; included in `--evals audio`)
- **Dataset**: `gamma-lab-umd/MMAU-test-mini` at revision `ccd9696c` (ungated; cc-by-nc-4.0). The first run downloads 1.2 GB. This is the version that the authors ask to report since May 2025; `lmms-lab/MMAU` and older results have other questions.
- **Metric**: Multiple-choice accuracy (%, higher is better; an option counts by its text, since 16 questions have the right one twice), with per-task breakdowns (`speech_accuracy_pct`, `sound_accuracy_pct`, `music_accuracy_pct`).
- **Prerequisites**: `pip install -e ".[evals]"` (provides `soundfile` for audio decoding) and an audio-capable endpoint (checked with a 0.1 s silent WAV probe; fails closed with `infra_required` if unsupported).
- **Sampling**: Follows the upstream protocol (`send_max_tokens=False`; `--max-output-tokens` is not sent so the server's context window applies).

## Example

```bash
gbench --models org/audio-model --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer org/audio-model --evals mmau --eval-limit 50 \
  --max-output-tokens 1024
```
