# MMAU (`mmau`)

Evaluates audio reasoning across speech, environmental sounds, and music on `lmms-lab/MMAU` (`test_mini` split).

## Details

- **Pillar**: `9. AUDIO & SPEECH UNDERSTANDING` (named-only; included in `--evals audio`)
- **Dataset**: `lmms-lab/MMAU` at revision `bd099996` (ungated; no SPDX license declared on Hub). The first run downloads the `test_mini` split (1.2 GB).
- **Metric**: Multiple-choice accuracy (%, higher is better), with per-task breakdowns (`speech_accuracy_pct`, `sound_accuracy_pct`, `music_accuracy_pct`).
- **Prerequisites**: `pip install -e ".[evals]"` (provides `soundfile` for audio decoding) and an audio-capable endpoint (checked with a 0.1 s silent WAV probe; fails closed with `infra_required` if unsupported).
- **Sampling**: Follows the upstream protocol (`send_max_tokens=False`; `--max-output-tokens` is not sent so the server's context window applies).

## Example

```bash
gbench --models org/audio-model --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer org/audio-model --evals mmau --eval-limit 50 \
  --max-output-tokens 1024
```
