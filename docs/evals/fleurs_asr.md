# FLEURS Multilingual ASR (`fleurs_asr`)

Evaluates multilingual automatic speech recognition on `google/fleurs` (`test` split).

## Details

- **Pillar**: `9. AUDIO & SPEECH UNDERSTANDING` (named-only; included in `--evals audio`)
- **Dataset**: `google/fleurs` at revision `70bb2e84` (`cc-by-4.0`, ungated). The first run downloads the test set of every selected language, 5.1 GB for the default ten.
- **Languages**: Defaults to 10 configs (`en_us`, `es_419`, `fr_fr`, `de_de`, `pt_br`, `cmn_hans_cn`, `ja_jp`, `ko_kr`, `hi_in`, `ar_eg`). Override with `GBENCH_FLEURS_LANGS` (comma-separated).
- **Metric**: Corpus WER (%) for space-delimited languages and corpus CER (%) for CJK/Thai/Lao languages, reported as the macro average `macro_wer_cer_pct` (lower is better) with per-language breakdowns.
- **Prerequisites**: `pip install -e ".[evals]"` (provides `soundfile` for audio decoding) and an audio-capable endpoint (checked with a 0.1 s silent WAV probe; fails closed with `infra_required` if unsupported).
- **Sampling**: Follows the upstream protocol (`send_max_tokens=False`; `--max-output-tokens` is not sent so the server's context window applies).

## Example

```bash
GBENCH_FLEURS_LANGS=en_us,es_419,ja_jp \
gbench --models org/audio-model --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer org/audio-model --evals fleurs_asr --eval-limit 30 \
  --max-output-tokens 1024
```
