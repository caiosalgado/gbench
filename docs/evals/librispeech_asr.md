# LibriSpeech ASR (`librispeech_asr`)

Evaluates English automatic speech recognition on `openslr/librispeech_asr` (`clean` and `other` configs, `test` split).

## Details

- **Pillar**: `9. AUDIO & SPEECH UNDERSTANDING` (named-only; included in `--evals audio`)
- **Dataset**: `openslr/librispeech_asr` at revision `71cacbfb` (`cc-by-4.0`, ungated). The first run downloads the two test sets (0.7 GB).
- **Input format**: 16 kHz mono 16-bit PCM WAV sent as OpenAI/vLLM `input_audio` content parts
- **Metric**: Corpus Word Error Rate (WER %, lower is better). Reports `test_clean_wer_pct`, `test_other_wer_pct`, and their unweighted average `avg_wer_pct`.
- **Normalization**: Reference and transcript first go through the English text normalizer of OpenAI's Whisper (v20250625, vendored in `gbench/third_party/_whisper_vendor/`), as in Whisper's paper, Qwen2-Audio's evaluation code and lmms-eval. LibriSpeech's references are in capitals, without punctuation and with numbers and titles spelled out; the normalizer reads `Mr.` like `MISTER` and `1862` like `EIGHTEEN SIXTY TWO`, expands contractions, and levels British and American spellings. gbench reads a curly apostrophe as a straight one first, and gives a reply that the normalizer can't handle (more than 5,000 characters, or a number of more than 4,300 digits) the simpler normalization of `fleurs_asr`. Results from before this normalizer are not comparable: the same transcripts of two Whisper models came out 0.5 to 0.7 points higher.
- **Prerequisites**: `pip install -e ".[evals]"` (provides `soundfile` for FLAC decoding, and `regex` and `more-itertools` for the normalizer) and an audio-capable endpoint (verified up front with a 0.1 s silent WAV capability probe; text-only or vision-only endpoints fail closed with `infra_required`).
- **Sampling**: Follows the upstream protocol (`send_max_tokens=False`; `--max-output-tokens` is not sent so the server's context window applies).

## Example

```bash
gbench --models org/audio-model --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer org/audio-model --evals librispeech_asr --eval-limit 50 \
  --max-output-tokens 1024
```
