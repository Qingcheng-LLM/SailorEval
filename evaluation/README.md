# Evaluation code and experiment settings

Run `python -m evaluation` from the project root. Commands are `list`, `validate`, `prepare`, `run` and `score`. This directory contains runtime code, configuration and tests.

The evaluation code and configuration are licensed under [Apache-2.0](../LICENSE). Dataset contributions and third-party assets are governed separately by [DATA_LICENSE.md](../DATA_LICENSE.md). External dependencies and model weights retain their own licenses.

## Paper alignment

Task instructions are in `configs/prompts.json`. `configs/protocol.json` distinguishes paper-defined settings from added defaults. `configs/paper_models.json` records 21 historical model labels. Unavailable runtime snapshots, weight revisions and expert annotations remain unspecified.

|Component|Implementation|
|---|---|
|Zero-shot|No demonstrations, retrieval or external tools for answering|
|MCQs and classification|Accuracy on a 0–100 scale; invalid outputs count as incorrect|
|Radio generation|Generated audio, independent Whisper Large-v3 ASR, then corpus BLEU|
|NAVTEX generation|`0.8 * fixed-field EM + 0.2 * body BLEU`|
|Trajectory prediction|Mean GeographicLib WGS84 geodesic distance in kilometres|
|CoT|Eight configured tasks using the same additional reasoning instruction|
|Modality ablation|Remove audio/images on three configured tasks; retain text without substituting reference transcripts|

Added defaults: seed 42, temperature 0, top-p 1; maximum output lengths 1,024 tokens for Direct and 4,096 for CoT; concurrency 1; network retries 2; timeout 180 seconds. Unsupported parameters must be explicit in `omit_parameters`; effective values are recorded.

BLEU uses pinned SacreBLEU, tokenizer 13a, case-sensitive text, exponential smoothing and corpus aggregation, with a signature. NAVTEX EM averages matches over `message_id`, `datetime` and `category_line` after Unicode NFC and whitespace normalization. MGDE requires a valid coordinate prediction for every selected sample. If one is missing or invalid, the scorer reports the official MGDE as null and lists the mean for valid predictions separately.

## Interfaces and credentials

Copy `configs/model.example.json` to a private `*.local.json` file. Set exact model ID, revision, capabilities and a verified endpoint. The example contains only the official OpenAI base URL, `https://api.openai.com/v1`. Unknown provider endpoints may stay empty in templates; the built-in API adapter requires an explicit URL before calling a provider. It does not silently select a host from the environment.

Provide credentials only through the environment variable named by `api_key_env` (example: `SAILOREVAL_API_KEY`). Inline credentials, credential-bearing URLs and configured environment secrets are rejected before metadata is written. Use HTTPS for remote APIs; HTTP is limited to loopback. URLs must not contain user information, query parameters or fragments. Raw provider/initialization exceptions are omitted from saved/printed failures; error class and an available numeric HTTP status are retained.

Private configurations, `.env` files and key/certificate files are ignored by Git. `run.json` stores accepted configuration and environment-variable names, never environment-variable values. Unknown endpoints are not guessed from historical model labels.

Audio generation also needs independent ASR:

```json
{
  "capabilities": ["text", "audio_output"],
  "voice": "REPLACE_WITH_A_SUPPORTED_VOICE",
  "asr": {
    "adapter": "evaluation.adapters.whisper_asr:Adapter",
    "checkpoint_path": "/absolute/path/to/large-v3.pt",
    "model_name": "Whisper Large-v3",
    "device": "cpu"
  }
}
```

Local ASR requires `openai-whisper`, compatible PyTorch and ffmpeg. Weights are not automatically downloaded. Checkpoint SHA-256 is recorded. Added defaults: English, temperature 0, beam size 1, fp16 false, previous-text conditioning disabled. A provider transcript does not replace independent ASR. For Whisper + Qwen3-8B, use `evaluation.adapters.asr_then_chat:Adapter`, put Whisper settings in `pipeline_asr`, and configure the real Qwen deployment at the top level. This adapter accepts audio-understanding tasks only.

## Outputs and validation

Use `--out results/...`. Runs write `run.json`, `requests.jsonl` and `responses.jsonl`. Resume requires identical data, prompts, protocol and configuration fingerprints. There is no answer-dependent retry or best-of selection.

An MCQ response line is `{"id":"task/sample_id","response":"Final Answer: B"}`. JSON generation follows its task schema. By default the scorer requires a response for every selected sample. Use `--allow-incomplete` to inspect a partial model run with the full scoring denominator. For radio generation, `--text-surrogate` scores text directly as a diagnostic. The paper metric uses generated audio and an independent ASR transcript.

`validate` checks sample counts, answer and option fields, input references, file checksums, media decoding and trajectory alignment. It also checks public text for English-language release requirements.

The validator compares answer-position counts with the manifest and reports the majority-position baseline. NAVTEX checks cover coordinates, cancellation identifiers and reference-body leakage. Electronic chart checks cover both chart windows and named regions.

Use `--strict-release` to include the recorded expert review, source provenance, rights and paper-count checks in the exit status. See the manifest’s `release_status` fields for the current evidence. Unit tests exercise the scoring code with known answers. To measure model performance, run `run` with a model configuration and `score` its saved responses.

NAVTEX dispatch briefs use the transmission order for the header and the operational report for the body. The benchmark scores all 101 generation records, including repeated reports. Compare runs on the same dataset revision.
