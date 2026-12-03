# Evaluation code and experiment settings

Run `python -m evaluation` from the project root. Commands are `list`, `validate`, `prepare`, `run` and `score`. This directory contains runtime code, configuration and tests. Preparation artifacts belong in the local `1234/` directory.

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

BLEU uses pinned SacreBLEU, tokenizer 13a, case-sensitive text, exponential smoothing and corpus aggregation, with a signature. NAVTEX EM averages matches over `message_id`, `datetime` and `category_line` after Unicode NFC and whitespace normalization. Invalid trajectory outputs make official MGDE null/incomplete; valid-only means are diagnostic.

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

Use `--out 1234/runs/...`. Runs write `run.json`, `requests.jsonl` and `responses.jsonl`. Resume requires identical data, prompts, protocol and configuration fingerprints. There is no answer-dependent retry or best-of selection.

An MCQ response line is `{"id":"task/sample_id","response":"Final Answer: B"}`. JSON generation follows its task schema. Missing responses are rejected unless `--allow-incomplete` requests an incomplete diagnostic. `--text-surrogate` is a radio text diagnostic, not the paper audio metric.

`validate` checks data, references, media decoding, CSV alignment, option uniqueness, distributions and checksums. It rejects Chinese characters in public filenames, text and decoded JSON, including code/comments. It detects equivalent degree alternatives (`030°`/`30°`, `033°.75`/`33.75°`) while retaining signs, sides and units, and conservatively checks some missing figures, empty symbols, undefined numbered statements, damaged labels and AIS sentinel meanings. Text checks do not replace expert review or certify every media label.

Quality exclusions need not leave equal answer-position counts. The actual distribution must match the manifest; `answer_position_stats` reports counts and the maximum-position baseline. Normal items are not reshuffled for exact balance. NAVTEX validation rejects complete reference bodies in input and checks coordinates/cancellation IDs. Electronic charts support inherited windows and named regions.

Task instructions, CoT wording and metrics are preserved. `--strict-release` also checks expert/provenance/rights status; current data do not satisfy all strict-release conditions. Counts and some scopes differ from the historical paper. Tests and reference-answer scoring diagnostics verify software plumbing and do not produce model experiment results.

Version `1.3.4-visual-en` restores 35 samples with reviewed English-localized media. The manifest identifies the 11 visual derivatives and hashes. Original question windows and answer keys are retained; five edited ship photographs now use PNG paths. This preprocessing changes the image variant and dataset fingerprint, so results from a previous version must not be silently resumed or reused. No base task prompt, CoT instruction, metric or inference parameter changes are introduced.

NAVTEX dispatch briefs use the transmission order for the header and the operational report for the body. The benchmark scores all 101 generation records, including repeated reports. Compare runs on the same dataset revision.
