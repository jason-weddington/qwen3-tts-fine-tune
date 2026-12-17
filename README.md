# qwen3-tts-fine-tune

Reusable dataset curation, guided recording, CUDA fine-tuning, epoch auditioning, and Apple Silicon MLX export harness for custom-speaker voices on `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (and `0.6B-Base`).

## Goals

- Build a repeatable, voice-agnostic workflow (`curate` / `record` -> `prepare` -> `train` -> `eval-epochs` -> `export-mlx`) driven by per-voice configuration files (`voice.toml`) so any new speaker can be trained without duplicating ad-hoc scripts.
- Keep audio quality clean by preferring lossless PCM inputs, scoring clips on SNR/clipping/duration before training, preserving raw unedited transcripts aligned to spoken audio, and supporting a guided native 24/48 kHz recorder when existing archives are band-limited or noisy.
- Wrap the official `QwenLM/Qwen3-TTS` `prepare_data.py` (12Hz speech tokenizer) and `sft_12hz.py` full fine-tuning pipeline in isolated `uv` environments (supporting CUDA 12.8+ / Blackwell GPUs) and convert selected epoch checkpoints to quantized Apple Silicon MLX weights via `mlx-audio`.

## Architecture

- **`src/qwen3_tts_ft/`:** core Python package containing config schemas, acoustic cleanliness scoring, dataset curating (Scriber `library/<id>/` and generic WAV+transcript directories), guided recording, CUDA training/evaluation wrappers, and MLX export/verification helpers.
- **`scripts/`:** thin shell entrypoints (`gate.sh` for local/CI verification, `setup-cuda.sh` for provisioning isolated CUDA training environments, and optional convenience wrappers).
- **`tests/`:** fast deterministic offline `pytest` suite using synthetic WAVs and fake subprocess runners so every module is verified on CPU-only Linux and macOS hosts.

## Workflow Overview

1. **Curate or record clean audio:** either rank and extract 10–30 minutes of quiet-room lossless speech clips into `train_raw.jsonl` + `ref.wav`, or record fresh 24/48 kHz mono PCM prompts with live level/noise feedback.
2. **Prepare 12Hz audio codes:** run the official `Qwen3-TTS-Tokenizer-12Hz` preprocessing step on the curated JSONL manifest.
3. **Fine-tune (`sft_12hz.py`):** train a dedicated custom speaker token on `Qwen/Qwen3-TTS-12Hz-1.7B-Base` in `bf16` with per-epoch checkpoints.
4. **Audition epochs & export to MLX:** synthesize fixed validation prompts across each saved epoch, pick the most natural checkpoint, and convert it via `mlx_audio.convert` (default 8-bit) for real-time local inference.

## Quality Gate

Run `bash scripts/gate.sh` to execute formatting, linting (`ruff`), and offline unit tests (`pytest`).
