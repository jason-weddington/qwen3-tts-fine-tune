# qwen3-tts-fine-tune

Reusable dataset curation, guided recording, NVIDIA CUDA 12.8 and Apple Silicon Metal/MPS fine-tuning, epoch auditioning, and Apple Silicon MLX export harness for custom-speaker voices on `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (and `0.6B-Base`).

## Goals

- Build a repeatable, voice-agnostic workflow (`curate` / `record` -> `verify-env` -> `prepare` -> `train` -> `eval-epochs` -> `export-mlx`) driven by per-voice configuration files (`voice.toml`) so any new speaker can be trained without duplicating ad-hoc scripts.
- Keep audio quality clean by preferring lossless PCM inputs, scoring clips on SNR/clipping/duration before training, preserving raw unedited transcripts aligned to spoken audio, and supporting a guided native 24/48 kHz recorder when existing archives are band-limited or noisy.
- Wrap the official `QwenLM/Qwen3-TTS` `prepare_data.py` (12Hz speech tokenizer) and `sft_12hz.py` full fine-tuning pipeline in isolated `uv` environments—supporting both NVIDIA CUDA 12.8+ (`.venv-cuda` via `scripts/setup-cuda.sh`) and Apple Silicon Metal/MPS (`.venv-mps` via `scripts/setup-mps.sh`)—and convert selected epoch checkpoints to quantized Apple Silicon MLX weights via `mlx-audio`.

## Architecture

- **`src/qwen3_tts_ft/`:** core Python package containing config schemas, acoustic cleanliness scoring, dataset curating (Scriber `library/<id>/` and generic WAV+transcript directories), guided recording, CUDA and Apple Silicon MPS training/evaluation wrappers (`--backend auto|cuda|mps`, `--cuda-venv`, `--mps-venv`), and MLX export/verification helpers.
- **`scripts/`:** thin shell entrypoints (`gate.sh` for local/CI verification, `setup-cuda.sh` for provisioning isolated CUDA 12.8 training environments, `setup-mps.sh` for provisioning isolated Apple Silicon Metal/MPS training environments, and optional convenience wrappers).
- **`tests/`:** fast deterministic offline `pytest` suite using synthetic WAVs and fake subprocess runners so every module is verified on CPU-only Linux and macOS hosts.

## Workflow Overview

1. **Provision a training environment:** run `bash scripts/setup-cuda.sh` for NVIDIA CUDA 12.8 (`.venv-cuda`) or `bash scripts/setup-mps.sh` for Apple Silicon Metal/MPS (`.venv-mps`), then verify with `qwen3-tts-ft verify-env` (passing `--backend auto|cuda|mps` and `--cuda-venv` / `--mps-venv` as needed; `auto` prefers MPS on Apple Silicon and CUDA elsewhere).
2. **Curate or record clean audio:** either rank and extract 10–30 minutes of quiet-room lossless speech clips into `train_raw.jsonl` + `ref.wav`, or record fresh 24/48 kHz mono PCM prompts with live level/noise feedback.
3. **Prepare 12Hz audio codes:** run `qwen3-tts-ft prepare` (`Qwen3-TTS-Tokenizer-12Hz` preprocessing) on the curated JSONL manifest; `--device` defaults to `mps` on Apple Silicon MPS and `cuda:0` on CUDA (`PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically for MPS).
4. **Fine-tune (`sft_12hz.py`):** run `qwen3-tts-ft train` to train a dedicated custom speaker token on `Qwen/Qwen3-TTS-12Hz-1.7B-Base` in `bf16` with per-epoch checkpoints on either CUDA or MPS (`--backend` / `--mps-venv` supported).
5. **Audition epochs & export to MLX:** run `qwen3-tts-ft eval-epochs` across each saved epoch checkpoint (`--device` defaults to `mps` or `cuda:0` per backend), pick the most natural checkpoint, and convert it via `export-mlx` (`mlx_audio.convert`, default 8-bit) for real-time local inference.

## Quality Gate

Run `bash scripts/gate.sh` to execute formatting, linting (`ruff`), and offline unit tests (`pytest`).
