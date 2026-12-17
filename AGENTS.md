# AGENTS.md — qwen3-tts-fine-tune

## Purpose

This repository is a reusable, voice-agnostic fine-tuning harness for `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (and `0.6B-Base`) covering dataset curation, guided native recording, CUDA SFT training, epoch auditioning, and Apple Silicon MLX conversion.

## Engineering Rules

- **Keep deployment specifics out of the repo:** never hardcode personal hostnames, usernames, local `/Users/...` or `/home/...` paths, or speaker-specific data inside code, defaults, or docs. All machine paths, audio roots, and speaker names must come from CLI flags, environment variables, or per-voice `voice.toml` configs stored outside git.
- **CPU-only testability:** core modules and `pytest` suites must run fast and deterministically on Linux and macOS without a CUDA GPU, MLX hardware, or network/model downloads. Isolate GPU (`torch`, `qwen-tts`, `flash-attn`) and Apple Silicon (`mlx-audio`) dependencies behind optional extras or subprocess boundaries.
- **Fail closed on audio & data quality:** default to lossless PCM inputs (`--allow-lossy` must be explicit for AAC/M4A), prefer raw ASR transcripts (`transcript.raw.txt`) over LLM-rewritten text, validate WAV sample rates/channels/duration before emitting manifests, and never silently swallow subprocess exit codes.
- **Simple, earned complexity:** prefer clean Python standard library + minimal well-known scientific deps (`numpy`, `soundfile`, `scipy` only where needed) and wrap the official `QwenLM/Qwen3-TTS` training scripts rather than reimplementing PyTorch training loops from scratch.
- **Markdown formatting:** write one physical line per paragraph or bullet item; never hard-wrap prose across lines.
- **Conventional commits & quality gate:** use conventional commit messages, develop on feature branches rebased onto `origin/main`, and verify `bash scripts/gate.sh` passes cleanly before submitting.
