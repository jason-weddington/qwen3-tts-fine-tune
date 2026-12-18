# qwen3-tts-fine-tune

Reusable dataset curation, offline 1-on-1 meeting speaker extraction, local Apple Silicon MLX transcription, guided 24/48 kHz recording, NVIDIA CUDA 12.8 and Apple Silicon Metal/MPS fine-tuning, per-epoch auditioning, and Apple Silicon MLX export harness for custom-speaker voices on `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (and `0.6B-Base`).

## Capabilities & Hardware Targets

- **Apple Silicon Mac (MacBook Pro / Mac Studio with Metal/MPS + MLX):** run the entire pipeline 100% locally and offline—including 1-on-1 meeting speaker extraction (`extract-speaker`), Whisper transcription (`transcribe-mlx`), dataset curation (`curate`), 12Hz audio tokenization (`prepare`), full `bfloat16` SFT fine-tuning (`train` on Metal/MPS), per-epoch auditioning (`eval-epochs`), and 8-bit/`bf16` MLX quantization (`export-mlx`). Recommended: 64–128 GB unified memory for `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (32+ GB for `0.6B-Base`).
- **NVIDIA GPU (Linux / Windows WSL with CUDA 12.8+):** run fast GPU fine-tuning on RTX 4090 / RTX 5090 / workstation GPUs via `.venv-cuda` (`scripts/setup-cuda.sh`) with identical checkpoint format (`checkpoint-epoch-<N>`). Transfer the chosen epoch checkpoint to an Apple Silicon Mac to run `export-mlx` for local Mac inference.
- **Same checkpoints, automatic backend selection:** `--backend auto` (the default across `verify-env`, `extract-speaker`, `prepare`, `train`, and `eval-epochs`) automatically picks `mps` on Apple Silicon Macs and `cuda` elsewhere. Both backends produce standard Hugging Face checkpoints with identical layouts and `config.json` speaker metadata.
- **No `flash-attn` or system `sox` required:** `train_worker.py` automatically falls back to PyTorch SDPA (`attn_implementation="sdpa"`), resolves Hugging Face repo IDs to local snapshots, and injects an `Accelerator` `project_dir` fallback for TensorBoard. A harmless `SoX could not be found!` stderr warning from upstream `qwen-tts` may appear during training/eval and can be ignored.

## Prerequisites

- **`uv` and `git`** installed and on `PATH` (setup scripts provision isolated Python 3.12 virtual environments automatically; core package supports Python 3.11+).
- **Audio decoding for compressed recordings (`.m4a`, `.mp4`, `.mov`, etc.):** macOS uses built-in `afconvert` automatically (install `ffmpeg` via Homebrew only if you need `--stream-index` on multi-track video containers); Linux requires `ffmpeg` on `PATH`.
- **NVIDIA CUDA 12.8+ hosts:** an NVIDIA driver supporting CUDA 12.8+ (`nvidia-smi` working) and at least 24 GB VRAM recommended for `1.7B-Base` at `--batch-size 2`.
- **Gitignored workspace path:** store intermediate recordings, extracted clips, datasets, checkpoints, and exports under `runs/<speaker>/` (already ignored by `.gitignore`) so the repository stays clean.

## Environment Setup

### Option 1: Apple Silicon MacBook Pro / Mac Studio (Metal/MPS + MLX)

Keep PyTorch/MPS training (`.venv-mps`) and Apple Silicon MLX transcription/export (`.venv-mlx`) in two separate virtual environments so their dependency trees stay conflict-free:

```sh
# 1. Provision isolated Metal/MPS training environment (.venv-mps) and clone vendor/Qwen3-TTS
bash scripts/setup-mps.sh

# 2. Provision isolated MLX environment (.venv-mlx) for transcribe-mlx and export-mlx
uv venv .venv-mlx --python 3.12
uv pip install --python .venv-mlx/bin/python -e . mlx-audio

# 3. Verify Metal/MPS environment, PyTorch, qwen-tts, and upstream Qwen3-TTS scripts
.venv-mps/bin/qwen3-tts-ft verify-env --backend mps
```

Expected output confirms Python 3.12, PyTorch with MPS available, `qwen_tts`, and your Apple Silicon device name and unified memory size.

### Option 2: NVIDIA GPU (CUDA 12.8+)

```sh
# 1. Provision isolated CUDA 12.8 environment (.venv-cuda) and clone vendor/Qwen3-TTS
bash scripts/setup-cuda.sh

# 2. Verify CUDA visibility, PyTorch CUDA build, qwen-tts, and upstream Qwen3-TTS scripts
.venv-cuda/bin/qwen3-tts-ft verify-env --backend cuda
```

Both setup scripts support `--dry-run`, `--help`, and environment overrides (`MPS_VENV`, `CUDA_VENV`, `MPS_PYTHON`, `CUDA_PYTHON`, `PYTORCH_CUDA_INDEX_URL`, `QWEN3_TTS_REPO_DIR`).

## Choosing Clean Training Data (Important for Voice Quality)

- **Tone and delivery match your training clips:** Qwen3-TTS fine-tuning faithfully reproduces the speaking style, energy, and room sound of the input audio. Quiet, flat dictation clips produce a quiet, flat synthetic voice; natural conversational speech from 1-on-1 calls or expressive studio prompts produces a much warmer, more human voice.
- **Target volume:** aim for **15–25 minutes** of clean 2–12 second mono clips (roughly 150–300 clips). Under ~5 minutes risks weak speaker lock; above ~30 minutes rarely improves quality and slows down each epoch.
- **Anchor `ref.wav` deliberately:** during fine-tuning and inference, `ref.wav` strongly anchors the custom speaker's timbre and energy. Pick a clean 5–15 second solo utterance in your desired conversational tone and pass it via `--ref-audio` to `curate` (and as `--ref-voice` to `extract-speaker`).
- **Avoid style `--tts-instruct` prompts on fine-tuned `Base` checkpoints:** custom speakers trained on `Qwen3-TTS-12Hz-1.7B-Base` are most stable when synthesized without free-form style instructions (which can shift perceived room/mic acoustics between sentences). Get the desired expressiveness from the training clips themselves.

## Workflow A: Training 100% Offline on an Apple Silicon MacBook Pro (from 1-on-1 Meetings)

This workflow is designed for private recordings that must stay on the local Mac. All steps run locally with zero cloud API calls once Hugging Face model weights are cached.

### Step 1: Prepare a 5–15s solo reference clip (for mixed single-track recordings)

If your meeting recordings are mixed into a single mono/stereo track (both speakers together), first clip a clean 5–15 second solo segment of only the target speaker talking normally (for example, via QuickTime Player, Audacity, or `ffmpeg -ss 00:01:10 -t 10 -i call1.m4a -ac 1 -ar 24000 runs/my_voice/ref_seed.wav`). Skip this if your recordings already separate local and remote speakers onto distinct channels or streams.

### Step 2: Extract single-speaker clips from each 1-on-1 meeting recording

Run `extract-speaker` once per meeting file with a distinct `--clip-prefix` so multiple meetings accumulate cleanly into one clips directory without overwriting filenames:

```sh
# Mixed single-track recording (.m4a, .wav, .mp4, .mov): uses Qwen3-TTS speaker embeddings on MPS
.venv-mps/bin/qwen3-tts-ft extract-speaker \
  -i /path/to/meeting_01.m4a \
  --ref-voice runs/my_voice/ref_seed.wav \
  -o runs/my_voice/extracted \
  --clip-prefix m01

# Dual-channel stereo recording (e.g., local mic on left, remote participant on right):
# .venv-mps/bin/qwen3-tts-ft extract-speaker \
#   -i /path/to/meeting_01.wav \
#   --channel left \
#   -o runs/my_voice/extracted \
#   --clip-prefix m01

# Multi-audio-stream container (e.g., OBS .mkv/.mp4 with separate audio tracks; requires ffmpeg):
# .venv-mps/bin/qwen3-tts-ft extract-speaker \
#   -i /path/to/meeting_01.mkv \
#   --stream-index 1 \
#   -o runs/my_voice/extracted \
#   --clip-prefix m01
```

How mixed-track separation works and how to verify/tune it:
- `extract-speaker --ref-voice` resamples to 24 kHz `float32`, scores 1.5s sliding windows (0.75s hop) against `--ref-voice` with `Qwen/Qwen3-TTS-12Hz-1.7B-Base`'s `speaker_encoder`, estimates the other speaker's centroid from the lowest-similarity half of below-threshold windows, rejects both other-speaker turns and 50/50 simultaneous crosstalk, and trims `0.2s` (`--trim-edge-sec`) off target boundaries adjacent to rejected speech.
- Always inspect `runs/my_voice/extracted/extraction_report.json` after each recording (`clip_count`, `total_duration_sec`, `skip_counts`, and per-segment `sim_target`, `sim_other`, `margin`). Note that each run overwrites `extraction_report.json` in `-o`, so either inspect it after each file or extract each meeting into its own directory (`runs/my_voice/extracted/m01`, `m02`, ...) and merge clips before curation.
- **Tuning:** default thresholds (`--min-similarity 0.955`, `--min-margin 0.02`) are calibrated for 1.5s sliding windows on compressed 48 kHz AAC `.m4a` and lossless WAV. If too few valid turns survive (for instance, when `--ref-voice` came from a different microphone than the meeting), check `low_similarity` scores in `extraction_report.json` and either extract `--ref-voice` from the same mic/recording or lower `--min-similarity` slightly (e.g., `0.945`). If the other speaker leaks into kept clips, raise `--min-margin` (e.g., `0.03`–`0.04`) or `--min-similarity` (e.g., `0.960`).

### Step 3: Transcribe extracted clips locally with MLX Whisper

```sh
.venv-mlx/bin/qwen3-tts-ft transcribe-mlx \
  --input-dir runs/my_voice/extracted/clips \
  --mlx-venv .venv-mlx
```

- Loads `mlx-community/whisper-large-v3-turbo` once and writes a sibling `.txt` transcript next to every `.wav` clip (skipping clips that already have a non-empty `.txt` unless `--overwrite` is passed).
- Automatically patches `WhisperProcessor` when an MLX Whisper snapshot omits `preprocessor_config.json`.
- For single-file transcription to stdout (for example, as a `--transcribe-cmd` hook in `curate`), pass `--audio /path/to/clip.wav`.

### Step 4: Curate top clean clips into `train_raw.jsonl` and `ref.wav`

```sh
.venv-mps/bin/qwen3-tts-ft curate \
  -s runs/my_voice/extracted/clips \
  -o runs/my_voice/curated \
  --speaker my_voice \
  --target-minutes 20 \
  --ref-audio runs/my_voice/ref_seed.wav
```

Inspect `runs/my_voice/curated/curation_report.json` to confirm selected clip count, total minutes, SNR distribution, and skip reasons (`min_snr_db` defaults to `18.0` dB; lower slightly with `--min-snr-db 14` only if clean conversational recordings are rejected due to ambient HVAC noise).

### Step 5: Tokenize 12Hz speech codes on MPS (`prepare`)

```sh
.venv-mps/bin/qwen3-tts-ft prepare \
  --input-jsonl runs/my_voice/curated/train_raw.jsonl \
  --output-jsonl runs/my_voice/curated/train_with_codes.jsonl
```

On Apple Silicon, `--backend auto` resolves to `mps`, `--device` defaults to `mps`, and `PYTORCH_ENABLE_MPS_FALLBACK=1` is injected automatically. Verify the output line count matches `train_raw.jsonl`.

### Step 6: Fine-tune on Apple Silicon Metal/MPS (`train`)

```sh
.venv-mps/bin/qwen3-tts-ft train \
  --train-jsonl runs/my_voice/curated/train_with_codes.jsonl \
  --output-model-path runs/my_voice/checkpoints \
  --speaker my_voice \
  --num-epochs 10 \
  --lr 2e-6 \
  --batch-size 2
```

- Writes `checkpoint-epoch-0` through `checkpoint-epoch-9` (~3.6 GB each for `1.7B-Base`, so allow ~40 GB free disk space for 10 epochs) plus `run_metadata.json`.
- Defaults use `Qwen/Qwen3-TTS-12Hz-1.7B-Base` in `bfloat16` (`--init-model-path Qwen/Qwen3-TTS-12Hz-0.6B-Base` can be used for a smaller/faster model).

### Step 7: Synthesize audition samples for all epochs (`eval-epochs`)

```sh
.venv-mps/bin/qwen3-tts-ft eval-epochs \
  --checkpoints-dir runs/my_voice/checkpoints \
  --output-dir runs/my_voice/eval_epochs \
  --speaker my_voice
```

- Generates 4 built-in evaluation prompts per epoch under `runs/my_voice/eval_epochs/epoch-<N>/prompt_01.wav` .. `prompt_04.wav` and writes `eval_report.json`. Pass repeatable `--prompt "..."` flags to add custom domain-specific audition sentences.
- **How to pick the winning epoch:**
  1. Check acoustic sanity on every generated WAV (finite samples, non-silent RMS around `-24` to `-14 dBFS`, normal 3–10s duration with no runaway tail).
  2. Optionally verify intelligibility by running `.venv-mlx/bin/qwen3-tts-ft transcribe-mlx --input-dir runs/my_voice/eval_epochs/epoch-5 --mlx-venv .venv-mlx` and comparing against the prompts.
  3. Listen to `epoch-*/prompt_*.wav` (epochs 4–7 are commonly the best balance of voice likeness, natural pacing, and clean pronunciation; earlier epochs can be underfit and later epochs can sound overly stiff).

### Step 8: Export the winning epoch to Apple Silicon MLX (`export-mlx`)

```sh
.venv-mlx/bin/qwen3-tts-ft export-mlx \
  --checkpoint runs/my_voice/checkpoints/checkpoint-epoch-5 \
  --output-dir runs/my_voice/mlx-8bit \
  --speaker-name my_voice \
  --bits 8 \
  --python .venv-mlx/bin/python
```

- Quantizes to 8-bit MLX (`--bits 8`, recommended default for real-time local inference; use `--bits bf16` for unquantized reference weights, or `6` / `4` for smaller footprint).
- Validates `config.json` speaker metadata, synthesizes `smoke_verify_000.wav` via `mlx_audio.tts.generate`, writes `export_report.json`, and prints the ready-to-run `voice-cli` invocation:

```sh
voice-cli --tts-model runs/my_voice/mlx-8bit --tts-voice my_voice
```

## Workflow B: Training on an NVIDIA GPU (CUDA 12.8+)

Use this workflow on a Linux workstation with an RTX 4090 / RTX 5090 (or similar CUDA 12.8+ GPU) for faster training, then optionally export the selected checkpoint to MLX on a Mac.

### Step 1: Curate from WAV/FLAC folders or Scriber libraries

```sh
# Curate lossless WAV/FLAC + sibling .txt transcripts, or a Scriber library/ directory
.venv-cuda/bin/qwen3-tts-ft curate \
  -s /path/to/voice_archive \
  -o runs/my_voice/curated \
  --speaker my_voice \
  --target-minutes 20
```

- Pass `--allow-lossy` only if your source archive has no lossless WAV/FLAC files and must decode `.m4a` via `ffmpeg`.
- If splitting multi-sentence clips (`--split-long`, on by default), pass `--transcribe-cmd "<your local ASR command> {audio}"` so each split sub-clip gets an exact aligned transcript.
- You can also run `extract-speaker --backend cuda` on the NVIDIA box when pre-processing 1-on-1 meeting recordings there.

### Step 2: Prepare, Train, and Evaluate on CUDA

```sh
.venv-cuda/bin/qwen3-tts-ft prepare \
  --backend cuda \
  --input-jsonl runs/my_voice/curated/train_raw.jsonl \
  --output-jsonl runs/my_voice/curated/train_with_codes.jsonl

.venv-cuda/bin/qwen3-tts-ft train \
  --backend cuda \
  --train-jsonl runs/my_voice/curated/train_with_codes.jsonl \
  --output-model-path runs/my_voice/checkpoints \
  --speaker my_voice \
  --num-epochs 10 \
  --lr 2e-6 \
  --batch-size 2

.venv-cuda/bin/qwen3-tts-ft eval-epochs \
  --backend cuda \
  --checkpoints-dir runs/my_voice/checkpoints \
  --output-dir runs/my_voice/eval_epochs \
  --speaker my_voice
```

### Step 3: Transfer winning checkpoint to Apple Silicon Mac & Export to MLX

Copy only the chosen `checkpoint-epoch-<N>` directory (~3.6 GB) to your Mac (e.g., via `rsync -av`), then run `export-mlx` in `.venv-mlx` exactly as shown in Workflow A Step 8.

## Workflow C: Guided Native 24/48 kHz Recording & Reusable `voice.toml`

- **Record clean voice prompts directly:** when existing recordings are noisy or lack conversational expressiveness, record a clean prompt set with live level/noise feedback:

```sh
qwen3-tts-ft record -o runs/my_voice/recorded --speaker my_voice --sample-rate 24000
```

- **Drive any workflow from `voice.toml`:** generate a reusable per-voice config and pass `-c runs/my_voice/voice.toml` to `curate`, `record`, `prepare`, `train`, `eval-epochs`, and `export-mlx`:

```sh
qwen3-tts-ft init --speaker my_voice --output runs/my_voice/voice.toml
```

## Autonomous Agent Runbook (Quick Checklist)

If an AI coding agent is driving this repository end-to-end on a fresh Apple Silicon Mac or NVIDIA workstation:

1. **Bootstrap & verify first:** run `bash scripts/setup-mps.sh` + `.venv-mlx` setup (Mac) or `bash scripts/setup-cuda.sh` (NVIDIA), then run `verify-env` and confirm exit code `0` before touching data.
2. **Keep all run artifacts in `runs/<speaker>/`:** never write audio, JSONL, or checkpoints into tracked paths.
3. **Check every stage's report before advancing:**
   - After `extract-speaker`: inspect `extraction_report.json` (`clip_count > 0`, `total_duration_sec`, `sim_target` vs `sim_other` margins; spot-check 2–3 clips or transcripts to verify the other speaker was excluded).
   - After `transcribe-mlx`: verify sibling `.txt` count matches `.wav` count and transcripts are clean English (not empty or hallucinated).
   - After `curate`: inspect `curation_report.json` (aim for 10–25 min selected, `ref.wav` present and clean, `train_raw.jsonl` non-empty).
   - After `prepare`: confirm `wc -l train_with_codes.jsonl` equals `wc -l train_raw.jsonl`.
   - After `train`: inspect `run_metadata.json` (`"status": "succeeded"`) and confirm `checkpoint-epoch-0` .. `checkpoint-epoch-<N-1>` exist with `model.safetensors` and `config.json`.
   - After `eval-epochs`: verify every epoch generated finite, non-silent 24 kHz WAVs (`rms_dbfs` roughly `-26` to `-12`, no NaN/Inf); if selecting automatically or shortlisting for the user, rank epochs by ASR WER + speaker similarity and present the top 2–3 epochs to audition.
   - After `export-mlx`: confirm `export_report.json`, speaker entry in exported `config.json`, and finite non-silent `smoke_verify_000.wav`.
4. **Disk hygiene:** each `1.7B-Base` checkpoint is ~3.6 GB; after choosing and exporting the winning epoch, delete unused `checkpoint-epoch-*` directories if disk space is tight.

## CLI Subcommand Reference

| Subcommand | Purpose |
| --- | --- |
| `init` | Write a starter `voice.toml` configuration file. |
| `extract-speaker` | Isolate a single speaker from dual-channel (`--channel`/`--stream-index`) or mixed single-track (`--ref-voice`) 1-on-1 meeting recordings into 2–12s WAV clips + `extraction_report.json`. |
| `transcribe-mlx` | Batch-transcribe a folder of WAV/FLAC clips into sibling `.txt` sidecars (`--input-dir`) or a single `--audio` file to stdout via Apple Silicon MLX Whisper. |
| `curate` | Score and select top clean clips from Scriber or WAV/FLAC directories into `train_raw.jsonl`, `ref.wav`, and `curation_report.json`. |
| `record` | Run guided native 24/48 kHz prompt recording into `train_raw.jsonl` and `ref.wav`. |
| `verify-env` | Verify CUDA or Apple Silicon MPS venv, PyTorch, `qwen-tts`, and `QwenLM/Qwen3-TTS` scripts. |
| `prepare` | Validate `train_raw.jsonl` and run `QwenLM/Qwen3-TTS` 12Hz speech tokenizer (`prepare_data.py`). |
| `train` | Launch `QwenLM/Qwen3-TTS` `sft_12hz.py` fine-tuning on CUDA or Apple Silicon MPS. |
| `eval-epochs` | Synthesize evaluation prompts across every `checkpoint-epoch-<N>` directory. |
| `export-mlx` | Convert a fine-tuned checkpoint to quantized (`4`/`6`/`8`-bit) or `bf16` MLX weights and verify synthesis. |

## Architecture & Development

- **`src/qwen3_tts_ft/`:** core Python package (`config.py`, `audio_quality.py`, `extract.py`, `speaker_embed_worker.py`, `transcribe.py`, `transcribe_worker.py`, `curate.py`, `record.py`, `cuda.py`, `train_worker.py`, `eval_worker.py`, `mlx_export.py`, `cli.py`).
- **`scripts/`:** `gate.sh` (formatting, lint, and offline unit test gate), `setup-cuda.sh`, and `setup-mps.sh`.
- **`tests/`:** fast deterministic offline `pytest` suite using synthetic WAV fixtures and fake subprocess runners.

Run the quality gate locally before committing:

```sh
bash scripts/gate.sh
```

## License

Dual-licensed under either of the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository by you, as defined in the Apache-2.0 license, shall be dual-licensed as above, without any additional terms or conditions.

