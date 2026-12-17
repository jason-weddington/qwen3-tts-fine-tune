#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/setup-cuda.sh [--dry-run] [--help]

Provision an isolated CUDA 12.8 uv virtual environment and clone/verify
QwenLM/Qwen3-TTS fine-tuning scripts without mutating global Python.

Environment variables:
  CUDA_VENV               Target venv directory (default: .venv-cuda)
  CUDA_PYTHON             Python version for uv venv (default: 3.12)
  PYTORCH_CUDA_INDEX_URL  PyTorch wheel index URL (default: https://download.pytorch.org/whl/cu128)
  QWEN3_TTS_REPO_URL      Qwen3-TTS git repository URL (default: https://github.com/QwenLM/Qwen3-TTS.git)
  QWEN3_TTS_REF           Qwen3-TTS git ref/branch/tag (default: main)
  QWEN3_TTS_REPO_DIR      Local clone directory (default: vendor/Qwen3-TTS)
EOF
}

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument '${arg}'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

cd "${REPO_ROOT}"

CUDA_VENV="${CUDA_VENV:-.venv-cuda}"
CUDA_PYTHON="${CUDA_PYTHON:-3.12}"
PYTORCH_CUDA_INDEX_URL="${PYTORCH_CUDA_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
QWEN3_TTS_REPO_URL="${QWEN3_TTS_REPO_URL:-https://github.com/QwenLM/Qwen3-TTS.git}"
QWEN3_TTS_REF="${QWEN3_TTS_REF:-main}"
QWEN3_TTS_REPO_DIR="${QWEN3_TTS_REPO_DIR:-vendor/Qwen3-TTS}"
VENV_PYTHON="${CUDA_VENV}/bin/python"

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run]'
    for token in "$@"; do
      printf ' %q' "${token}"
    done
    printf '\n'
  else
    "$@"
  fi
}

if [[ "${DRY_RUN}" -eq 0 ]]; then
  for required_cmd in uv git; do
    if ! command -v "${required_cmd}" >/dev/null 2>&1; then
      echo "Error: required tool '${required_cmd}' not found in PATH." >&2
      exit 1
    fi
  done
fi

run_cmd uv venv --python "${CUDA_PYTHON}" "${CUDA_VENV}"
run_cmd uv pip install --python "${VENV_PYTHON}" --index-url "${PYTORCH_CUDA_INDEX_URL}" torch torchvision torchaudio
run_cmd uv pip install --python "${VENV_PYTHON}" qwen-tts accelerate tensorboard soundfile safetensors numpy
run_cmd uv pip install --python "${VENV_PYTHON}" --no-deps -e .

if [[ -d "${QWEN3_TTS_REPO_DIR}/.git" ]]; then
  run_cmd git -C "${QWEN3_TTS_REPO_DIR}" fetch --all --tags
  run_cmd git -C "${QWEN3_TTS_REPO_DIR}" checkout "${QWEN3_TTS_REF}"
else
  run_cmd mkdir -p "$(dirname "${QWEN3_TTS_REPO_DIR}")"
  run_cmd git clone "${QWEN3_TTS_REPO_URL}" "${QWEN3_TTS_REPO_DIR}"
  run_cmd git -C "${QWEN3_TTS_REPO_DIR}" checkout "${QWEN3_TTS_REF}"
fi

PREPARE_SCRIPT="${QWEN3_TTS_REPO_DIR}/finetuning/prepare_data.py"
TRAIN_SCRIPT="${QWEN3_TTS_REPO_DIR}/finetuning/sft_12hz.py"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  run_cmd test -f "${PREPARE_SCRIPT}"
  run_cmd test -f "${TRAIN_SCRIPT}"
else
  for required_script in "${PREPARE_SCRIPT}" "${TRAIN_SCRIPT}"; do
    if [[ ! -f "${required_script}" ]]; then
      echo "Error: expected Qwen3-TTS fine-tuning script missing: ${required_script}" >&2
      exit 1
    fi
  done
fi
