"""Standalone speaker-embedding worker executed inside an MPS or CUDA venv."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_DEVICE = "cpu"
DEFAULT_DTYPE = "float32"
TARGET_SAMPLE_RATE = 24000
_SUPPORTED_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone speaker embedding extraction."""
    parser = argparse.ArgumentParser(
        prog="qwen3-tts-speaker-embed-worker",
        description="Extract L2-normalized Qwen3-TTS speaker embeddings for reference and spans.",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Path to the candidate mono/multi-channel audio file.",
    )
    parser.add_argument(
        "--ref-audio",
        type=Path,
        required=True,
        help="Path to the reference target-speaker audio file.",
    )
    parser.add_argument(
        "--spans-file",
        type=Path,
        required=True,
        help="Path to JSON file containing [start_sample, end_sample] spans.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Qwen3-TTS model ID or local path (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help=f"Target PyTorch device (default: {DEFAULT_DEVICE}).",
    )
    parser.add_argument(
        "--dtype",
        choices=_SUPPORTED_DTYPES,
        default=DEFAULT_DTYPE,
        help=f"Model torch dtype name (default: {DEFAULT_DTYPE}).",
    )
    return parser


def _require_strict_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    return value


def _load_spans(
    spans_file: Path,
    total_samples: int | None = None,
) -> list[tuple[int, int]]:
    if not spans_file.is_file():
        raise ValueError(f"Spans file does not exist: {spans_file}")
    raw_text = spans_file.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    if isinstance(parsed, dict):
        if "spans" not in parsed:
            raise ValueError("Spans JSON object must contain a 'spans' key")
        raw_spans = parsed["spans"]
    elif isinstance(parsed, list):
        raw_spans = parsed
    else:
        raise ValueError(f"Spans JSON must be a list or object, got {type(parsed).__name__}")

    if not isinstance(raw_spans, list):
        raise ValueError(f"'spans' must be a JSON array, got {type(raw_spans).__name__}")

    spans: list[tuple[int, int]] = []
    for index, entry in enumerate(raw_spans):
        if isinstance(entry, (str, bytes, bytearray)) or not isinstance(entry, Sequence):
            raise ValueError(f"Span[{index}] must be a 2-element [start, end] array")
        if len(entry) != 2:
            raise ValueError(f"Span[{index}] must have length 2, got {len(entry)}")
        start_sample = _require_strict_int(entry[0], f"Span[{index}][0]")
        end_sample = _require_strict_int(entry[1], f"Span[{index}][1]")
        if start_sample < 0 or end_sample <= start_sample:
            raise ValueError(
                f"Span[{index}] must satisfy 0 <= start < end, got ({start_sample}, {end_sample})"
            )
        if total_samples is not None and end_sample > total_samples:
            raise ValueError(
                f"Span[{index}] end_sample {end_sample} exceeds total_samples {total_samples}"
            )
        spans.append((start_sample, end_sample))
    return spans


def _read_mono_float32(path: Path, sf_mod: Any, np_mod: Any, label: str) -> tuple[Any, int]:
    samples, sample_rate = sf_mod.read(str(path), dtype="float32", always_2d=False)
    sr = _require_strict_int(int(sample_rate), f"{label} sample_rate")
    if sr <= 0:
        raise ValueError(f"{label} sample_rate must be positive, got {sr}")

    arr = np_mod.asarray(samples, dtype=np_mod.float32)
    if arr.ndim == 2:
        arr = np_mod.mean(arr, axis=1, dtype=np_mod.float32)
    elif arr.ndim != 1:
        raise ValueError(f"{label} audio must be 1D or 2D, got {arr.ndim}D")

    if arr.size == 0:
        raise ValueError(f"{label} audio is empty: {path}")
    if not bool(np_mod.all(np_mod.isfinite(arr))):
        raise ValueError(f"{label} audio contains non-finite samples: {path}")

    return np_mod.ascontiguousarray(arr, dtype=np_mod.float32), sr


def _resolve_speaker_embedding_fn(qwen_model: Any) -> Any:
    outer_fn = getattr(qwen_model, "extract_speaker_embedding", None)
    if callable(outer_fn):
        return outer_fn
    inner_model = getattr(qwen_model, "model", None)
    inner_fn = getattr(inner_model, "extract_speaker_embedding", None)
    if callable(inner_fn):
        return inner_fn
    raise RuntimeError(
        "Loaded Qwen3TTSModel exposes neither callable extract_speaker_embedding "
        "nor callable model.extract_speaker_embedding"
    )


def _resample_to_24k_float32(samples: Any, orig_sr: int, np_mod: Any, label: str = "audio") -> Any:
    src_sr = _require_strict_int(orig_sr, f"{label} sample_rate")
    if src_sr <= 0:
        raise ValueError(f"{label} sample_rate must be positive, got {src_sr}")

    arr = np_mod.asarray(samples, dtype=np_mod.float32)
    if arr.ndim != 1:
        raise ValueError(f"{label} audio must be 1D, got {arr.ndim}D")
    if arr.size == 0:
        raise ValueError(f"{label} audio is empty")
    if not bool(np_mod.all(np_mod.isfinite(arr))):
        raise ValueError(f"{label} audio contains non-finite samples")

    if src_sr == TARGET_SAMPLE_RATE:
        return np_mod.ascontiguousarray(arr, dtype=np_mod.float32)

    try:
        from scipy.signal import resample_poly as _resample_poly
    except ImportError:
        work = arr.astype(np_mod.float64, copy=True)
        if src_sr > TARGET_SAMPLE_RATE and len(work) > 8:
            num_taps = min(65, len(work) if len(work) % 2 == 1 else len(work) - 1)
            if num_taps >= 5:
                cutoff = 0.45 * (TARGET_SAMPLE_RATE / float(src_sr))
                half = (num_taps - 1) // 2
                n_idx = np_mod.arange(-half, half + 1, dtype=np_mod.float64)
                kernel = np_mod.sinc(2.0 * cutoff * n_idx) * np_mod.hanning(num_taps)
                kernel_sum = float(np_mod.sum(kernel))
                if kernel_sum > 0.0:
                    kernel /= kernel_sum
                    padded = np_mod.pad(work, (half, half), mode="edge")
                    work = np_mod.convolve(padded, kernel, mode="valid")

        out_len = max(1, round(len(work) * (TARGET_SAMPLE_RATE / float(src_sr))))
        src_positions = np_mod.arange(len(work), dtype=np_mod.float64)
        dst_positions = np_mod.arange(out_len, dtype=np_mod.float64) * (
            src_sr / float(TARGET_SAMPLE_RATE)
        )
        dst_positions = np_mod.clip(dst_positions, 0.0, float(max(0, len(work) - 1)))
        resampled = np_mod.interp(dst_positions, src_positions, work)
    else:
        gcd = math.gcd(src_sr, TARGET_SAMPLE_RATE)
        up = TARGET_SAMPLE_RATE // gcd
        down = src_sr // gcd
        resampled = _resample_poly(arr, up, down)

    out = np_mod.ascontiguousarray(resampled, dtype=np_mod.float32)
    if out.ndim != 1 or out.size == 0 or not bool(np_mod.all(np_mod.isfinite(out))):
        raise ValueError(f"{label} resampled audio must be non-empty finite 1D float32")
    return out


def _to_l2_normalized_list(raw_embedding: Any, np_mod: Any, label: str) -> list[float]:
    vec_obj = raw_embedding
    if hasattr(vec_obj, "detach"):
        vec_obj = vec_obj.detach()
    if hasattr(vec_obj, "cpu"):
        vec_obj = vec_obj.cpu()
    if hasattr(vec_obj, "float"):
        vec_obj = vec_obj.float()
    if hasattr(vec_obj, "numpy"):
        vec_obj = vec_obj.numpy()

    arr = np_mod.asarray(vec_obj, dtype=np_mod.float64)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim != 1:
        arr = arr.reshape(-1)

    if arr.size == 0:
        raise ValueError(f"{label} embedding is empty")
    if not bool(np_mod.all(np_mod.isfinite(arr))):
        raise ValueError(f"{label} embedding contains non-finite values")

    norm = float(np_mod.linalg.norm(arr))
    if not (norm > 0.0) or not bool(np_mod.isfinite(norm)):
        raise ValueError(f"{label} embedding has zero or non-finite norm: {norm!r}")

    normalized = arr / norm
    return [float(val) for val in normalized.tolist()]


def extract_embeddings(
    audio_path: Path,
    ref_audio_path: Path,
    spans: Sequence[tuple[int, int]],
    *,
    model: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
    dtype: str = DEFAULT_DTYPE,
) -> dict[str, Any]:
    """Load Qwen3TTSModel once and extract L2-normalized embeddings for ref and spans."""
    if not audio_path.is_file():
        raise ValueError(f"Audio file does not exist: {audio_path}")
    if not ref_audio_path.is_file():
        raise ValueError(f"Reference audio file does not exist: {ref_audio_path}")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Model must be a non-empty string")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("Device must be a non-empty string")
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {_SUPPORTED_DTYPES}")

    cleaned_model = model.strip()
    cleaned_device = device.strip()

    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import soundfile as sf
        import torch
        from qwen_tts import Qwen3TTSModel

        ref_wav, ref_sr = _read_mono_float32(ref_audio_path, sf, np, "reference audio")
        audio_wav, audio_sr = _read_mono_float32(audio_path, sf, np, "candidate audio")
        total_samples = int(audio_wav.shape[0])

        validated_spans: list[tuple[int, int]] = []
        for index, span in enumerate(spans):
            if len(span) != 2:
                raise ValueError(f"Span[{index}] must be a (start, end) pair")
            start_sample = _require_strict_int(span[0], f"Span[{index}][0]")
            end_sample = _require_strict_int(span[1], f"Span[{index}][1]")
            if start_sample < 0 or end_sample <= start_sample or end_sample > total_samples:
                raise ValueError(
                    f"Span[{index}] ({start_sample}, {end_sample}) is out of bounds for "
                    f"{total_samples} samples"
                )
            validated_spans.append((start_sample, end_sample))

        torch_dtype = getattr(torch, dtype, None)
        if torch_dtype is None:
            raise RuntimeError(f"torch.{dtype} is not available in the active PyTorch installation")

        qwen_model = Qwen3TTSModel.from_pretrained(
            cleaned_model,
            device_map=cleaned_device,
            dtype=torch_dtype,
        )
        extract_speaker_embedding_fn = _resolve_speaker_embedding_fn(qwen_model)

        inference_ctx_factory = getattr(torch, "inference_mode", None) or getattr(
            torch, "no_grad", None
        )
        inference_ctx = (
            inference_ctx_factory() if callable(inference_ctx_factory) else contextlib.nullcontext()
        )

        with inference_ctx:
            ref_wav_24k = _resample_to_24k_float32(ref_wav, ref_sr, np, "reference audio")
            raw_ref_emb = extract_speaker_embedding_fn(ref_wav_24k, TARGET_SAMPLE_RATE)
            ref_embedding = _to_l2_normalized_list(raw_ref_emb, np, "reference")
            ref_dim = len(ref_embedding)

            span_records: list[dict[str, Any]] = []
            for index, (start_sample, end_sample) in enumerate(validated_spans):
                chunk = np.ascontiguousarray(audio_wav[start_sample:end_sample], dtype=np.float32)
                chunk_24k = _resample_to_24k_float32(chunk, audio_sr, np, f"span[{index}]")
                raw_span_emb = extract_speaker_embedding_fn(chunk_24k, TARGET_SAMPLE_RATE)
                span_embedding = _to_l2_normalized_list(raw_span_emb, np, f"span[{index}]")
                if len(span_embedding) != ref_dim:
                    raise ValueError(
                        f"Span[{index}] embedding dimension {len(span_embedding)} does not match "
                        f"reference dimension {ref_dim}"
                    )
                span_records.append(
                    {
                        "start_sample": start_sample,
                        "end_sample": end_sample,
                        "embedding": span_embedding,
                    }
                )

    return {
        "model": cleaned_model,
        "device": cleaned_device,
        "dtype": dtype,
        "sample_rate": audio_sr,
        "ref_sample_rate": ref_sr,
        "embedding_dim": ref_dim,
        "ref_embedding": ref_embedding,
        "spans": span_records,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone speaker embedding extraction."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        spans = _load_spans(args.spans_file)
        payload = extract_embeddings(
            audio_path=args.audio,
            ref_audio_path=args.ref_audio,
            spans=spans,
            model=args.model,
            device=args.device,
            dtype=args.dtype,
        )
    except (ValueError, OSError, RuntimeError, ImportError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
