"""Offline 1-on-1 meeting speaker extraction (channel/track and mixed-track modes)."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import soundfile as sf

from qwen3_tts_ft.audio import AudioError, resample_samples, split_long_audio, write_pcm16_wav
from qwen3_tts_ft.config import DEFAULT_BASE_MODEL, DEFAULT_SAMPLE_RATE, SUPPORTED_SAMPLE_RATES
from qwen3_tts_ft.runner import CommandExecutionError, CommandRunner, SubprocessRunner

EXTRACTION_REPORT_FILENAME = "extraction_report.json"
SPEAKER_EMBED_WORKER_PATH = Path(__file__).resolve().with_name("speaker_embed_worker.py")
DEFAULT_MPS_VENV = Path(".venv-mps")
DEFAULT_CUDA_VENV = Path(".venv-cuda")
DEFAULT_EMBED_MODEL = DEFAULT_BASE_MODEL
DEFAULT_MIN_SIMILARITY = 0.955
DEFAULT_MIN_MARGIN = 0.020
DEFAULT_WINDOW_SEC = 1.5
DEFAULT_HOP_SEC = 0.75
DEFAULT_TRIM_EDGE_SEC = 0.20
DEFAULT_EDGE_PAD_SEC = 0.08
DEFAULT_MIN_DURATION_SEC = 2.0
DEFAULT_MAX_DURATION_SEC = 12.0
SUPPORTED_BACKENDS: frozenset[str] = frozenset({"auto", "mps", "cuda"})
SUPPORTED_EMBED_DTYPES: frozenset[str] = frozenset({"bfloat16", "float16", "float32"})
DIRECT_READ_SUFFIXES: frozenset[str] = frozenset({".wav", ".flac"})
CONTAINER_DECODE_SUFFIXES: frozenset[str] = frozenset({".m4a", ".mp4", ".mov", ".aac", ".caf"})

_SAFE_PREFIX_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_DB_FLOOR = -120.0


class ExtractionError(RuntimeError):
    """Raised when meeting speaker extraction fails validation, decoding, or embedding."""


def parse_channel_spec(channel: str | int) -> int:
    """Parse a channel selector ('left', 'right', or non-negative integer index)."""
    if isinstance(channel, bool):
        raise ExtractionError(
            f"channel must be 'left', 'right', or a non-negative int, got {channel!r}"
        )
    if isinstance(channel, int):
        if channel < 0:
            raise ExtractionError(f"channel index must be >= 0, got {channel}")
        return channel
    if isinstance(channel, str):
        cleaned = channel.strip().lower()
        if cleaned == "left":
            return 0
        if cleaned == "right":
            return 1
        if cleaned.isdigit():
            return int(cleaned)
        raise ExtractionError(
            f"Unsupported channel specification {channel!r}; expected 'left', 'right', or >= 0 int"
        )
    raise ExtractionError(
        f"channel must be 'left', 'right', or a non-negative int, got {type(channel).__name__}"
    )


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ExtractionError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _validate_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExtractionError(f"{name} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ExtractionError(f"{name} must not contain control characters")
    return value.strip()


@dataclass(frozen=True)
class ExtractConfig:
    """Validated configuration for offline 1-on-1 meeting speaker extraction."""

    input_path: Path
    output_dir: Path
    channel: str | int | None = None
    stream_index: int | None = None
    ref_voice: Path | None = None
    sample_rate: int = DEFAULT_SAMPLE_RATE
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    min_margin: float = DEFAULT_MIN_MARGIN
    window_sec: float = DEFAULT_WINDOW_SEC
    hop_sec: float = DEFAULT_HOP_SEC
    trim_edge_sec: float = DEFAULT_TRIM_EDGE_SEC
    edge_pad_sec: float = DEFAULT_EDGE_PAD_SEC
    model: str = DEFAULT_EMBED_MODEL
    backend: str = "auto"
    device: str | None = None
    dtype: str = "float32"
    python_executable: str | None = None
    mps_venv: Path | None = None
    cuda_venv: Path | None = None
    clip_prefix: str = "clip"

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_path", Path(self.input_path))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.ref_voice is not None:
            object.__setattr__(self, "ref_voice", Path(self.ref_voice))
        if self.mps_venv is not None:
            object.__setattr__(self, "mps_venv", Path(self.mps_venv))
        if self.cuda_venv is not None:
            object.__setattr__(self, "cuda_venv", Path(self.cuda_venv))

        if self.channel is not None and self.ref_voice is not None:
            raise ExtractionError("--channel and --ref-voice are mutually exclusive")
        if self.channel is None and self.ref_voice is None and self.stream_index is None:
            raise ExtractionError(
                "One of --channel, --stream-index, or --ref-voice must be specified"
            )

        if self.channel is not None:
            parsed_channel = parse_channel_spec(self.channel)
            object.__setattr__(self, "channel", parsed_channel)
        if self.stream_index is not None:
            _validate_non_negative_int(self.stream_index, "stream_index")

        if isinstance(self.sample_rate, bool) or self.sample_rate not in SUPPORTED_SAMPLE_RATES:
            supported = ", ".join(str(rate) for rate in sorted(SUPPORTED_SAMPLE_RATES))
            raise ExtractionError(
                f"sample_rate must be one of {{{supported}}}, got {self.sample_rate!r}"
            )

        for name in ("min_duration_sec", "max_duration_sec", "window_sec", "hop_sec"):
            raw = getattr(self, name)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ExtractionError(f"{name} must be a positive finite float, got {raw!r}")
            val = float(raw)
            if not math.isfinite(val) or val <= 0.0:
                raise ExtractionError(f"{name} must be positive and finite, got {val!r}")
            object.__setattr__(self, name, val)

        if self.max_duration_sec <= self.min_duration_sec:
            raise ExtractionError(
                f"max_duration_sec ({self.max_duration_sec}) must exceed "
                f"min_duration_sec ({self.min_duration_sec})"
            )
        if self.hop_sec > self.window_sec:
            raise ExtractionError(
                f"hop_sec ({self.hop_sec}) must be <= window_sec ({self.window_sec})"
            )

        for name in ("trim_edge_sec", "edge_pad_sec"):
            raw = getattr(self, name)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ExtractionError(f"{name} must be a non-negative finite float, got {raw!r}")
            val = float(raw)
            if not math.isfinite(val) or val < 0.0:
                raise ExtractionError(f"{name} must be >= 0 and finite, got {val!r}")
            object.__setattr__(self, name, val)

        for name, low, high in (
            ("min_similarity", -1.0, 1.0),
            ("min_margin", 0.0, 2.0),
        ):
            raw = getattr(self, name)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ExtractionError(f"{name} must be a finite float, got {raw!r}")
            val = float(raw)
            if not math.isfinite(val) or not (low <= val <= high):
                raise ExtractionError(f"{name} must be in [{low}, {high}], got {val!r}")
            object.__setattr__(self, name, val)

        backend_clean = _validate_non_empty_str(self.backend, "backend").lower()
        if backend_clean not in SUPPORTED_BACKENDS:
            raise ExtractionError(
                f"backend must be one of {sorted(SUPPORTED_BACKENDS)}, got {self.backend!r}"
            )
        object.__setattr__(self, "backend", backend_clean)

        if self.dtype not in SUPPORTED_EMBED_DTYPES:
            raise ExtractionError(
                f"dtype must be one of {sorted(SUPPORTED_EMBED_DTYPES)}, got {self.dtype!r}"
            )

        object.__setattr__(self, "model", _validate_non_empty_str(self.model, "model"))

        if self.device is not None:
            object.__setattr__(self, "device", _validate_non_empty_str(self.device, "device"))
        if self.python_executable is not None:
            object.__setattr__(
                self,
                "python_executable",
                _validate_non_empty_str(self.python_executable, "python_executable"),
            )

        if not isinstance(self.clip_prefix, str) or not _SAFE_PREFIX_RE.fullmatch(self.clip_prefix):
            raise ExtractionError(
                "clip_prefix must be 1-64 characters matching [A-Za-z0-9][A-Za-z0-9_-]*"
            )


@dataclass(frozen=True)
class EmbeddingBatch:
    """L2-normalized reference embedding and candidate span embeddings."""

    ref_embedding: np.ndarray
    span_embeddings: tuple[np.ndarray, ...]


@runtime_checkable
class SpeakerEmbedder(Protocol):
    """Protocol for embedding a reference voice and candidate spans in one call."""

    def embed_spans(
        self,
        audio_path: Path,
        ref_audio_path: Path,
        spans: Sequence[tuple[int, int]],
    ) -> EmbeddingBatch:
        """Return L2-normalized embeddings for ref_audio_path and all (start, end) spans."""


@dataclass(frozen=True)
class SegmentAuditRecord:
    """Per-segment audit entry saved into extraction_report.json."""

    segment_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    kept: bool
    skip_reason: str | None
    output_path: str | None
    sim_target: float | None = None
    sim_other: float | None = None
    margin: float | None = None
    trimmed_left_sec: float = 0.0
    trimmed_right_sec: float = 0.0
    is_split: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit record into JSON-friendly primitives."""
        return {
            "segment_id": self.segment_id,
            "start_sec": round(self.start_sec, 6),
            "end_sec": round(self.end_sec, 6),
            "duration_sec": round(self.duration_sec, 6),
            "kept": self.kept,
            "skip_reason": self.skip_reason,
            "output_path": self.output_path,
            "sim_target": round(self.sim_target, 6) if self.sim_target is not None else None,
            "sim_other": round(self.sim_other, 6) if self.sim_other is not None else None,
            "margin": round(self.margin, 6) if self.margin is not None else None,
            "trimmed_left_sec": round(self.trimmed_left_sec, 6),
            "trimmed_right_sec": round(self.trimmed_right_sec, 6),
            "is_split": self.is_split,
        }


@dataclass(frozen=True)
class ExtractionResult:
    """Summary returned after extracting target speaker clips from a meeting recording."""

    mode: str
    output_dir: Path
    clips_dir: Path
    report_path: Path
    clip_paths: tuple[Path, ...]
    clip_count: int
    total_duration_sec: float
    skip_counts: dict[str, int]
    segments: tuple[SegmentAuditRecord, ...]
    other_centroid_estimated: bool = False


def resolve_embed_runtime(
    *,
    backend: str = "auto",
    python_executable: str | os.PathLike[str] | None = None,
    mps_venv: str | os.PathLike[str] | None = None,
    cuda_venv: str | os.PathLike[str] | None = None,
    device: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str, dict[str, str]]:
    """Resolve worker Python executable, PyTorch device, and env vars for speaker embedding."""
    backend_clean = _validate_non_empty_str(backend, "backend").lower()
    if backend_clean not in SUPPORTED_BACKENDS:
        raise ExtractionError(
            f"backend must be one of {sorted(SUPPORTED_BACKENDS)}, got {backend!r}"
        )

    env_map = os.environ if environ is None else environ
    mps_env_val = env_map.get("MPS_VENV", "").strip()
    cuda_env_val = env_map.get("CUDA_VENV", "").strip()

    resolved_mps_venv = (
        Path(mps_venv)
        if mps_venv is not None
        else (Path(mps_env_val) if mps_env_val else DEFAULT_MPS_VENV)
    )
    resolved_cuda_venv = (
        Path(cuda_venv)
        if cuda_venv is not None
        else (Path(cuda_env_val) if cuda_env_val else DEFAULT_CUDA_VENV)
    )

    mps_py = resolved_mps_venv / "bin" / "python"
    cuda_py = resolved_cuda_venv / "bin" / "python"

    resolved_device_override: str | None = None
    if device is not None:
        resolved_device_override = _validate_non_empty_str(device, "device")

    if backend_clean == "auto":
        if resolved_device_override is not None and resolved_device_override.startswith("mps"):
            selected_backend = "mps"
        elif resolved_device_override is not None and resolved_device_override.startswith("cuda"):
            selected_backend = "cuda"
        elif mps_venv is not None and cuda_venv is None:
            selected_backend = "mps"
        elif cuda_venv is not None and mps_venv is None:
            selected_backend = "cuda"
        elif mps_py.is_file():
            selected_backend = "mps"
        elif cuda_py.is_file():
            selected_backend = "cuda"
        elif mps_env_val and not cuda_env_val:
            selected_backend = "mps"
        elif cuda_env_val and not mps_env_val:
            selected_backend = "cuda"
        else:
            selected_backend = "mps" if sys.platform == "darwin" else "cuda"
    else:
        selected_backend = backend_clean

    if python_executable is not None:
        if isinstance(python_executable, (bytes, bytearray)):
            raise ExtractionError("python_executable must be a string or PathLike, not bytes")
        py_exec = _validate_non_empty_str(os.fspath(python_executable), "python_executable")
    else:
        py_exec = str(mps_py if selected_backend == "mps" else cuda_py)

    resolved_device = (
        resolved_device_override
        if resolved_device_override is not None
        else ("mps" if selected_backend == "mps" else "cuda:0")
    )
    env_overrides: dict[str, str] = {}
    if selected_backend == "mps" or resolved_device.startswith("mps"):
        env_overrides["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    return py_exec, resolved_device, env_overrides


def _normalize_vector(raw: object, label: str) -> np.ndarray:
    try:
        vec = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ExtractionError(f"Invalid {label} embedding vector: {exc}") from exc
    if vec.ndim != 1 or vec.size == 0:
        raise ExtractionError(f"{label} embedding must be a non-empty 1D vector")
    if not np.all(np.isfinite(vec)):
        raise ExtractionError(f"{label} embedding contains non-finite values")
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ExtractionError(f"{label} embedding has zero or non-finite norm")
    return vec / norm


class SubprocessSpeakerEmbedder:
    """SpeakerEmbedder calling speaker_embed_worker.py via an injectable CommandRunner."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_EMBED_MODEL,
        backend: str = "auto",
        device: str | None = None,
        dtype: str = "float32",
        python_executable: str | None = None,
        mps_venv: Path | None = None,
        cuda_venv: Path | None = None,
        runner: CommandRunner | None = None,
        worker_path: Path | None = None,
    ) -> None:
        self._model = _validate_non_empty_str(model, "model")
        if dtype not in SUPPORTED_EMBED_DTYPES:
            raise ExtractionError(
                f"dtype must be one of {sorted(SUPPORTED_EMBED_DTYPES)}, got {dtype!r}"
            )
        self._dtype = dtype
        self._py_exec, self._device, self._env = resolve_embed_runtime(
            backend=backend,
            python_executable=python_executable,
            mps_venv=mps_venv,
            cuda_venv=cuda_venv,
            device=device,
        )
        self._runner: CommandRunner = runner if runner is not None else SubprocessRunner()
        self._worker_path = worker_path if worker_path is not None else SPEAKER_EMBED_WORKER_PATH

    @property
    def python_executable(self) -> str:
        """Resolved worker Python executable path."""
        return self._py_exec

    @property
    def device(self) -> str:
        """Resolved PyTorch device string."""
        return self._device

    @property
    def env_overrides(self) -> dict[str, str]:
        """Environment overrides passed to the embedding worker subprocess."""
        return dict(self._env)

    def embed_spans(
        self,
        audio_path: Path,
        ref_audio_path: Path,
        spans: Sequence[tuple[int, int]],
    ) -> EmbeddingBatch:
        """Embed ref_audio_path and all (start_sample, end_sample) spans in one invocation."""
        if not self._worker_path.is_file():
            raise ExtractionError(f"Speaker embedding worker not found: {self._worker_path}")

        with tempfile.TemporaryDirectory(prefix="qwen3_tts_ft_spans_") as tmp_dir_str:
            spans_file = Path(tmp_dir_str) / "spans.json"
            spans_payload = {"spans": [[int(start), int(end)] for start, end in spans]}
            spans_file.write_text(json.dumps(spans_payload), encoding="utf-8")

            argv = [
                self._py_exec,
                str(self._worker_path),
                "--audio",
                str(audio_path),
                "--ref-audio",
                str(ref_audio_path),
                "--spans-file",
                str(spans_file),
                "--model",
                self._model,
                "--device",
                self._device,
                "--dtype",
                self._dtype,
            ]
            try:
                result = self._runner.run(
                    argv,
                    env=self._env if self._env else None,
                    check=True,
                )
            except (CommandExecutionError, FileNotFoundError, OSError) as exc:
                raise ExtractionError(f"Speaker embedding worker failed: {exc}") from exc

        if result.returncode != 0:
            raise ExtractionError(
                f"Speaker embedding worker exited with code {result.returncode}: "
                f"{result.stderr.strip()}"
            )

        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise ExtractionError(
                f"Speaker embedding worker produced malformed JSON: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ExtractionError("Speaker embedding worker JSON output must be an object")
        if "ref_embedding" not in payload or "spans" not in payload:
            raise ExtractionError(
                "Speaker embedding worker JSON missing required 'ref_embedding' or 'spans' key"
            )

        ref_vec = _normalize_vector(payload["ref_embedding"], "ref_embedding")
        raw_spans = payload["spans"]
        if not isinstance(raw_spans, list):
            raise ExtractionError("Speaker embedding worker 'spans' field must be a list")
        if len(raw_spans) != len(spans):
            raise ExtractionError(
                f"Speaker embedding worker returned {len(raw_spans)} span(s), expected {len(spans)}"
            )

        span_vectors: list[np.ndarray] = []
        for idx, (expected_span, item) in enumerate(zip(spans, raw_spans, strict=True)):
            if not isinstance(item, dict) or "embedding" not in item:
                raise ExtractionError(f"Worker span[{idx}] missing 'embedding' field")
            if (
                "start_sample" in item
                and "end_sample" in item
                and (item["start_sample"], item["end_sample"])
                != (int(expected_span[0]), int(expected_span[1]))
            ):
                coords = (item["start_sample"], item["end_sample"])
                raise ExtractionError(
                    f"Worker span[{idx}] coords {coords} do not match {expected_span}"
                )
            vec = _normalize_vector(item["embedding"], f"span[{idx}]")
            if vec.shape != ref_vec.shape:
                raise ExtractionError(
                    f"Worker span[{idx}] embedding dim {vec.shape[0]} != ref dim {ref_vec.shape[0]}"
                )
            span_vectors.append(vec)

        return EmbeddingBatch(ref_embedding=ref_vec, span_embeddings=tuple(span_vectors))


def _decode_with_command(
    attempts: Sequence[list[str]],
    dst_wav: Path,
    runner: CommandRunner,
    error_context: str,
) -> None:
    last_detail: str | None = None
    for argv in attempts:
        if dst_wav.exists():
            dst_wav.unlink()
        try:
            result = runner.run(argv, check=False)
        except (FileNotFoundError, OSError) as exc:
            last_detail = f"{argv[0]} unavailable: {exc}"
            continue
        if result.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 0:
            return
        stderr = result.stderr.strip()
        last_detail = f"{argv[0]} exited with {result.returncode}" + (
            f" ({stderr})" if stderr else ""
        )
    raise ExtractionError(f"{error_context}: {last_detail or 'no working decoder found'}")


def _read_audio_2d(path: Path) -> tuple[np.ndarray, int]:
    try:
        samples, sample_rate = sf.read(os.fspath(path), dtype="float64", always_2d=True)
    except (sf.SoundFileError, OSError, RuntimeError, ValueError) as exc:
        raise ExtractionError(f"Failed to read audio file {path}: {exc}") from exc

    sr = int(sample_rate)
    if sr <= 0:
        raise ExtractionError(f"Audio sample_rate must be positive, got {sr} for {path}")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ExtractionError(f"Audio file {path} contains no samples")
    if not np.all(np.isfinite(arr)):
        raise ExtractionError(f"Audio file {path} contains non-finite (NaN/Inf) samples")
    return arr, sr


def _load_audio_2d(
    input_path: Path,
    *,
    stream_index: int | None,
    tmp_dir: Path,
    runner: CommandRunner,
    tag: str = "input",
) -> tuple[np.ndarray, int, Path | None]:
    """Load native-channel 2D float64 samples, decoding containers without downmixing."""
    if not input_path.is_file():
        raise ExtractionError(f"Input audio file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if stream_index is not None:
        decoded_wav = tmp_dir / f"{tag}_stream_{stream_index}.wav"
        attempts = [
            [
                "ffmpeg",
                "-y",
                "-i",
                os.fspath(input_path),
                "-map",
                f"0:a:{stream_index}",
                "-c:a",
                "pcm_s16le",
                os.fspath(decoded_wav),
            ]
        ]
        _decode_with_command(
            attempts,
            decoded_wav,
            runner,
            f"Failed to extract audio stream 0:a:{stream_index} from {input_path} via ffmpeg",
        )
        samples, sr = _read_audio_2d(decoded_wav)
        return samples, sr, decoded_wav

    if suffix in DIRECT_READ_SUFFIXES:
        samples, sr = _read_audio_2d(input_path)
        return samples, sr, None

    if suffix in CONTAINER_DECODE_SUFFIXES:
        decoded_wav = tmp_dir / f"{tag}_decoded.wav"
        attempts = [
            [
                "afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16",
                os.fspath(input_path),
                os.fspath(decoded_wav),
            ],
            [
                "ffmpeg",
                "-y",
                "-i",
                os.fspath(input_path),
                "-vn",
                "-c:a",
                "pcm_s16le",
                os.fspath(decoded_wav),
            ],
        ]
        _decode_with_command(
            attempts,
            decoded_wav,
            runner,
            f"Failed to decode container audio {input_path} (tried afconvert and ffmpeg)",
        )
        samples, sr = _read_audio_2d(decoded_wav)
        return samples, sr, decoded_wav

    raise ExtractionError(
        f"Unsupported audio format {suffix or '<none>'} for {input_path}; "
        "expected .wav, .flac, .m4a, .mp4, .mov, .aac, or .caf"
    )


def _linear_to_dbfs(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return _DB_FLOOR
    floor_linear = 10.0 ** (_DB_FLOOR / 20.0)
    if value <= floor_linear:
        return _DB_FLOOR
    return float(max(_DB_FLOOR, 20.0 * math.log10(value)))


def detect_speech_regions(
    mono: np.ndarray,
    sample_rate: int,
    *,
    frame_sec: float = 0.020,
    hop_sec: float = 0.010,
    min_speech_sec: float = 0.30,
    bridge_gap_sec: float = 0.30,
    pad_sec: float = 0.05,
) -> list[tuple[int, int]]:
    """Detect active speech sample spans using adaptive NumPy frame energy."""
    if sample_rate <= 0:
        raise ExtractionError(f"sample_rate must be positive, got {sample_rate}")
    arr = np.asarray(mono, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        return []

    n_samples = int(arr.shape[0])
    mono_ac = arr - float(np.mean(arr, dtype=np.float64))
    frame_len = max(1, round(frame_sec * sample_rate))
    hop_len = max(1, round(hop_sec * sample_rate))

    if n_samples <= frame_len:
        rms = float(np.sqrt(np.mean(mono_ac * mono_ac, dtype=np.float64)))
        frame_rms = np.array([rms], dtype=np.float64)
    else:
        sq = mono_ac * mono_ac
        csum = np.empty(n_samples + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(sq, out=csum[1:])
        starts = np.arange(0, n_samples - frame_len + 1, hop_len, dtype=np.int64)
        ends = starts + frame_len
        means = np.maximum(0.0, (csum[ends] - csum[starts]) / float(frame_len))
        frame_rms = np.sqrt(means)

    frame_db = np.array([_linear_to_dbfs(float(val)) for val in frame_rms], dtype=np.float64)
    speech_db = float(np.percentile(frame_db, 90))
    noise_db = float(np.percentile(frame_db, 5))

    if speech_db <= -50.0:
        return []

    if speech_db - noise_db < 10.0:
        if speech_db > -45.0 and noise_db >= -45.0:
            thresh_db = min(noise_db - 3.0, -45.0)
        else:
            return []
    else:
        thresh_db = min(speech_db - 6.0, max(noise_db + 10.0, speech_db - 22.0, -50.0))

    active = frame_db >= thresh_db
    if not np.any(active):
        return []

    raw_spans: list[tuple[int, int]] = []
    n_frames = len(active)
    idx = 0
    while idx < n_frames:
        if not active[idx]:
            idx += 1
            continue
        end_idx = idx
        while end_idx + 1 < n_frames and active[end_idx + 1]:
            end_idx += 1
        start_sample = idx * hop_len
        end_sample = min(n_samples, end_idx * hop_len + frame_len)
        if end_sample > start_sample:
            raw_spans.append((start_sample, end_sample))
        idx = end_idx + 1

    if not raw_spans:
        return []

    bridge_samples = max(0, round(bridge_gap_sec * sample_rate))
    bridged: list[tuple[int, int]] = [raw_spans[0]]
    for start_s, end_s in raw_spans[1:]:
        prev_start, prev_end = bridged[-1]
        if start_s - prev_end <= bridge_samples:
            bridged[-1] = (prev_start, max(prev_end, end_s))
        else:
            bridged.append((start_s, end_s))

    pad_samples = max(0, round(pad_sec * sample_rate))
    min_samples = max(1, round(min_speech_sec * sample_rate))
    padded: list[tuple[int, int]] = []
    for start_s, end_s in bridged:
        if end_s - start_s < min_samples:
            continue
        p_start = max(0, start_s - pad_samples)
        p_end = min(n_samples, end_s + pad_samples)
        if padded and p_start <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], p_end))
        else:
            padded.append((p_start, p_end))
    return padded


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for start_s, end_s in ordered[1:]:
        if start_s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_s))
        else:
            merged.append((start_s, end_s))
    return merged


def _subtract_intervals(
    kept_intervals: Sequence[tuple[int, int]],
    rejected_intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int, bool, bool]]:
    """Subtract rejected spans from kept spans and flag boundaries touching rejected spans."""
    merged_kept = _merge_intervals(kept_intervals)
    merged_rejected = _merge_intervals(rejected_intervals)
    surviving: list[tuple[int, int, bool, bool]] = []

    for k_start, k_end in merged_kept:
        pieces: list[tuple[int, int, bool, bool]] = [(k_start, k_end, False, False)]
        for r_start, r_end in merged_rejected:
            if r_end < k_start or r_start > k_end:
                continue
            next_pieces: list[tuple[int, int, bool, bool]] = []
            for p_start, p_end, adj_left, adj_right in pieces:
                if r_end < p_start or r_start > p_end:
                    next_pieces.append((p_start, p_end, adj_left, adj_right))
                    continue
                if r_start == p_end:
                    next_pieces.append((p_start, p_end, adj_left, True))
                    continue
                if r_end == p_start:
                    next_pieces.append((p_start, p_end, True, adj_right))
                    continue
                if p_start < r_start:
                    next_pieces.append((p_start, min(p_end, r_start), adj_left, True))
                if r_end < p_end:
                    next_pieces.append((max(p_start, r_end), p_end, True, adj_right))
            pieces = next_pieces
        surviving.extend(pieces)

    return surviving


def _generate_sliding_windows(
    region_start: int,
    region_end: int,
    window_samples: int,
    hop_samples: int,
) -> list[tuple[int, int]]:
    if region_end <= region_start:
        return []
    if region_end - region_start <= window_samples:
        return [(region_start, region_end)]
    windows: list[tuple[int, int]] = []
    pos = region_start
    while pos + window_samples <= region_end:
        windows.append((pos, pos + window_samples))
        pos += hop_samples
    if windows[-1][1] < region_end:
        tail_start = max(region_start, region_end - window_samples)
        if tail_start > windows[-1][0]:
            windows.append((tail_start, region_end))
    return windows


@dataclass(frozen=True)
class _CandidateSegment:
    segment_id: str
    start_sample: int
    end_sample: int
    sim_target: float | None = None
    sim_other: float | None = None
    margin: float | None = None
    trimmed_left_sec: float = 0.0
    trimmed_right_sec: float = 0.0


@dataclass(frozen=True)
class _WindowEval:
    region_idx: int
    start_sample: int
    end_sample: int
    sim_target: float
    sim_other: float | None
    margin: float | None
    kept: bool
    skip_reason: str | None


def _emit_clips_for_candidates(
    mono: np.ndarray,
    src_sr: int,
    candidates: Sequence[_CandidateSegment],
    clips_dir: Path,
    config: ExtractConfig,
) -> tuple[list[Path], float, list[SegmentAuditRecord]]:
    clip_paths: list[Path] = []
    audit_records: list[SegmentAuditRecord] = []
    total_duration_sec = 0.0
    clip_counter = 0

    for cand in candidates:
        start_sec = float(cand.start_sample / src_sr)
        end_sec = float(cand.end_sample / src_sr)
        duration_sec = float((cand.end_sample - cand.start_sample) / src_sr)
        if duration_sec < config.min_duration_sec:
            audit_records.append(
                SegmentAuditRecord(
                    segment_id=cand.segment_id,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    duration_sec=duration_sec,
                    kept=False,
                    skip_reason="too_short",
                    output_path=None,
                    sim_target=cand.sim_target,
                    sim_other=cand.sim_other,
                    margin=cand.margin,
                    trimmed_left_sec=cand.trimmed_left_sec,
                    trimmed_right_sec=cand.trimmed_right_sec,
                    is_split=False,
                )
            )
            continue

        seg_samples = mono[cand.start_sample : cand.end_sample]
        if duration_sec > config.max_duration_sec:
            try:
                parts = split_long_audio(
                    seg_samples,
                    src_sr,
                    min_duration_sec=config.min_duration_sec,
                    max_duration_sec=config.max_duration_sec,
                    edge_pad_sec=config.edge_pad_sec,
                )
            except AudioError as exc:
                raise ExtractionError(
                    f"Failed splitting long segment {cand.segment_id}: {exc}"
                ) from exc
            if not parts:
                audit_records.append(
                    SegmentAuditRecord(
                        segment_id=cand.segment_id,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        duration_sec=duration_sec,
                        kept=False,
                        skip_reason="too_long_no_split",
                        output_path=None,
                        sim_target=cand.sim_target,
                        sim_other=cand.sim_other,
                        margin=cand.margin,
                        trimmed_left_sec=cand.trimmed_left_sec,
                        trimmed_right_sec=cand.trimmed_right_sec,
                        is_split=False,
                    )
                )
                continue

            for sub_idx, part in enumerate(parts, start=1):
                part_dur = float(len(part.samples) / src_sr)
                if part_dur < config.min_duration_sec or part_dur > config.max_duration_sec:
                    audit_records.append(
                        SegmentAuditRecord(
                            segment_id=f"{cand.segment_id}_part_{sub_idx:02d}",
                            start_sec=start_sec + part.start_sec,
                            end_sec=start_sec + part.end_sec,
                            duration_sec=part_dur,
                            kept=False,
                            skip_reason="too_short"
                            if part_dur < config.min_duration_sec
                            else "too_long",
                            output_path=None,
                            sim_target=cand.sim_target,
                            sim_other=cand.sim_other,
                            margin=cand.margin,
                            is_split=True,
                        )
                    )
                    continue
                clip_counter += 1
                clip_path = clips_dir / f"{config.clip_prefix}_{clip_counter:04d}.wav"
                resampled = resample_samples(part.samples, src_sr, config.sample_rate)
                write_pcm16_wav(clip_path, resampled, config.sample_rate)
                out_dur = float(len(resampled) / config.sample_rate)
                clip_paths.append(clip_path)
                total_duration_sec += out_dur
                audit_records.append(
                    SegmentAuditRecord(
                        segment_id=f"{cand.segment_id}_part_{sub_idx:02d}",
                        start_sec=start_sec + part.start_sec,
                        end_sec=start_sec + part.end_sec,
                        duration_sec=out_dur,
                        kept=True,
                        skip_reason=None,
                        output_path=str(clip_path),
                        sim_target=cand.sim_target,
                        sim_other=cand.sim_other,
                        margin=cand.margin,
                        trimmed_left_sec=cand.trimmed_left_sec if sub_idx == 1 else 0.0,
                        trimmed_right_sec=cand.trimmed_right_sec if sub_idx == len(parts) else 0.0,
                        is_split=True,
                    )
                )
            continue

        clip_counter += 1
        clip_path = clips_dir / f"{config.clip_prefix}_{clip_counter:04d}.wav"
        resampled = resample_samples(seg_samples, src_sr, config.sample_rate)
        write_pcm16_wav(clip_path, resampled, config.sample_rate)
        out_dur = float(len(resampled) / config.sample_rate)
        clip_paths.append(clip_path)
        total_duration_sec += out_dur
        audit_records.append(
            SegmentAuditRecord(
                segment_id=cand.segment_id,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_sec=out_dur,
                kept=True,
                skip_reason=None,
                output_path=str(clip_path),
                sim_target=cand.sim_target,
                sim_other=cand.sim_other,
                margin=cand.margin,
                trimmed_left_sec=cand.trimmed_left_sec,
                trimmed_right_sec=cand.trimmed_right_sec,
                is_split=False,
            )
        )

    return clip_paths, total_duration_sec, audit_records


def _write_extraction_report(
    report_path: Path,
    *,
    config: ExtractConfig,
    mode: str,
    src_sr: int,
    src_channels: int,
    src_duration_sec: float,
    other_centroid_estimated: bool,
    clip_paths: Sequence[Path],
    total_duration_sec: float,
    skip_counts: Mapping[str, int],
    segments: Sequence[SegmentAuditRecord],
) -> None:
    payload = {
        "mode": mode,
        "input_path": str(config.input_path),
        "output_dir": str(config.output_dir),
        "ref_voice": str(config.ref_voice) if config.ref_voice is not None else None,
        "channel": config.channel,
        "stream_index": config.stream_index,
        "source_audio": {
            "sample_rate": src_sr,
            "channels": src_channels,
            "duration_sec": round(src_duration_sec, 6),
        },
        "parameters": {
            "sample_rate": config.sample_rate,
            "min_duration_sec": config.min_duration_sec,
            "max_duration_sec": config.max_duration_sec,
            "min_similarity": config.min_similarity,
            "min_margin": config.min_margin,
            "window_sec": config.window_sec,
            "hop_sec": config.hop_sec,
            "trim_edge_sec": config.trim_edge_sec,
            "edge_pad_sec": config.edge_pad_sec,
            "model": config.model,
            "backend": config.backend,
            "dtype": config.dtype,
        },
        "other_centroid_estimated": other_centroid_estimated,
        "clip_count": len(clip_paths),
        "total_duration_sec": round(total_duration_sec, 6),
        "skip_counts": dict(sorted(skip_counts.items())),
        "clips": [str(path) for path in clip_paths],
        "segments": [seg.to_dict() for seg in segments],
    }
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _extract_mixed_candidates(
    mono: np.ndarray,
    src_sr: int,
    config: ExtractConfig,
    *,
    embed_audio_path: Path,
    ref_audio_path: Path,
    embedder: SpeakerEmbedder,
) -> tuple[list[_CandidateSegment], list[SegmentAuditRecord], bool]:
    regions = detect_speech_regions(mono, src_sr)
    if not regions:
        return [], [], False

    win_samples = max(1, round(config.window_sec * src_sr))
    hop_samples = max(1, round(config.hop_sec * src_sr))

    window_meta: list[tuple[int, int, int]] = []
    span_coords: list[tuple[int, int]] = []
    for region_idx, (reg_start, reg_end) in enumerate(regions):
        for w_start, w_end in _generate_sliding_windows(
            reg_start, reg_end, win_samples, hop_samples
        ):
            window_meta.append((region_idx, w_start, w_end))
            span_coords.append((w_start, w_end))

    if not span_coords:
        return [], [], False

    batch = embedder.embed_spans(embed_audio_path, ref_audio_path, span_coords)
    if len(batch.span_embeddings) != len(span_coords):
        got_count = len(batch.span_embeddings)
        exp_count = len(span_coords)
        raise ExtractionError(f"Embedder returned {got_count} embeddings, expected {exp_count}")

    ref_vec = _normalize_vector(batch.ref_embedding, "ref_embedding")
    span_vecs = [
        _normalize_vector(vec, f"span[{idx}]") for idx, vec in enumerate(batch.span_embeddings)
    ]

    sim_targets = [float(np.dot(vec, ref_vec)) for vec in span_vecs]
    below_indices = [idx for idx, sim in enumerate(sim_targets) if sim < config.min_similarity]

    other_centroid: np.ndarray | None = None
    other_centroid_estimated = False
    if below_indices:
        other_centroid_estimated = True
        below_sorted = sorted(below_indices, key=lambda idx: sim_targets[idx])
        pure_other_indices = below_sorted[: max(1, len(below_sorted) // 2)]
        mean_vec = np.mean([span_vecs[idx] for idx in pure_other_indices], axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(mean_vec))
        if math.isfinite(norm) and norm > 1e-12:
            other_centroid = mean_vec / norm
        else:
            other_centroid = span_vecs[below_sorted[0]]

    window_evals: list[_WindowEval] = []
    for idx, (region_idx, w_start, w_end) in enumerate(window_meta):
        sim_target = sim_targets[idx]
        sim_other = (
            float(np.dot(span_vecs[idx], other_centroid)) if other_centroid is not None else None
        )
        margin = (sim_target - sim_other) if sim_other is not None else None
        if sim_target < config.min_similarity:
            kept = False
            skip_reason: str | None = "low_similarity"
        elif margin is not None and margin < config.min_margin:
            kept = False
            skip_reason = "low_margin"
        else:
            kept = True
            skip_reason = None
        window_evals.append(
            _WindowEval(
                region_idx=region_idx,
                start_sample=w_start,
                end_sample=w_end,
                sim_target=sim_target,
                sim_other=sim_other,
                margin=margin,
                kept=kept,
                skip_reason=skip_reason,
            )
        )

    all_rejected_spans = _merge_intervals(
        [(item.start_sample, item.end_sample) for item in window_evals if not item.kept]
    )
    trim_samples = round(config.trim_edge_sec * src_sr)

    evals_by_region: dict[int, list[_WindowEval]] = {}
    for item in window_evals:
        evals_by_region.setdefault(item.region_idx, []).append(item)

    candidates: list[_CandidateSegment] = []
    dropped_records: list[SegmentAuditRecord] = []
    cand_counter = 0
    drop_counter = 0

    for region_idx in sorted(evals_by_region):
        region_items = evals_by_region[region_idx]
        kept_wins = [item for item in region_items if item.kept]
        rej_wins = [item for item in region_items if not item.kept]

        # Record contiguous rejected window groups by skip_reason for auditability.
        run_items: list[_WindowEval] = []
        for rej in [*rej_wins, None]:
            if rej is not None and (not run_items or run_items[-1].skip_reason == rej.skip_reason):
                run_items.append(rej)
                continue
            if run_items:
                drop_counter += 1
                r_start = min(item.start_sample for item in run_items)
                r_end = max(item.end_sample for item in run_items)
                sim_t_avg = float(sum(item.sim_target for item in run_items) / len(run_items))
                sim_o_vals = [item.sim_other for item in run_items if item.sim_other is not None]
                margin_vals = [item.margin for item in run_items if item.margin is not None]
                dropped_records.append(
                    SegmentAuditRecord(
                        segment_id=f"rejected_{drop_counter:04d}",
                        start_sec=float(r_start / src_sr),
                        end_sec=float(r_end / src_sr),
                        duration_sec=float((r_end - r_start) / src_sr),
                        kept=False,
                        skip_reason=run_items[0].skip_reason,
                        output_path=None,
                        sim_target=sim_t_avg,
                        sim_other=(
                            float(sum(sim_o_vals) / len(sim_o_vals)) if sim_o_vals else None
                        ),
                        margin=(
                            float(sum(margin_vals) / len(margin_vals)) if margin_vals else None
                        ),
                        is_split=False,
                    )
                )
                run_items = [rej] if rej is not None else []

        if not kept_wins:
            continue

        surviving = _subtract_intervals(
            [(item.start_sample, item.end_sample) for item in kept_wins],
            [(item.start_sample, item.end_sample) for item in rej_wins],
        )

        for s_start, s_end, adj_left, adj_right in surviving:
            # Also trim if a surviving VAD region edge lies within trim_edge_sec of rejected speech.
            if not adj_left and trim_samples > 0:
                for _rej_s, rej_e in all_rejected_spans:
                    if 0 <= s_start - rej_e <= trim_samples:
                        adj_left = True
                        break
            if not adj_right and trim_samples > 0:
                for rej_s, _rej_e in all_rejected_spans:
                    if 0 <= rej_s - s_end <= trim_samples:
                        adj_right = True
                        break

            trim_left = trim_samples if adj_left else 0
            trim_right = trim_samples if adj_right else 0
            trimmed_start = s_start + trim_left
            trimmed_end = s_end - trim_right

            overlapping_kept = [
                item
                for item in kept_wins
                if item.end_sample > s_start and item.start_sample < s_end
            ]
            sim_t_avg = (
                float(sum(item.sim_target for item in overlapping_kept) / len(overlapping_kept))
                if overlapping_kept
                else None
            )
            sim_o_vals = [item.sim_other for item in overlapping_kept if item.sim_other is not None]
            margin_vals = [item.margin for item in overlapping_kept if item.margin is not None]
            sim_o_avg = float(sum(sim_o_vals) / len(sim_o_vals)) if sim_o_vals else None
            margin_avg = float(sum(margin_vals) / len(margin_vals)) if margin_vals else None

            if trimmed_end <= trimmed_start:
                drop_counter += 1
                dropped_records.append(
                    SegmentAuditRecord(
                        segment_id=f"dropped_{drop_counter:04d}",
                        start_sec=float(s_start / src_sr),
                        end_sec=float(s_end / src_sr),
                        duration_sec=float((s_end - s_start) / src_sr),
                        kept=False,
                        skip_reason="too_short_after_trim",
                        output_path=None,
                        sim_target=sim_t_avg,
                        sim_other=sim_o_avg,
                        margin=margin_avg,
                        trimmed_left_sec=float(trim_left / src_sr),
                        trimmed_right_sec=float(trim_right / src_sr),
                        is_split=False,
                    )
                )
                continue

            cand_counter += 1
            candidates.append(
                _CandidateSegment(
                    segment_id=f"seg_{cand_counter:04d}",
                    start_sample=trimmed_start,
                    end_sample=trimmed_end,
                    sim_target=sim_t_avg,
                    sim_other=sim_o_avg,
                    margin=margin_avg,
                    trimmed_left_sec=float(trim_left / src_sr),
                    trimmed_right_sec=float(trim_right / src_sr),
                )
            )

    return candidates, dropped_records, other_centroid_estimated


def extract_speaker(
    config: ExtractConfig,
    *,
    runner: CommandRunner | None = None,
    embedder: SpeakerEmbedder | None = None,
) -> ExtractionResult:
    """Extract single-speaker WAV clips from a 1-on-1 meeting recording."""
    active_runner: CommandRunner = runner if runner is not None else SubprocessRunner()

    if config.ref_voice is not None and not config.ref_voice.is_file():
        raise ExtractionError(f"Reference voice audio file not found: {config.ref_voice}")

    with tempfile.TemporaryDirectory(prefix="qwen3_tts_ft_extract_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        audio_2d, src_sr, decoded_input_wav = _load_audio_2d(
            config.input_path,
            stream_index=config.stream_index,
            tmp_dir=tmp_dir,
            runner=active_runner,
            tag="input",
        )
        src_channels = int(audio_2d.shape[1])
        src_duration_sec = float(audio_2d.shape[0] / src_sr)

        config.output_dir.mkdir(parents=True, exist_ok=True)
        clips_dir = config.output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        if config.ref_voice is not None:
            mode = "mixed"
            mono = np.mean(audio_2d, axis=1, dtype=np.float64)

            ref_2d, _ref_sr, decoded_ref_wav = _load_audio_2d(
                config.ref_voice,
                stream_index=None,
                tmp_dir=tmp_dir,
                runner=active_runner,
                tag="ref_voice",
            )
            if decoded_ref_wav is not None:
                ref_mono = np.mean(ref_2d, axis=1, dtype=np.float32)
                ref_embed_path = tmp_dir / "ref_voice_mono.wav"
                sf.write(
                    os.fspath(ref_embed_path), ref_mono, _ref_sr, subtype="FLOAT", format="WAV"
                )
            else:
                ref_embed_path = config.ref_voice

            if (
                decoded_input_wav is None
                and config.input_path.suffix.lower() in DIRECT_READ_SUFFIXES
                and src_channels == 1
            ):
                embed_audio_path = config.input_path
            else:
                embed_audio_path = tmp_dir / "mixed_mono.wav"
                sf.write(
                    os.fspath(embed_audio_path),
                    mono.astype(np.float32),
                    src_sr,
                    subtype="FLOAT",
                    format="WAV",
                )

            active_embedder: SpeakerEmbedder = (
                embedder
                if embedder is not None
                else SubprocessSpeakerEmbedder(
                    model=config.model,
                    backend=config.backend,
                    device=config.device,
                    dtype=config.dtype,
                    python_executable=config.python_executable,
                    mps_venv=config.mps_venv,
                    cuda_venv=config.cuda_venv,
                    runner=active_runner,
                )
            )
            candidates, pre_audit, other_centroid_estimated = _extract_mixed_candidates(
                mono,
                src_sr,
                config,
                embed_audio_path=embed_audio_path,
                ref_audio_path=ref_embed_path,
                embedder=active_embedder,
            )
        else:
            mode = "channel"
            other_centroid_estimated = False
            pre_audit = []
            if config.channel is not None:
                channel_idx = int(config.channel)
                if channel_idx < 0 or channel_idx >= src_channels:
                    raise ExtractionError(
                        f"Requested channel {channel_idx} is out of range for audio with "
                        f"{src_channels} channel(s)"
                    )
                mono = audio_2d[:, channel_idx].copy()
            else:
                mono = np.mean(audio_2d, axis=1, dtype=np.float64)

            regions = detect_speech_regions(mono, src_sr)
            candidates = [
                _CandidateSegment(
                    segment_id=f"seg_{idx:04d}",
                    start_sample=start_s,
                    end_sample=end_s,
                )
                for idx, (start_s, end_s) in enumerate(regions, start=1)
            ]

        clip_paths, total_duration_sec, post_audit = _emit_clips_for_candidates(
            mono,
            src_sr,
            candidates,
            clips_dir,
            config,
        )

    all_segments = tuple(
        sorted((*pre_audit, *post_audit), key=lambda item: (item.start_sec, item.end_sec))
    )
    skip_counts = dict(
        Counter(
            seg.skip_reason for seg in all_segments if not seg.kept and seg.skip_reason is not None
        )
    )
    report_path = config.output_dir / EXTRACTION_REPORT_FILENAME
    _write_extraction_report(
        report_path,
        config=config,
        mode=mode,
        src_sr=src_sr,
        src_channels=src_channels,
        src_duration_sec=src_duration_sec,
        other_centroid_estimated=other_centroid_estimated,
        clip_paths=clip_paths,
        total_duration_sec=total_duration_sec,
        skip_counts=skip_counts,
        segments=all_segments,
    )

    return ExtractionResult(
        mode=mode,
        output_dir=config.output_dir,
        clips_dir=clips_dir,
        report_path=report_path,
        clip_paths=tuple(clip_paths),
        clip_count=len(clip_paths),
        total_duration_sec=total_duration_sec,
        skip_counts=skip_counts,
        segments=all_segments,
        other_centroid_estimated=other_centroid_estimated,
    )
