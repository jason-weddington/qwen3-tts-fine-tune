"""Acoustic quality analysis, silence-valley chunking, and deterministic resampling."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

_DB_FLOOR = -120.0


class AudioError(RuntimeError):
    """Raised when audio cannot be read, validated, or processed safely."""


@dataclass(frozen=True)
class AudioQualityMetrics:
    """Acoustic quality summary computed for an audio clip."""

    duration_sec: float
    sample_rate: int
    channels: int
    speech_rms_dbfs: float
    noise_floor_dbfs: float
    estimated_snr_db: float
    peak_dbfs: float
    clipping_ratio: float
    dc_offset: float

    def to_dict(self) -> dict[str, float | int]:
        """Serialize metrics to JSON-compatible primitives."""
        return {
            "duration_sec": self.duration_sec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "speech_rms_dbfs": self.speech_rms_dbfs,
            "noise_floor_dbfs": self.noise_floor_dbfs,
            "estimated_snr_db": self.estimated_snr_db,
            "peak_dbfs": self.peak_dbfs,
            "clipping_ratio": self.clipping_ratio,
            "dc_offset": self.dc_offset,
        }


@dataclass(frozen=True)
class SplitSegment:
    """A sub-clip extracted at natural pause/silence valleys."""

    start_sec: float
    end_sec: float
    samples: np.ndarray
    sample_rate: int

    @property
    def duration_sec(self) -> float:
        """Return exact duration of the extracted sample buffer in seconds."""
        return float(len(self.samples) / self.sample_rate)


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AudioError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_samples(samples: object) -> tuple[np.ndarray, int]:
    try:
        arr = np.asarray(samples, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise AudioError(f"Invalid audio sample buffer: {exc}") from exc

    if arr.ndim not in (1, 2):
        raise AudioError(f"Audio samples must be 1D or 2D, got {arr.ndim}D")
    if arr.size == 0 or arr.shape[0] == 0:
        raise AudioError("Audio sample buffer is empty")
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    if channels <= 0:
        raise AudioError(f"Audio must have at least 1 channel, got {channels}")
    if not np.all(np.isfinite(arr)):
        raise AudioError("Audio contains non-finite (NaN/Inf) samples")
    return arr, channels


def _to_mono(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=1, dtype=np.float64)


def _linear_to_dbfs(value: float, floor_db: float = _DB_FLOOR) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return float(floor_db)
    floor_linear = 10.0 ** (floor_db / 20.0)
    if value <= floor_linear:
        return float(floor_db)
    return float(max(floor_db, 20.0 * math.log10(value)))


def _compute_frame_rms(
    mono_ac: np.ndarray,
    sample_rate: int,
    *,
    frame_sec: float = 0.020,
    hop_sec: float = 0.010,
) -> tuple[np.ndarray, int, int]:
    frame_len = max(1, round(frame_sec * sample_rate))
    hop_len = max(1, round(hop_sec * sample_rate))
    n = int(mono_ac.shape[0])
    if n <= frame_len:
        rms = float(np.sqrt(np.mean(mono_ac * mono_ac, dtype=np.float64)))
        return np.array([rms], dtype=np.float64), n, hop_len

    sq = mono_ac * mono_ac
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    starts = np.arange(0, n - frame_len + 1, hop_len, dtype=np.int64)
    ends = starts + frame_len
    means = np.maximum(0.0, (csum[ends] - csum[starts]) / float(frame_len))
    return np.sqrt(means), frame_len, hop_len


def analyze_samples(
    samples: np.ndarray,
    sample_rate: int,
    *,
    clip_threshold: float = 0.99,
) -> AudioQualityMetrics:
    """Compute acoustic cleanliness metrics from an in-memory PCM sample buffer."""
    sr = _require_positive_int(sample_rate, "sample_rate")
    if isinstance(clip_threshold, bool) or not isinstance(clip_threshold, (int, float)):
        raise AudioError(f"clip_threshold must be a float, got {clip_threshold!r}")
    thresh = float(clip_threshold)
    if not math.isfinite(thresh) or not (0.0 < thresh <= 1.0):
        raise AudioError(f"clip_threshold must be in (0, 1], got {clip_threshold!r}")

    arr, channels = _validate_samples(samples)
    mono = _to_mono(arr)
    n_frames = int(arr.shape[0])
    duration_sec = float(n_frames / sr)

    dc_offset = float(np.mean(mono, dtype=np.float64))
    peak_linear = float(np.max(np.abs(arr)))
    peak_dbfs = _linear_to_dbfs(peak_linear)
    clipping_ratio = float(np.mean(np.abs(arr) >= thresh, dtype=np.float64))

    mono_ac = mono - dc_offset
    frame_rms, _, _ = _compute_frame_rms(mono_ac, sr)

    speech_rms_linear = float(np.percentile(frame_rms, 90))
    noise_floor_linear = float(np.percentile(frame_rms, 1))
    speech_rms_dbfs = _linear_to_dbfs(speech_rms_linear)
    noise_floor_dbfs = _linear_to_dbfs(noise_floor_linear)
    estimated_snr_db = float(max(0.0, speech_rms_dbfs - noise_floor_dbfs))

    return AudioQualityMetrics(
        duration_sec=duration_sec,
        sample_rate=sr,
        channels=channels,
        speech_rms_dbfs=speech_rms_dbfs,
        noise_floor_dbfs=noise_floor_dbfs,
        estimated_snr_db=estimated_snr_db,
        peak_dbfs=peak_dbfs,
        clipping_ratio=clipping_ratio,
        dc_offset=dc_offset,
    )


def analyze_audio(
    path: str | os.PathLike[str],
    *,
    clip_threshold: float = 0.99,
) -> AudioQualityMetrics:
    """Read a PCM WAV/FLAC file and return acoustic quality metrics."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise AudioError(f"Audio file not found: {audio_path}")

    try:
        samples, sample_rate = sf.read(os.fspath(audio_path), dtype="float64", always_2d=False)
    except (sf.SoundFileError, OSError, RuntimeError, ValueError) as exc:
        raise AudioError(f"Failed to read audio file {audio_path}: {exc}") from exc

    return analyze_samples(samples, int(sample_rate), clip_threshold=clip_threshold)


def compute_cleanliness_score(metrics: AudioQualityMetrics) -> float:
    """Compute a deterministic cleanliness score (higher is cleaner)."""
    snr_term = min(metrics.estimated_snr_db, 60.0)
    clip_penalty = metrics.clipping_ratio * 1000.0
    dc_penalty = abs(metrics.dc_offset) * 20.0
    level_penalty = 0.0
    if metrics.speech_rms_dbfs < -26.0:
        level_penalty = (-26.0 - metrics.speech_rms_dbfs) * 0.5
    elif metrics.speech_rms_dbfs > -10.0:
        level_penalty = (metrics.speech_rms_dbfs - (-10.0)) * 0.5
    duration_penalty = abs(metrics.duration_sec - 6.5) * 0.1
    return float(snr_term - clip_penalty - dc_penalty - level_penalty - duration_penalty)


@dataclass(frozen=True)
class _SilenceValley:
    start_sec: float
    end_sec: float
    min_energy_sec: float
    min_energy_db: float


def _find_silence_valleys(
    frame_db: np.ndarray,
    frame_len: int,
    hop_len: int,
    sample_rate: int,
    total_duration: float,
    *,
    thresh_db: float,
    min_silence_sec: float,
) -> list[_SilenceValley]:
    is_silent = frame_db <= thresh_db
    valleys: list[_SilenceValley] = []
    n_frames = len(frame_db)
    idx = 0
    while idx < n_frames:
        if not is_silent[idx]:
            idx += 1
            continue
        end_idx = idx
        while end_idx + 1 < n_frames and is_silent[end_idx + 1]:
            end_idx += 1

        run_start_sec = float((idx * hop_len) / sample_rate)
        run_end_sec = float(min(total_duration, (end_idx * hop_len + frame_len) / sample_rate))
        if run_end_sec - run_start_sec >= min_silence_sec:
            run_db = frame_db[idx : end_idx + 1]
            min_db = float(np.min(run_db))
            lowest_offsets = np.flatnonzero(run_db <= min_db + 1.0)
            chosen_offset = int(lowest_offsets[len(lowest_offsets) // 2])
            min_frame = idx + chosen_offset
            min_energy_sec = float(
                min(
                    total_duration,
                    ((min_frame * hop_len) + (frame_len / 2.0)) / sample_rate,
                )
            )
            valleys.append(
                _SilenceValley(
                    start_sec=run_start_sec,
                    end_sec=run_end_sec,
                    min_energy_sec=min_energy_sec,
                    min_energy_db=min_db,
                )
            )
        idx = end_idx + 1
    return valleys


def _split_span_recursive(
    span_start: float,
    span_end: float,
    valleys: list[_SilenceValley],
    *,
    min_duration_sec: float,
    max_duration_sec: float,
    edge_pad_sec: float,
) -> list[tuple[float, float]]:
    duration = span_end - span_start
    if duration < min_duration_sec:
        return []
    if duration <= max_duration_sec:
        return [(span_start, span_end)]

    span_mid = 0.5 * (span_start + span_end)
    candidates: list[tuple[float, float, float, float]] = []
    for valley in valleys:
        if valley.end_sec <= span_start or valley.start_sec >= span_end:
            continue
        left_end = min(valley.min_energy_sec, valley.start_sec + edge_pad_sec)
        right_start = max(valley.min_energy_sec, valley.end_sec - edge_pad_sec)
        left_end = max(span_start, min(left_end, span_end))
        right_start = max(span_start, min(right_start, span_end))
        if left_end - span_start < min_duration_sec:
            continue
        if span_end - right_start < min_duration_sec:
            continue
        if right_start < left_end:
            continue
        candidates.append(
            (
                round(valley.min_energy_db, 1),
                abs(valley.min_energy_sec - span_mid),
                left_end,
                right_start,
            )
        )

    if not candidates:
        return []

    candidates.sort(key=lambda item: (item[0], item[1]))
    for _, _, left_end, right_start in candidates:
        left_parts = _split_span_recursive(
            span_start,
            left_end,
            valleys,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            edge_pad_sec=edge_pad_sec,
        )
        if not left_parts:
            continue
        right_parts = _split_span_recursive(
            right_start,
            span_end,
            valleys,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            edge_pad_sec=edge_pad_sec,
        )
        if not right_parts:
            continue
        return left_parts + right_parts

    return []


def split_long_audio(
    samples: np.ndarray | str | os.PathLike[str],
    sample_rate: int | None = None,
    *,
    min_duration_sec: float = 2.0,
    max_duration_sec: float = 12.0,
    edge_pad_sec: float = 0.08,
    silence_threshold_db: float = -35.0,
    min_silence_sec: float = 0.15,
) -> list[SplitSegment]:
    """Split audio longer than max_duration_sec at lowest-energy silence valleys.

    Fails closed by returning an empty list when a long clip lacks valid quiet
    valleys so speech is never cut mid-utterance.
    """
    if isinstance(samples, (str, os.PathLike)):
        audio_path = Path(samples)
        if not audio_path.is_file():
            raise AudioError(f"Audio file not found: {audio_path}")
        try:
            raw_samples, read_rate = sf.read(
                os.fspath(audio_path), dtype="float64", always_2d=False
            )
        except (sf.SoundFileError, OSError, RuntimeError, ValueError) as exc:
            raise AudioError(f"Failed to read audio file {audio_path}: {exc}") from exc
        sr = _require_positive_int(int(read_rate), "sample_rate")
        arr, _ = _validate_samples(raw_samples)
    else:
        if sample_rate is None:
            raise AudioError("sample_rate is required when passing an in-memory sample array")
        sr = _require_positive_int(sample_rate, "sample_rate")
        arr, _ = _validate_samples(samples)

    if min_duration_sec <= 0.0 or not math.isfinite(min_duration_sec):
        raise AudioError(f"min_duration_sec must be positive, got {min_duration_sec!r}")
    if max_duration_sec <= min_duration_sec or not math.isfinite(max_duration_sec):
        raise AudioError(
            f"max_duration_sec ({max_duration_sec!r}) must exceed "
            f"min_duration_sec ({min_duration_sec!r})"
        )
    if edge_pad_sec < 0.0 or not math.isfinite(edge_pad_sec):
        raise AudioError(f"edge_pad_sec must be non-negative, got {edge_pad_sec!r}")
    if min_silence_sec <= 0.0 or not math.isfinite(min_silence_sec):
        raise AudioError(f"min_silence_sec must be positive, got {min_silence_sec!r}")

    mono = _to_mono(arr)
    n_samples = int(mono.shape[0])
    total_duration = float(n_samples / sr)

    if total_duration < min_duration_sec:
        return []
    if total_duration <= max_duration_sec:
        return [
            SplitSegment(
                start_sec=0.0,
                end_sec=total_duration,
                samples=mono.copy(),
                sample_rate=sr,
            )
        ]

    mono_ac = mono - float(np.mean(mono, dtype=np.float64))
    frame_rms, frame_len, hop_len = _compute_frame_rms(mono_ac, sr)
    frame_db = np.array([_linear_to_dbfs(float(val)) for val in frame_rms], dtype=np.float64)

    speech_db = float(np.percentile(frame_db, 90))
    noise_db = float(np.percentile(frame_db, 2))
    if speech_db - noise_db < 12.0:
        return []

    thresh_db = min(speech_db - 12.0, max(float(silence_threshold_db), noise_db + 6.0))
    valleys = _find_silence_valleys(
        frame_db,
        frame_len,
        hop_len,
        sr,
        total_duration,
        thresh_db=thresh_db,
        min_silence_sec=min_silence_sec,
    )
    if not valleys:
        return []

    span_start = 0.0
    span_end = total_duration
    edge_tol = hop_len / float(sr)
    if valleys and valleys[0].start_sec <= edge_tol:
        trimmed_start = max(0.0, valleys[0].end_sec - edge_pad_sec)
        if span_end - trimmed_start >= min_duration_sec:
            span_start = trimmed_start
    if valleys and valleys[-1].end_sec >= total_duration - edge_tol:
        trimmed_end = min(total_duration, valleys[-1].start_sec + edge_pad_sec)
        if trimmed_end - span_start >= min_duration_sec:
            span_end = trimmed_end

    spans = _split_span_recursive(
        span_start,
        span_end,
        valleys,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        edge_pad_sec=edge_pad_sec,
    )
    if not spans:
        return []

    segments: list[SplitSegment] = []
    for seg_start, seg_end in spans:
        start_idx = max(0, min(n_samples, round(seg_start * sr)))
        end_idx = max(start_idx, min(n_samples, round(seg_end * sr)))
        seg_samples = mono[start_idx:end_idx].copy()
        seg_dur = len(seg_samples) / float(sr)
        if seg_dur < min_duration_sec or seg_dur > max_duration_sec:
            return []
        segments.append(
            SplitSegment(
                start_sec=float(start_idx / sr),
                end_sec=float(end_idx / sr),
                samples=seg_samples,
                sample_rate=sr,
            )
        )
    return segments


def resample_samples(
    samples: np.ndarray,
    src_rate: int,
    target_rate: int = 24000,
) -> np.ndarray:
    """Downmix to mono and deterministically resample using only numpy."""
    src_sr = _require_positive_int(src_rate, "src_rate")
    dst_sr = _require_positive_int(target_rate, "target_rate")
    arr, _ = _validate_samples(samples)
    mono = _to_mono(arr).astype(np.float64, copy=True)

    if src_sr == dst_sr:
        return mono

    work = mono
    if dst_sr < src_sr and len(work) > 8:
        num_taps = min(65, len(work) if len(work) % 2 == 1 else len(work) - 1)
        if num_taps >= 5:
            cutoff = 0.45 * (dst_sr / float(src_sr))
            half = (num_taps - 1) // 2
            n_idx = np.arange(-half, half + 1, dtype=np.float64)
            kernel = np.sinc(2.0 * cutoff * n_idx) * np.hanning(num_taps)
            kernel_sum = float(np.sum(kernel))
            if kernel_sum > 0.0:
                kernel /= kernel_sum
                padded = np.pad(work, (half, half), mode="edge")
                work = np.convolve(padded, kernel, mode="valid")

    out_len = max(1, round(len(work) * (dst_sr / float(src_sr))))
    src_positions = np.arange(len(work), dtype=np.float64)
    dst_positions = np.arange(out_len, dtype=np.float64) * (src_sr / float(dst_sr))
    dst_positions = np.clip(dst_positions, 0.0, float(max(0, len(work) - 1)))
    return np.interp(dst_positions, src_positions, work).astype(np.float64, copy=False)


def write_pcm16_wav(
    path: str | os.PathLike[str],
    samples: np.ndarray,
    sample_rate: int,
) -> Path:
    """Write samples as a mono 16-bit PCM WAV file."""
    sr = _require_positive_int(sample_rate, "sample_rate")
    arr, _ = _validate_samples(samples)
    mono = np.clip(_to_mono(arr), -1.0, 1.0)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(os.fspath(target), mono, sr, subtype="PCM_16", format="WAV")
    except (sf.SoundFileError, OSError, RuntimeError, ValueError) as exc:
        raise AudioError(f"Failed to write WAV file {target}: {exc}") from exc
    return target


def resample_audio_to_wav(
    src_path: str | os.PathLike[str],
    dst_path: str | os.PathLike[str],
    *,
    target_sample_rate: int = 24000,
) -> Path:
    """Downmix and resample a source audio file into a new 16-bit mono PCM WAV."""
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise AudioError(f"Source audio file not found: {src}")
    if src.resolve() == dst.resolve():
        raise AudioError(f"Destination must not overwrite source audio file: {src}")

    dst_sr = _require_positive_int(target_sample_rate, "target_sample_rate")
    try:
        samples, src_sr = sf.read(os.fspath(src), dtype="float64", always_2d=False)
    except (sf.SoundFileError, OSError, RuntimeError, ValueError) as exc:
        raise AudioError(f"Failed to read source audio file {src}: {exc}") from exc

    resampled = resample_samples(samples, int(src_sr), dst_sr)
    return write_pcm16_wav(dst, resampled, dst_sr)
