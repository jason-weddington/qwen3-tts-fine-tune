"""Dataset curation for Scriber archives and generic WAV/FLAC directories."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from qwen3_tts_ft.audio import (
    AudioError,
    AudioQualityMetrics,
    analyze_audio,
    compute_cleanliness_score,
    resample_audio_to_wav,
    split_long_audio,
    write_pcm16_wav,
)
from qwen3_tts_ft.config import SUPPORTED_SAMPLE_RATES
from qwen3_tts_ft.runner import CommandExecutionError, CommandRunner, SubprocessRunner

_SCRIBER_MARKERS: frozenset[str] = frozenset(
    {
        "entry.json",
        "segments",
        "audio.m4a",
        "audio.wav",
        "audio.flac",
        "transcript.raw.txt",
        "transcript.txt",
    }
)
_SUPPORTED_AUDIO_SUFFIXES: frozenset[str] = frozenset({".wav", ".flac", ".m4a"})
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class CurationError(RuntimeError):
    """Raised when dataset curation cannot proceed safely."""


@runtime_checkable
class Transcriber(Protocol):
    """Protocol for transcribing individual speech clips on demand."""

    def transcribe(self, audio_path: Path) -> str:
        """Return a transcript string for the given single-utterance WAV path."""


class CommandTranscriber:
    """Transcriber backed by an external CLI template executed via CommandRunner."""

    def __init__(
        self,
        command_template: str | Sequence[str],
        *,
        runner: CommandRunner | None = None,
        timeout: float | None = None,
    ) -> None:
        if isinstance(command_template, str):
            tokens = shlex.split(command_template)
        elif isinstance(command_template, Sequence) and not isinstance(
            command_template, (bytes, bytearray)
        ):
            tokens = [str(token) for token in command_template]
        else:
            raise CurationError("command_template must be a string or sequence of strings")

        if not tokens or not tokens[0]:
            raise CurationError("transcribe_cmd must not be empty")

        self._template = tuple(tokens)
        self._runner: CommandRunner = runner if runner is not None else SubprocessRunner()
        self._timeout = timeout

    def transcribe(self, audio_path: Path) -> str:
        audio_str = os.fspath(audio_path)
        argv: list[str] = []
        replaced = False
        for token in self._template:
            if "{audio}" in token:
                argv.append(token.replace("{audio}", audio_str))
                replaced = True
            else:
                argv.append(token)
        if not replaced:
            argv.append(audio_str)

        result = self._runner.run(argv, check=True, timeout=self._timeout)
        return result.stdout.strip()


@dataclass(frozen=True)
class CurateConfig:
    """Configuration for curating raw audio archives into a training manifest."""

    source_dir: Path
    output_dir: Path
    speaker_name: str = "custom_speaker"
    sample_rate: int = 24000
    target_minutes: float = 20.0
    min_duration_sec: float = 2.0
    max_duration_sec: float = 12.0
    min_snr_db: float = 18.0
    max_clipping_ratio: float = 0.001
    allow_lossy: bool = False
    split_long: bool = True
    edge_pad_sec: float = 0.08
    ref_audio: Path | None = None
    ref_min_duration_sec: float = 5.0
    ref_max_duration_sec: float = 8.0
    transcribe_cmd: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_dir", Path(self.source_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.ref_audio is not None:
            object.__setattr__(self, "ref_audio", Path(self.ref_audio))

        if isinstance(self.sample_rate, bool) or self.sample_rate not in SUPPORTED_SAMPLE_RATES:
            supported = ", ".join(str(r) for r in sorted(SUPPORTED_SAMPLE_RATES))
            raise CurationError(
                f"sample_rate must be one of {{{supported}}}, got {self.sample_rate}"
            )

        for name in (
            "target_minutes",
            "min_duration_sec",
            "max_duration_sec",
            "ref_min_duration_sec",
            "ref_max_duration_sec",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise CurationError(f"{name} must be positive and finite, got {val!r}")

        if self.max_duration_sec <= self.min_duration_sec:
            raise CurationError(
                f"max_duration_sec ({self.max_duration_sec}) must exceed "
                f"min_duration_sec ({self.min_duration_sec})"
            )
        if self.ref_max_duration_sec < self.ref_min_duration_sec:
            raise CurationError(
                f"ref_max_duration_sec ({self.ref_max_duration_sec}) must be >= "
                f"ref_min_duration_sec ({self.ref_min_duration_sec})"
            )
        if not math.isfinite(self.min_snr_db):
            raise CurationError(f"min_snr_db must be finite, got {self.min_snr_db!r}")
        if not math.isfinite(self.max_clipping_ratio) or not (
            0.0 <= self.max_clipping_ratio <= 1.0
        ):
            raise CurationError(
                f"max_clipping_ratio must be in [0, 1], got {self.max_clipping_ratio!r}"
            )
        if not math.isfinite(self.edge_pad_sec) or self.edge_pad_sec < 0.0:
            raise CurationError(f"edge_pad_sec must be >= 0 and finite, got {self.edge_pad_sec!r}")


@dataclass(frozen=True)
class ClipRecord:
    """Audit record for every evaluated candidate or selected training clip."""

    clip_id: str
    source_path: str
    output_path: str | None
    transcript: str | None
    transcript_source: str | None
    source_format: str
    is_lossy: bool
    is_split: bool
    selected: bool
    skip_reason: str | None
    cleanliness_score: float | None
    metrics: AudioQualityMetrics | None
    entry_id: str | None = None
    mic_device: str | None = None
    mic_quietest_rms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into JSON-friendly dictionary."""
        return {
            "clip_id": self.clip_id,
            "source_path": self.source_path,
            "output_path": self.output_path,
            "transcript": self.transcript,
            "transcript_source": self.transcript_source,
            "source_format": self.source_format,
            "is_lossy": self.is_lossy,
            "is_split": self.is_split,
            "selected": self.selected,
            "skip_reason": self.skip_reason,
            "cleanliness_score": self.cleanliness_score,
            "metrics": self.metrics.to_dict() if self.metrics is not None else None,
            "entry_id": self.entry_id,
            "mic_device": self.mic_device,
            "mic_quietest_rms": self.mic_quietest_rms,
        }


@dataclass(frozen=True)
class CurationResult:
    """Summary returned after curating a dataset directory."""

    output_dir: Path
    manifest_path: Path
    report_path: Path
    ref_audio_path: Path | None
    selected_count: int
    total_duration_sec: float
    skip_counts: dict[str, int]
    clips: tuple[ClipRecord, ...]


@dataclass(frozen=True)
class _MicLogMetadata:
    device: str | None
    quietest_rms: float | None


@dataclass(frozen=True)
class _DiscoveredInput:
    clip_id: str
    source_path: Path
    transcript: str | None
    transcript_source: str | None
    entry_id: str | None = None
    mic_device: str | None = None
    mic_quietest_rms: float | None = None


def _natural_sort_key(path: Path) -> tuple[object, ...]:
    parts = re.split(r"(\d+)", path.name.lower())
    return tuple(int(part) if part.isdigit() else part for part in parts)


def _sanitize_clip_id(raw_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw_id).strip("._")
    return cleaned or "clip"


def _read_nonempty_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        text = " ".join(path.read_text(encoding="utf-8").split())
    except (OSError, UnicodeDecodeError):
        return None
    return text or None


def _coerce_optional_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        try:
            num = float(value.strip())
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def _coerce_optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _load_microphone_log(
    candidates: Sequence[Path],
) -> tuple[dict[str, _MicLogMetadata], dict[str, _MicLogMetadata]]:
    by_id: dict[str, _MicLogMetadata] = {}
    by_timestamp: dict[str, _MicLogMetadata] = {}

    for log_path in candidates:
        if not log_path.is_file():
            continue
        try:
            lines = log_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue

            device = None
            for key in ("device", "device_name", "microphone", "input_device"):
                device = _coerce_optional_str(row.get(key))
                if device is not None:
                    break

            quietest_rms = None
            for key in ("quietest_rms", "quietest_rms_db", "noise_floor_rms"):
                quietest_rms = _coerce_optional_float(row.get(key))
                if quietest_rms is not None:
                    break

            meta = _MicLogMetadata(device=device, quietest_rms=quietest_rms)
            for key in ("entry_id", "id", "recording_id", "session_id"):
                entry_key = _coerce_optional_str(row.get(key))
                if entry_key is not None:
                    by_id[entry_key] = meta
                    break

            for key in ("timestamp", "created_at", "recorded_at"):
                ts_key = _coerce_optional_str(row.get(key))
                if ts_key is not None:
                    by_timestamp[ts_key] = meta
                    break

    return by_id, by_timestamp


def _is_scriber_entry_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any((path / marker).exists() for marker in _SCRIBER_MARKERS)


def _detect_scriber_library_dir(source_dir: Path) -> Path | None:
    library_sub = source_dir / "library"
    if library_sub.is_dir():
        return library_sub
    if any(_is_scriber_entry_dir(child) for child in source_dir.iterdir() if child.is_dir()):
        return source_dir
    return None


def _read_entry_json(entry_dir: Path) -> dict[str, Any]:
    entry_json_path = entry_dir / "entry.json"
    if not entry_json_path.is_file():
        return {}
    try:
        loaded = json.loads(entry_json_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _extract_entry_transcript(
    entry_dir: Path, entry_data: dict[str, Any]
) -> tuple[str | None, str | None]:
    raw_txt = _read_nonempty_text(entry_dir / "transcript.raw.txt")
    if raw_txt is not None:
        return raw_txt, "transcript.raw.txt"

    edited_txt = _read_nonempty_text(entry_dir / "transcript.txt")
    if edited_txt is not None:
        return edited_txt, "transcript.txt"

    for key in ("raw_transcript", "transcript", "text"):
        val = _coerce_optional_str(entry_data.get(key))
        if val is not None:
            return " ".join(val.split()), f"entry.json:{key}"

    return None, None


def _discover_scriber_inputs(source_dir: Path, library_dir: Path) -> list[_DiscoveredInput]:
    mic_by_id, mic_by_ts = _load_microphone_log(
        (
            library_dir / "microphone-log.jsonl",
            library_dir.parent / "microphone-log.jsonl",
            source_dir / "microphone-log.jsonl",
            source_dir.parent / "microphone-log.jsonl",
        )
    )

    inputs: list[_DiscoveredInput] = []
    entry_dirs = sorted(
        (p for p in library_dir.iterdir() if p.is_dir()),
        key=lambda p: p.name,
    )
    for entry_dir in entry_dirs:
        entry_data = _read_entry_json(entry_dir)
        entry_id = _coerce_optional_str(entry_data.get("id")) or entry_dir.name
        mic_meta = mic_by_id.get(entry_id) or mic_by_id.get(entry_dir.name)
        if mic_meta is None:
            for ts_key in ("timestamp", "created_at", "recorded_at"):
                ts_val = _coerce_optional_str(entry_data.get(ts_key))
                if ts_val and ts_val in mic_by_ts:
                    mic_meta = mic_by_ts[ts_val]
                    break

        mic_device = mic_meta.device if mic_meta is not None else None
        mic_quietest_rms = mic_meta.quietest_rms if mic_meta is not None else None
        entry_transcript, entry_tx_source = _extract_entry_transcript(entry_dir, entry_data)

        segments_dir = entry_dir / "segments"
        lossless_segments: list[Path] = []
        lossy_segments: list[Path] = []
        if segments_dir.is_dir():
            seg_files = sorted(
                (p for p in segments_dir.iterdir() if p.is_file()),
                key=_natural_sort_key,
            )
            lossless_segments = [p for p in seg_files if p.suffix.lower() in {".wav", ".flac"}]
            lossy_segments = [p for p in seg_files if p.suffix.lower() == ".m4a"]

        if lossless_segments:
            audio_files = lossless_segments
        else:
            root_lossless: list[Path] = []
            for candidate_name in ("audio.wav", "audio.flac"):
                candidate = entry_dir / candidate_name
                if candidate.is_file():
                    root_lossless.append(candidate)
            if not root_lossless:
                root_lossless = sorted(
                    (
                        p
                        for p in entry_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in {".wav", ".flac"}
                    ),
                    key=_natural_sort_key,
                )
            if root_lossless:
                audio_files = root_lossless
            elif lossy_segments:
                audio_files = lossy_segments
            else:
                audio_m4a = entry_dir / "audio.m4a"
                if audio_m4a.is_file():
                    audio_files = [audio_m4a]
                else:
                    audio_files = sorted(
                        (
                            p
                            for p in entry_dir.iterdir()
                            if p.is_file() and p.suffix.lower() == ".m4a"
                        ),
                        key=_natural_sort_key,
                    )

        multi_segment = len(audio_files) > 1
        for audio_file in audio_files:
            rel = audio_file.relative_to(library_dir)
            clip_id = _sanitize_clip_id(str(rel.with_suffix("")).replace(os.sep, "_"))
            if multi_segment:
                # Never copy a whole-entry transcript across multi-segment clips.
                seg_raw = _read_nonempty_text(audio_file.with_suffix(".raw.txt"))
                seg_txt = _read_nonempty_text(audio_file.with_suffix(".txt"))
                if seg_raw is not None:
                    tx, tx_src = seg_raw, "segment.raw.txt"
                elif seg_txt is not None:
                    tx, tx_src = seg_txt, "segment.txt"
                else:
                    tx, tx_src = None, None
            else:
                seg_raw = _read_nonempty_text(audio_file.with_suffix(".raw.txt"))
                seg_txt = _read_nonempty_text(audio_file.with_suffix(".txt"))
                if seg_raw is not None:
                    tx, tx_src = seg_raw, "segment.raw.txt"
                elif entry_transcript is not None:
                    tx, tx_src = entry_transcript, entry_tx_source
                elif seg_txt is not None:
                    tx, tx_src = seg_txt, "segment.txt"
                else:
                    tx, tx_src = None, None

            inputs.append(
                _DiscoveredInput(
                    clip_id=clip_id,
                    source_path=audio_file,
                    transcript=tx,
                    transcript_source=tx_src,
                    entry_id=entry_id,
                    mic_device=mic_device,
                    mic_quietest_rms=mic_quietest_rms,
                )
            )
    return inputs


def _load_generic_jsonl_transcripts(source_dir: Path) -> dict[str, tuple[str, str]]:
    mapping: dict[str, tuple[str, str]] = {}
    jsonl_files = sorted(
        p for p in source_dir.rglob("*.jsonl") if p.is_file() and p.name != "microphone-log.jsonl"
    )
    for jsonl_path in jsonl_files:
        try:
            lines = jsonl_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue

            text_val = None
            for text_key in ("raw_transcript", "text", "transcript"):
                cand = _coerce_optional_str(row.get(text_key))
                if cand is not None:
                    text_val = " ".join(cand.split())
                    break
            if text_val is None:
                continue

            for key_name in ("audio", "file", "filename", "path", "id", "clip_id"):
                ref_val = _coerce_optional_str(row.get(key_name))
                if ref_val is not None:
                    ref_path = Path(ref_val)
                    source_label = f"jsonl:{jsonl_path.name}"
                    mapping[ref_val] = (text_val, source_label)
                    mapping[ref_path.name] = (text_val, source_label)
                    mapping[ref_path.stem] = (text_val, source_label)
                    break
    return mapping


def _discover_generic_inputs(source_dir: Path) -> list[_DiscoveredInput]:
    jsonl_map = _load_generic_jsonl_transcripts(source_dir)
    audio_files = sorted(
        (
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in _SUPPORTED_AUDIO_SUFFIXES
        ),
        key=lambda p: p.relative_to(source_dir).as_posix(),
    )

    inputs: list[_DiscoveredInput] = []
    for audio_file in audio_files:
        rel = audio_file.relative_to(source_dir)
        rel_posix = rel.as_posix()
        clip_id = _sanitize_clip_id(str(rel.with_suffix("")).replace(os.sep, "_"))

        raw_txt = _read_nonempty_text(audio_file.with_suffix(".raw.txt"))
        paired_txt = _read_nonempty_text(audio_file.with_suffix(".txt"))
        if raw_txt is not None:
            tx, tx_src = raw_txt, "paired.raw.txt"
        elif paired_txt is not None:
            tx, tx_src = paired_txt, "paired.txt"
        else:
            mapped = (
                jsonl_map.get(rel_posix)
                or jsonl_map.get(audio_file.name)
                or jsonl_map.get(audio_file.stem)
            )
            if mapped is not None:
                tx, tx_src = mapped
            else:
                tx, tx_src = None, None

        inputs.append(
            _DiscoveredInput(
                clip_id=clip_id,
                source_path=audio_file,
                transcript=tx,
                transcript_source=tx_src,
            )
        )
    return inputs


def _decode_lossy_to_wav(
    src_path: Path,
    dst_wav: Path,
    *,
    sample_rate: int,
    runner: CommandRunner,
) -> bool:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    attempts = (
        [
            "ffmpeg",
            "-y",
            "-i",
            os.fspath(src_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            os.fspath(dst_wav),
        ],
        [
            "afconvert",
            "-f",
            "WAVE",
            "-d",
            f"LEI16@{sample_rate}",
            "-c",
            "1",
            os.fspath(src_path),
            os.fspath(dst_wav),
        ],
    )
    for argv in attempts:
        if dst_wav.exists():
            dst_wav.unlink()
        try:
            res = runner.run(argv, check=False)
        except (FileNotFoundError, OSError):
            continue
        if res.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 0:
            return True
    return False


def _make_skipped_record(
    item: _DiscoveredInput,
    *,
    clip_id: str | None = None,
    source_format: str,
    is_lossy: bool,
    is_split: bool,
    skip_reason: str,
    metrics: AudioQualityMetrics | None = None,
    transcript: str | None = None,
    transcript_source: str | None = None,
) -> ClipRecord:
    return ClipRecord(
        clip_id=clip_id or item.clip_id,
        source_path=str(item.source_path.resolve()),
        output_path=None,
        transcript=transcript,
        transcript_source=transcript_source,
        source_format=source_format,
        is_lossy=is_lossy,
        is_split=is_split,
        selected=False,
        skip_reason=skip_reason,
        cleanliness_score=None,
        metrics=metrics,
        entry_id=item.entry_id,
        mic_device=item.mic_device,
        mic_quietest_rms=item.mic_quietest_rms,
    )


@dataclass(frozen=True)
class _PreparedCandidate:
    clip_id: str
    item: _DiscoveredInput
    staging_wav: Path
    source_format: str
    is_lossy: bool
    is_split: bool
    metrics: AudioQualityMetrics
    transcript: str
    transcript_source: str
    cleanliness_score: float


def curate_dataset(
    config: CurateConfig,
    *,
    runner: CommandRunner | None = None,
    transcriber: Transcriber | None = None,
) -> CurationResult:
    """Curate Scriber or generic WAV/FLAC directories into train_raw.jsonl + ref.wav."""
    if not config.source_dir.is_dir():
        raise CurationError(f"Source directory does not exist: {config.source_dir}")

    active_runner: CommandRunner = runner if runner is not None else SubprocessRunner()
    active_transcriber = transcriber
    if active_transcriber is None and config.transcribe_cmd:
        active_transcriber = CommandTranscriber(config.transcribe_cmd, runner=active_runner)

    if config.ref_audio is not None:
        if not config.ref_audio.is_file():
            raise CurationError(f"Reference audio file not found: {config.ref_audio}")
        try:
            analyze_audio(config.ref_audio)
        except AudioError as exc:
            raise CurationError(f"Invalid reference audio {config.ref_audio}: {exc}") from exc

    library_dir = _detect_scriber_library_dir(config.source_dir)
    if library_dir is not None:
        discovered = _discover_scriber_inputs(config.source_dir, library_dir)
    else:
        discovered = _discover_generic_inputs(config.source_dir)

    records: list[ClipRecord] = []
    survivors: list[_PreparedCandidate] = []
    seen_clip_ids: set[str] = set()

    def _unique_id(base_id: str) -> str:
        candidate = base_id
        suffix = 2
        while candidate in seen_clip_ids:
            candidate = f"{base_id}_{suffix}"
            suffix += 1
        seen_clip_ids.add(candidate)
        return candidate

    with tempfile.TemporaryDirectory(prefix="qwen3_tts_ft_curate_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        staging_counter = 0

        for item in discovered:
            suffix = item.source_path.suffix.lower()
            source_format = suffix.lstrip(".") or "unknown"
            is_lossy = suffix == ".m4a"
            work_path = item.source_path

            if is_lossy:
                if not config.allow_lossy:
                    records.append(
                        _make_skipped_record(
                            item,
                            clip_id=_unique_id(item.clip_id),
                            source_format=source_format,
                            is_lossy=True,
                            is_split=False,
                            skip_reason="lossy_audio_refused",
                        )
                    )
                    continue
                staging_counter += 1
                decoded_wav = tmp_dir / f"decoded_{staging_counter:05d}.wav"
                ok = _decode_lossy_to_wav(
                    item.source_path,
                    decoded_wav,
                    sample_rate=config.sample_rate,
                    runner=active_runner,
                )
                if not ok:
                    records.append(
                        _make_skipped_record(
                            item,
                            clip_id=_unique_id(item.clip_id),
                            source_format=source_format,
                            is_lossy=True,
                            is_split=False,
                            skip_reason="lossy_decode_failed",
                        )
                    )
                    continue
                work_path = decoded_wav

            try:
                base_metrics = analyze_audio(work_path)
            except AudioError:
                records.append(
                    _make_skipped_record(
                        item,
                        clip_id=_unique_id(item.clip_id),
                        source_format=source_format,
                        is_lossy=is_lossy,
                        is_split=False,
                        skip_reason="unreadable_audio",
                    )
                )
                continue

            sub_items: list[
                tuple[str, Path, AudioQualityMetrics, bool, str | None, str | None]
            ] = []
            if base_metrics.duration_sec > config.max_duration_sec:
                if not config.split_long:
                    records.append(
                        _make_skipped_record(
                            item,
                            clip_id=_unique_id(item.clip_id),
                            source_format=source_format,
                            is_lossy=is_lossy,
                            is_split=False,
                            skip_reason="too_long",
                            metrics=base_metrics,
                        )
                    )
                    continue

                segments = split_long_audio(
                    work_path,
                    min_duration_sec=config.min_duration_sec,
                    max_duration_sec=config.max_duration_sec,
                    edge_pad_sec=config.edge_pad_sec,
                )
                if not segments:
                    records.append(
                        _make_skipped_record(
                            item,
                            clip_id=_unique_id(item.clip_id),
                            source_format=source_format,
                            is_lossy=is_lossy,
                            is_split=False,
                            skip_reason="no_split_valley",
                            metrics=base_metrics,
                        )
                    )
                    continue

                multi_part = len(segments) > 1
                for seg_idx, segment in enumerate(segments, start=1):
                    staging_counter += 1
                    seg_wav = tmp_dir / f"split_{staging_counter:05d}.wav"
                    write_pcm16_wav(seg_wav, segment.samples, segment.sample_rate)
                    seg_metrics = analyze_audio(seg_wav)
                    seg_id = f"{item.clip_id}_part{seg_idx:03d}" if multi_part else item.clip_id
                    # Never copy whole-entry text onto split sub-clips.
                    seg_tx = None if multi_part else item.transcript
                    seg_tx_src = None if multi_part else item.transcript_source
                    sub_items.append((seg_id, seg_wav, seg_metrics, multi_part, seg_tx, seg_tx_src))
            else:
                sub_items.append(
                    (
                        item.clip_id,
                        work_path,
                        base_metrics,
                        False,
                        item.transcript,
                        item.transcript_source,
                    )
                )

            for raw_sub_id, cand_wav, metrics, is_split, tx, tx_src in sub_items:
                clip_id = _unique_id(raw_sub_id)
                skip_reason: str | None = None
                if metrics.duration_sec < config.min_duration_sec:
                    skip_reason = "too_short"
                elif metrics.duration_sec > config.max_duration_sec:
                    skip_reason = "too_long"
                elif metrics.clipping_ratio > config.max_clipping_ratio:
                    skip_reason = "clipping"
                elif metrics.estimated_snr_db < config.min_snr_db:
                    skip_reason = "low_snr"

                if skip_reason is not None:
                    records.append(
                        _make_skipped_record(
                            item,
                            clip_id=clip_id,
                            source_format=source_format,
                            is_lossy=is_lossy,
                            is_split=is_split,
                            skip_reason=skip_reason,
                            metrics=metrics,
                        )
                    )
                    continue

                staging_counter += 1
                resampled_staging = tmp_dir / f"ready_{staging_counter:05d}.wav"
                resample_audio_to_wav(
                    cand_wav,
                    resampled_staging,
                    target_sample_rate=config.sample_rate,
                )

                resolved_tx = tx
                resolved_tx_src = tx_src
                if resolved_tx is None:
                    if active_transcriber is None:
                        records.append(
                            _make_skipped_record(
                                item,
                                clip_id=clip_id,
                                source_format=source_format,
                                is_lossy=is_lossy,
                                is_split=is_split,
                                skip_reason="needs_transcription",
                                metrics=metrics,
                            )
                        )
                        continue
                    try:
                        resolved_tx = active_transcriber.transcribe(resampled_staging)
                    except (
                        CommandExecutionError,
                        CurationError,
                        OSError,
                        RuntimeError,
                        ValueError,
                    ):
                        records.append(
                            _make_skipped_record(
                                item,
                                clip_id=clip_id,
                                source_format=source_format,
                                is_lossy=is_lossy,
                                is_split=is_split,
                                skip_reason="transcription_failed",
                                metrics=metrics,
                            )
                        )
                        continue
                    resolved_tx_src = "transcriber"

                cleaned_tx = " ".join(resolved_tx.split())
                if not cleaned_tx:
                    records.append(
                        _make_skipped_record(
                            item,
                            clip_id=clip_id,
                            source_format=source_format,
                            is_lossy=is_lossy,
                            is_split=is_split,
                            skip_reason="empty_transcript",
                            metrics=metrics,
                        )
                    )
                    continue

                score = compute_cleanliness_score(metrics)
                survivors.append(
                    _PreparedCandidate(
                        clip_id=clip_id,
                        item=item,
                        staging_wav=resampled_staging,
                        source_format=source_format,
                        is_lossy=is_lossy,
                        is_split=is_split,
                        metrics=metrics,
                        transcript=cleaned_tx,
                        transcript_source=resolved_tx_src or "unknown",
                        cleanliness_score=score,
                    )
                )

        survivors.sort(key=lambda cand: (-cand.cleanliness_score, cand.clip_id))
        target_budget_sec = config.target_minutes * 60.0
        selected: list[tuple[_PreparedCandidate, Path]] = []
        total_duration_sec = 0.0

        config.output_dir.mkdir(parents=True, exist_ok=True)
        clips_dir = config.output_dir / "clips"

        for cand in survivors:
            if total_duration_sec + cand.metrics.duration_sec <= target_budget_sec + 1e-6:
                clips_dir.mkdir(parents=True, exist_ok=True)
                out_wav = (clips_dir / f"{cand.clip_id}.wav").resolve()
                shutil.copyfile(cand.staging_wav, out_wav)
                selected.append((cand, out_wav))
                total_duration_sec += cand.metrics.duration_sec
            else:
                records.append(
                    ClipRecord(
                        clip_id=cand.clip_id,
                        source_path=str(cand.item.source_path.resolve()),
                        output_path=None,
                        transcript=cand.transcript,
                        transcript_source=cand.transcript_source,
                        source_format=cand.source_format,
                        is_lossy=cand.is_lossy,
                        is_split=cand.is_split,
                        selected=False,
                        skip_reason="over_target_budget",
                        cleanliness_score=cand.cleanliness_score,
                        metrics=cand.metrics,
                        entry_id=cand.item.entry_id,
                        mic_device=cand.item.mic_device,
                        mic_quietest_rms=cand.item.mic_quietest_rms,
                    )
                )

    ref_audio_path: Path | None = None
    ref_dest = (config.output_dir / "ref.wav").resolve()
    if config.ref_audio is not None:
        resample_audio_to_wav(
            config.ref_audio,
            ref_dest,
            target_sample_rate=config.sample_rate,
        )
        ref_audio_path = ref_dest
    elif selected:
        in_window = [
            pair
            for pair in selected
            if config.ref_min_duration_sec
            <= pair[0].metrics.duration_sec
            <= config.ref_max_duration_sec
        ]
        if in_window:
            chosen_pair = min(
                in_window,
                key=lambda pair: (-pair[0].cleanliness_score, pair[0].clip_id),
            )
        else:
            ref_midpoint = 0.5 * (config.ref_min_duration_sec + config.ref_max_duration_sec)
            chosen_pair = min(
                selected,
                key=lambda pair: (
                    abs(pair[0].metrics.duration_sec - ref_midpoint),
                    -pair[0].cleanliness_score,
                    pair[0].clip_id,
                ),
            )
        shutil.copyfile(chosen_pair[1], ref_dest)
        ref_audio_path = ref_dest

    for cand, out_wav in selected:
        records.append(
            ClipRecord(
                clip_id=cand.clip_id,
                source_path=str(cand.item.source_path.resolve()),
                output_path=str(out_wav),
                transcript=cand.transcript,
                transcript_source=cand.transcript_source,
                source_format=cand.source_format,
                is_lossy=cand.is_lossy,
                is_split=cand.is_split,
                selected=True,
                skip_reason=None,
                cleanliness_score=cand.cleanliness_score,
                metrics=cand.metrics,
                entry_id=cand.item.entry_id,
                mic_device=cand.item.mic_device,
                mic_quietest_rms=cand.item.mic_quietest_rms,
            )
        )

    manifest_path = (config.output_dir / "train_raw.jsonl").resolve()
    ref_str = str(ref_audio_path) if ref_audio_path is not None else ""
    manifest_lines = [
        json.dumps(
            {
                "audio": str(out_wav),
                "text": cand.transcript,
                "ref_audio": ref_str,
            },
            ensure_ascii=False,
        )
        for cand, out_wav in selected
    ]
    manifest_path.write_text(
        ("\n".join(manifest_lines) + "\n") if manifest_lines else "",
        encoding="utf-8",
    )

    skip_counts = dict(
        sorted(Counter(rec.skip_reason for rec in records if rec.skip_reason is not None).items())
    )
    report_path = (config.output_dir / "curation_report.json").resolve()
    report_payload = {
        "speaker_name": config.speaker_name,
        "sample_rate": config.sample_rate,
        "source_dir": str(config.source_dir.resolve()),
        "output_dir": str(config.output_dir.resolve()),
        "target_minutes": config.target_minutes,
        "selected_count": len(selected),
        "total_duration_sec": round(total_duration_sec, 6),
        "ref_audio": str(ref_audio_path) if ref_audio_path is not None else None,
        "skip_counts": skip_counts,
        "clips": [rec.to_dict() for rec in records],
    }
    report_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return CurationResult(
        output_dir=config.output_dir.resolve(),
        manifest_path=manifest_path,
        report_path=report_path,
        ref_audio_path=ref_audio_path,
        selected_count=len(selected),
        total_duration_sec=total_duration_sec,
        skip_counts=skip_counts,
        clips=tuple(records),
    )
