"""Guided native 24/48 kHz prompt recorder with live acoustic quality feedback."""

from __future__ import annotations

import importlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from qwen3_tts_ft.audio import (
    AudioError,
    AudioQualityMetrics,
    analyze_audio,
    compute_cleanliness_score,
    resample_audio_to_wav,
    write_pcm16_wav,
)
from qwen3_tts_ft.config import SUPPORTED_SAMPLE_RATES
from qwen3_tts_ft.runner import CommandExecutionError, CommandRunner, SubprocessRunner

DEFAULT_PROMPTS: tuple[str, ...] = (
    "The morning train arrived right on schedule while mist drifted across the quiet valley.",
    "Please measure four hundred twenty milliliters of cold water before stirring the mixture.",
    "Every Tuesday evening, the small neighborhood bakery switches on its warm amber lanterns.",
    "Could you confirm whether the package reached the front desk before half past three?",
    "Sharp gusts rattled the wooden shutters as dark clouds gathered above the northern ridge.",
    "Bright copper kettles lined the shelves beside jars of dried rosemary and sea salt.",
    "Whenever the projector hums loudly, step back a few inches from the microphone.",
    "Seventy-six volunteers planted oak and maple saplings along the winding riverbank.",
    "Although the instructions looked simple at first, the final calibration took twenty minutes.",
    "Freshly brewed coffee filled the kitchen with a rich aroma before sunrise.",
    "Did you hear the cello solo echo softly across the empty stone courtyard?",
    "Keep your posture relaxed, breathe steadily, and speak each phrase at a natural pace.",
    "Three narrow bridges cross the canal between the old library and the botanical garden.",
    "By late October, crisp golden leaves covered almost every bench in the park.",
    "Verify that all sensor cables are seated firmly before powering on the recording deck.",
    "Laughing children chased paper gliders across the freshly mowed lawn until dusk.",
    "Zero clipped peaks and a low room noise floor make synthetic voices sound remarkably clear.",
    "She carefully folded the handwritten letter and placed it inside a plain linen envelope.",
    (
        "After checking the barometer twice, the captain delayed departure until calm weather "
        "returned."
    ),
    "Thank you for reading these balanced sentences clearly from start to finish.",
)


class RecordError(RuntimeError):
    """Raised when prompt loading or audio recording fails."""


class CaptureBackendUnavailableError(RecordError):
    """Raised when no audio capture backend (sounddevice, sox/rec, or ffmpeg) is available."""


@runtime_checkable
class CaptureBackend(Protocol):
    """Protocol for capturing raw audio into a WAV file."""

    def capture(
        self,
        output_path: Path,
        *,
        sample_rate: int,
        duration_sec: float | None = None,
    ) -> Path:
        """Capture audio into output_path and return the written Path."""


class DefaultCaptureBackend:
    """Capture backend trying lazy sounddevice first, then rec/sox/ffmpeg via CommandRunner."""

    def __init__(
        self,
        runner: CommandRunner | None = None,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        import_sounddevice_fn: Callable[[], Any] | None = None,
        default_duration_sec: float = 8.0,
        platform: str | None = None,
    ) -> None:
        self._runner: CommandRunner = runner if runner is not None else SubprocessRunner()
        self._which = which_fn if which_fn is not None else shutil.which
        self._import_sd = import_sounddevice_fn
        self._default_duration_sec = float(default_duration_sec)
        self._platform = platform if platform is not None else sys.platform

    def _try_sounddevice(
        self,
        output_path: Path,
        *,
        sample_rate: int,
        duration_sec: float,
    ) -> bool:
        try:
            sd = (
                self._import_sd()
                if self._import_sd is not None
                else importlib.import_module("sounddevice")
            )
        except (ImportError, OSError):
            return False

        if sd is None:
            return False

        frames = max(1, round(duration_sec * sample_rate))
        try:
            recording = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
            sd.wait()
            write_pcm16_wav(output_path, recording, sample_rate)
        except (OSError, RuntimeError, ValueError, AudioError) as exc:
            raise RecordError(f"sounddevice capture failed: {exc}") from exc
        return True

    def _ffmpeg_input_args(self) -> list[str]:
        if self._platform.startswith("darwin"):
            return ["-f", "avfoundation", "-i", ":0"]
        if self._platform.startswith("win"):
            return ["-f", "dshow", "-i", "audio=default"]
        return ["-f", "alsa", "-i", "default"]

    def capture(
        self,
        output_path: Path,
        *,
        sample_rate: int,
        duration_sec: float | None = None,
    ) -> Path:
        if isinstance(sample_rate, bool) or sample_rate not in SUPPORTED_SAMPLE_RATES:
            supported = ", ".join(str(r) for r in sorted(SUPPORTED_SAMPLE_RATES))
            raise RecordError(f"sample_rate must be one of {{{supported}}}, got {sample_rate}")

        dur = float(duration_sec if duration_sec is not None else self._default_duration_sec)
        if not math.isfinite(dur) or dur <= 0.0:
            raise RecordError(f"duration_sec must be positive and finite, got {dur!r}")

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        if self._try_sounddevice(target, sample_rate=sample_rate, duration_sec=dur):
            return target

        commands: list[tuple[str, list[str]]] = [
            (
                "rec",
                [
                    "rec",
                    "-q",
                    "-r",
                    str(sample_rate),
                    "-c",
                    "1",
                    "-b",
                    "16",
                    os.fspath(target),
                    "trim",
                    "0",
                    f"{dur:.3f}",
                ],
            ),
            (
                "sox",
                [
                    "sox",
                    "-d",
                    "-q",
                    "-r",
                    str(sample_rate),
                    "-c",
                    "1",
                    "-b",
                    "16",
                    os.fspath(target),
                    "trim",
                    "0",
                    f"{dur:.3f}",
                ],
            ),
            (
                "ffmpeg",
                [
                    "ffmpeg",
                    "-y",
                    *self._ffmpeg_input_args(),
                    "-t",
                    f"{dur:.3f}",
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    os.fspath(target),
                ],
            ),
        ]

        available_cmd: list[str] | None = None
        for tool_name, argv in commands:
            if self._which(tool_name) is not None:
                available_cmd = argv
                break

        if available_cmd is None:
            raise CaptureBackendUnavailableError(
                "No audio capture backend is available. Install sounddevice (PortAudio), "
                "sox (rec), or ffmpeg on PATH."
            )

        try:
            self._runner.run(available_cmd, check=True)
        except (CommandExecutionError, FileNotFoundError, OSError) as exc:
            raise RecordError(f"Audio capture command failed: {exc}") from exc

        if not target.is_file() or target.stat().st_size == 0:
            raise RecordError(f"Capture backend did not produce a non-empty WAV file at {target}")
        return target


@dataclass(frozen=True)
class RecordConfig:
    """Configuration for a guided native 24/48 kHz recording session."""

    output_dir: Path
    speaker_name: str = "custom_speaker"
    sample_rate: int = 24000
    prompts_path: Path | None = None
    duration_sec: float = 8.0
    min_snr_db: float = 18.0
    max_clipping_ratio: float = 0.001
    min_peak_dbfs: float = -30.0
    max_peak_dbfs: float = -0.5
    ref_min_duration_sec: float = 5.0
    ref_max_duration_sec: float = 8.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.prompts_path is not None:
            object.__setattr__(self, "prompts_path", Path(self.prompts_path))

        if isinstance(self.sample_rate, bool) or self.sample_rate not in SUPPORTED_SAMPLE_RATES:
            supported = ", ".join(str(r) for r in sorted(SUPPORTED_SAMPLE_RATES))
            raise RecordError(f"sample_rate must be one of {{{supported}}}, got {self.sample_rate}")
        if not math.isfinite(self.duration_sec) or self.duration_sec <= 0.0:
            raise RecordError(
                f"duration_sec must be positive and finite, got {self.duration_sec!r}"
            )
        if not math.isfinite(self.min_snr_db):
            raise RecordError(f"min_snr_db must be finite, got {self.min_snr_db!r}")
        if not math.isfinite(self.max_clipping_ratio) or not (
            0.0 <= self.max_clipping_ratio <= 1.0
        ):
            raise RecordError(
                f"max_clipping_ratio must be in [0, 1], got {self.max_clipping_ratio!r}"
            )
        if not math.isfinite(self.ref_min_duration_sec) or self.ref_min_duration_sec <= 0.0:
            raise RecordError(
                "ref_min_duration_sec must be positive and finite, "
                f"got {self.ref_min_duration_sec!r}"
            )
        if (
            not math.isfinite(self.ref_max_duration_sec)
            or self.ref_max_duration_sec < self.ref_min_duration_sec
        ):
            raise RecordError(
                f"ref_max_duration_sec ({self.ref_max_duration_sec}) must be >= "
                f"ref_min_duration_sec ({self.ref_min_duration_sec})"
            )


@dataclass(frozen=True)
class RecordedTake:
    """Metadata for a single accepted prompt recording."""

    prompt_index: int
    text: str
    audio_path: Path
    metrics: AudioQualityMetrics
    cleanliness_score: float


@dataclass(frozen=True)
class RecordingResult:
    """Summary returned at the end of a guided recording session."""

    output_dir: Path
    manifest_path: Path
    ref_audio_path: Path | None
    accepted_count: int
    skipped_count: int
    resumed_count: int
    total_duration_sec: float
    quit_early: bool
    takes: tuple[RecordedTake, ...]


def load_prompts(path: str | os.PathLike[str] | None = None) -> list[str]:
    """Load custom prompts from a text/JSONL file or return built-in starter prompts."""
    if path is None:
        return list(DEFAULT_PROMPTS)

    prompt_path = Path(path)
    if not prompt_path.is_file():
        raise RecordError(f"Prompt file not found: {prompt_path}")

    try:
        raw_lines = prompt_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise RecordError(f"Failed to read prompt file {prompt_path}: {exc}") from exc

    prompts: list[str] = []
    if prompt_path.suffix.lower() == ".jsonl":
        for line_num, raw_line in enumerate(raw_lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RecordError(
                    f"Malformed JSONL on line {line_num} of {prompt_path}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise RecordError(f"JSONL line {line_num} in {prompt_path} must be an object")
            text_val = row.get("text") or row.get("prompt")
            if not isinstance(text_val, str) or not text_val.strip():
                raise RecordError(
                    f"JSONL line {line_num} in {prompt_path} is missing non-empty 'text'/'prompt'"
                )
            prompts.append(" ".join(text_val.split()))
    else:
        for raw_line in raw_lines:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            prompts.append(" ".join(stripped.split()))

    if not prompts:
        raise RecordError(f"No prompts found in {prompt_path}")
    return prompts


def _load_existing_takes(manifest_path: Path) -> list[RecordedTake]:
    if not manifest_path.is_file():
        return []

    takes: list[RecordedTake] = []
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []

    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        audio_raw = row.get("audio")
        text_raw = row.get("text")
        if not isinstance(audio_raw, str) or not isinstance(text_raw, str):
            continue
        audio_path = Path(audio_raw)
        if not audio_path.is_file():
            continue
        try:
            metrics = analyze_audio(audio_path)
        except AudioError:
            continue
        takes.append(
            RecordedTake(
                prompt_index=idx,
                text=" ".join(text_raw.split()),
                audio_path=audio_path.resolve(),
                metrics=metrics,
                cleanliness_score=compute_cleanliness_score(metrics),
            )
        )
    return takes


def _select_ref_take(
    takes: Sequence[RecordedTake],
    *,
    ref_min_duration_sec: float,
    ref_max_duration_sec: float,
) -> RecordedTake | None:
    if not takes:
        return None
    in_window = [
        take
        for take in takes
        if ref_min_duration_sec <= take.metrics.duration_sec <= ref_max_duration_sec
    ]
    if in_window:
        return min(
            in_window,
            key=lambda take: (-take.cleanliness_score, take.prompt_index),
        )
    midpoint = 0.5 * (ref_min_duration_sec + ref_max_duration_sec)
    return min(
        takes,
        key=lambda take: (
            abs(take.metrics.duration_sec - midpoint),
            -take.cleanliness_score,
            take.prompt_index,
        ),
    )


def _write_outputs(
    output_dir: Path,
    takes: Sequence[RecordedTake],
    *,
    ref_min_duration_sec: float,
    ref_max_duration_sec: float,
) -> tuple[Path, Path | None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = (output_dir / "train_raw.jsonl").resolve()
    ref_dest = (output_dir / "ref.wav").resolve()

    ref_take = _select_ref_take(
        takes,
        ref_min_duration_sec=ref_min_duration_sec,
        ref_max_duration_sec=ref_max_duration_sec,
    )
    ref_audio_path: Path | None = None
    if ref_take is not None:
        if ref_take.audio_path.resolve() != ref_dest:
            shutil.copyfile(ref_take.audio_path, ref_dest)
        ref_audio_path = ref_dest

    ref_str = str(ref_audio_path) if ref_audio_path is not None else ""
    manifest_lines = [
        json.dumps(
            {
                "audio": str(take.audio_path.resolve()),
                "text": take.text,
                "ref_audio": ref_str,
            },
            ensure_ascii=False,
        )
        for take in takes
    ]
    manifest_path.write_text(
        ("\n".join(manifest_lines) + "\n") if manifest_lines else "",
        encoding="utf-8",
    )
    return manifest_path, ref_audio_path


def _next_available_take_path(takes_dir: Path, start_index: int) -> Path:
    idx = max(1, start_index)
    while True:
        candidate = takes_dir / f"prompt_{idx:04d}.wav"
        if not candidate.exists():
            return candidate
        idx += 1


def _format_quality_feedback(
    metrics: AudioQualityMetrics,
    config: RecordConfig,
) -> list[str]:
    lines = [
        (
            f"Metrics: duration={metrics.duration_sec:.2f}s | "
            f"peak={metrics.peak_dbfs:.1f} dBFS | "
            f"est_snr={metrics.estimated_snr_db:.1f} dB | "
            f"clipping={metrics.clipping_ratio * 100.0:.3f}%"
        )
    ]
    if (
        metrics.clipping_ratio > config.max_clipping_ratio
        or metrics.peak_dbfs >= config.max_peak_dbfs
    ):
        lines.append(
            f"WARNING: clipping risk detected (peak={metrics.peak_dbfs:.1f} dBFS, "
            f"clipping_ratio={metrics.clipping_ratio:.4f}); step back or lower input gain."
        )
    if metrics.estimated_snr_db < config.min_snr_db:
        lines.append(
            f"WARNING: low estimated SNR ({metrics.estimated_snr_db:.1f} dB < "
            f"{config.min_snr_db:.1f} dB); reduce room noise or move closer to mic."
        )
    if metrics.peak_dbfs < config.min_peak_dbfs:
        lines.append(
            f"WARNING: signal level is quiet (peak={metrics.peak_dbfs:.1f} dBFS < "
            f"{config.min_peak_dbfs:.1f} dBFS); increase mic gain."
        )
    return lines


def run_recording_session(
    config: RecordConfig,
    *,
    backend: CaptureBackend | None = None,
    prompts: Sequence[str] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> RecordingResult:
    """Run an interactive guided recording session writing train_raw.jsonl and ref.wav."""
    prompt_list = (
        [" ".join(p.split()) for p in prompts if p.strip()]
        if prompts is not None
        else load_prompts(config.prompts_path)
    )
    if not prompt_list:
        raise RecordError("Prompt list must not be empty")

    active_backend: CaptureBackend = (
        backend
        if backend is not None
        else DefaultCaptureBackend(default_duration_sec=config.duration_sec)
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    takes_dir = config.output_dir / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = (config.output_dir / "train_raw.jsonl").resolve()

    takes = _load_existing_takes(manifest_path)
    resumed_count = len(takes)
    completed_texts = {take.text for take in takes}
    skipped_count = 0
    quit_early = False

    if resumed_count > 0:
        output_fn(f"Resuming existing session with {resumed_count} completed take(s).")

    with tempfile.TemporaryDirectory(prefix="qwen3_tts_ft_record_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        capture_seq = 0

        for prompt_idx, prompt_text in enumerate(prompt_list, start=1):
            if prompt_text in completed_texts:
                continue

            while True:
                output_fn(f'\n[{prompt_idx}/{len(prompt_list)}] Read aloud:\n  "{prompt_text}"')
                capture_seq += 1
                raw_path = tmp_dir / f"raw_{capture_seq:04d}.wav"
                norm_path = tmp_dir / f"norm_{capture_seq:04d}.wav"

                captured = Path(
                    active_backend.capture(
                        raw_path,
                        sample_rate=config.sample_rate,
                        duration_sec=config.duration_sec,
                    )
                )
                try:
                    raw_metrics = analyze_audio(captured)
                    if raw_metrics.sample_rate != config.sample_rate or raw_metrics.channels != 1:
                        resample_audio_to_wav(
                            captured,
                            norm_path,
                            target_sample_rate=config.sample_rate,
                        )
                        metrics = analyze_audio(norm_path)
                        ready_path = norm_path
                    else:
                        metrics = raw_metrics
                        ready_path = captured
                except AudioError as exc:
                    raise RecordError(f"Captured audio validation failed: {exc}") from exc

                for line in _format_quality_feedback(metrics, config):
                    output_fn(line)

                while True:
                    try:
                        choice = input_fn("Action [a]ccept / [r]etake / [s]kip / [q]uit [a]: ")
                    except (EOFError, KeyboardInterrupt):
                        choice = "q"
                    normalized = choice.strip().lower()
                    if normalized in ("", "a", "accept"):
                        action = "accept"
                        break
                    if normalized in ("r", "retake"):
                        action = "retake"
                        break
                    if normalized in ("s", "skip"):
                        action = "skip"
                        break
                    if normalized in ("q", "quit"):
                        action = "quit"
                        break
                    output_fn("Unrecognized choice. Enter a, r, s, or q.")

                if action == "retake":
                    raw_path.unlink(missing_ok=True)
                    norm_path.unlink(missing_ok=True)
                    continue

                if action == "skip":
                    raw_path.unlink(missing_ok=True)
                    norm_path.unlink(missing_ok=True)
                    skipped_count += 1
                    break

                if action == "quit":
                    raw_path.unlink(missing_ok=True)
                    norm_path.unlink(missing_ok=True)
                    quit_early = True
                    break

                dest_path = _next_available_take_path(takes_dir, prompt_idx)
                shutil.copyfile(ready_path, dest_path)
                raw_path.unlink(missing_ok=True)
                norm_path.unlink(missing_ok=True)

                takes.append(
                    RecordedTake(
                        prompt_index=prompt_idx,
                        text=prompt_text,
                        audio_path=dest_path.resolve(),
                        metrics=metrics,
                        cleanliness_score=compute_cleanliness_score(metrics),
                    )
                )
                completed_texts.add(prompt_text)
                _write_outputs(
                    config.output_dir,
                    takes,
                    ref_min_duration_sec=config.ref_min_duration_sec,
                    ref_max_duration_sec=config.ref_max_duration_sec,
                )
                break

            if quit_early:
                break

    manifest_path, ref_audio_path = _write_outputs(
        config.output_dir,
        takes,
        ref_min_duration_sec=config.ref_min_duration_sec,
        ref_max_duration_sec=config.ref_max_duration_sec,
    )
    total_duration_sec = sum(take.metrics.duration_sec for take in takes)
    return RecordingResult(
        output_dir=config.output_dir.resolve(),
        manifest_path=manifest_path,
        ref_audio_path=ref_audio_path,
        accepted_count=len(takes),
        skipped_count=skipped_count,
        resumed_count=resumed_count,
        total_duration_sec=total_duration_sec,
        quit_early=quit_early,
        takes=tuple(takes),
    )
