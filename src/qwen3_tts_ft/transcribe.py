"""Offline Apple Silicon MLX transcription wrapper for batch and single-file ASR."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from qwen3_tts_ft.runner import CommandExecutionError, CommandRunner, SubprocessRunner

TRANSCRIBE_WORKER_PATH = Path(__file__).resolve().with_name("transcribe_worker.py")
DEFAULT_TRANSCRIBE_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_TRANSCRIBE_ENGINE = "auto"
DEFAULT_TRANSCRIBE_LANGUAGE = "en"
SUPPORTED_TRANSCRIBE_ENGINES: frozenset[str] = frozenset({"auto", "mlx-audio", "mlx-whisper"})
TRANSCRIBE_AUDIO_SUFFIXES: frozenset[str] = frozenset({".wav", ".flac"})


class TranscribeError(RuntimeError):
    """Raised when offline MLX transcription fails validation or worker execution."""


def _validate_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TranscribeError(f"{name} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise TranscribeError(f"{name} must not contain control characters")
    return value.strip()


def _validate_python_str(value: str | os.PathLike[str], name: str) -> str:
    if isinstance(value, (bytes, bytearray)):
        raise TranscribeError(f"{name} must be a string or PathLike, not bytes")
    try:
        raw = os.fspath(value)
    except TypeError as exc:
        raise TranscribeError(f"{name} must be a string or PathLike: {exc}") from exc
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        raise TranscribeError(f"{name} must be a non-empty string without outer whitespace")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise TranscribeError(f"{name} must not contain control characters")
    return raw


@dataclass(frozen=True)
class TranscribeConfig:
    """Validated configuration for batch directory or single-file MLX transcription."""

    input_dir: Path | None = None
    audio: Path | None = None
    model: str = DEFAULT_TRANSCRIBE_MODEL
    engine: str = DEFAULT_TRANSCRIBE_ENGINE
    language: str = DEFAULT_TRANSCRIBE_LANGUAGE
    prompt: str | None = None
    overwrite: bool = False
    python_executable: str | None = None
    mlx_venv: Path | None = None

    def __post_init__(self) -> None:
        if self.input_dir is not None:
            object.__setattr__(self, "input_dir", Path(self.input_dir))
        if self.audio is not None:
            object.__setattr__(self, "audio", Path(self.audio))
        if self.mlx_venv is not None:
            object.__setattr__(self, "mlx_venv", Path(self.mlx_venv))

        if (self.input_dir is None) == (self.audio is None):
            raise TranscribeError("Exactly one of input_dir or audio must be specified")

        engine_clean = _validate_non_empty_str(self.engine, "engine").lower()
        if engine_clean not in SUPPORTED_TRANSCRIBE_ENGINES:
            raise TranscribeError(
                f"engine must be one of {sorted(SUPPORTED_TRANSCRIBE_ENGINES)}, got {self.engine!r}"
            )
        object.__setattr__(self, "engine", engine_clean)
        object.__setattr__(self, "model", _validate_non_empty_str(self.model, "model"))
        object.__setattr__(self, "language", _validate_non_empty_str(self.language, "language"))

        if self.prompt is not None:
            cleaned_prompt = self.prompt.strip()
            object.__setattr__(self, "prompt", cleaned_prompt or None)

        if self.python_executable is not None:
            object.__setattr__(
                self,
                "python_executable",
                _validate_python_str(self.python_executable, "python_executable"),
            )


@dataclass(frozen=True)
class TranscribeFileRecord:
    """Per-file record returned by batch or single-file MLX transcription."""

    audio_path: Path
    transcript_path: Path | None
    transcript: str
    skipped_existing: bool


@dataclass(frozen=True)
class TranscribeResult:
    """Aggregated summary returned by MLX transcription operations."""

    mode: str
    engine: str | None
    model: str
    language: str
    transcribed_count: int
    skipped_count: int
    empty_count: int
    records: tuple[TranscribeFileRecord, ...]


def resolve_mlx_python(
    python_executable: str | os.PathLike[str] | None = None,
    mlx_venv: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve the MLX worker Python executable from explicit flag, venv, MLX_VENV, or sys."""
    if python_executable is not None:
        return _validate_python_str(python_executable, "python_executable")

    if mlx_venv is not None:
        venv_raw = _validate_python_str(mlx_venv, "mlx_venv")
        return str(Path(venv_raw) / "bin" / "python")

    env_map = os.environ if environ is None else environ
    mlx_env = env_map.get("MLX_VENV", "").strip()
    if mlx_env:
        return str(Path(mlx_env) / "bin" / "python")

    return sys.executable


def _read_nonempty_sidecar(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return text or None


def _run_transcribe_worker(
    worker_args: list[str],
    *,
    expected_keys: list[str],
    python_executable: str | os.PathLike[str] | None,
    mlx_venv: str | os.PathLike[str] | None,
    runner: CommandRunner | None,
) -> tuple[str | None, dict[str, str]]:
    if not TRANSCRIBE_WORKER_PATH.is_file():
        raise TranscribeError(f"Transcribe worker not found: {TRANSCRIBE_WORKER_PATH}")

    py_exec = resolve_mlx_python(python_executable, mlx_venv)
    active_runner: CommandRunner = runner if runner is not None else SubprocessRunner()
    argv = [py_exec, str(TRANSCRIBE_WORKER_PATH), *worker_args]

    try:
        result = active_runner.run(argv, check=True)
    except (CommandExecutionError, FileNotFoundError, OSError) as exc:
        raise TranscribeError(f"MLX transcribe worker failed: {exc}") from exc

    if result.returncode != 0:
        raise TranscribeError(
            f"MLX transcribe worker exited with code {result.returncode}: {result.stderr.strip()}"
        )

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise TranscribeError(f"MLX transcribe worker produced malformed JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise TranscribeError("MLX transcribe worker JSON output must be an object")

    raw_transcripts = payload.get("transcripts")
    if not isinstance(raw_transcripts, dict):
        raise TranscribeError("MLX transcribe worker JSON missing 'transcripts' object")

    resolved_engine = payload.get("engine")
    engine_str = str(resolved_engine) if isinstance(resolved_engine, str) else None

    transcripts: dict[str, str] = {}
    for key in expected_keys:
        if key not in raw_transcripts:
            raise TranscribeError(f"MLX transcribe worker output missing transcript for {key}")
        value = raw_transcripts[key]
        if not isinstance(value, str):
            raise TranscribeError(
                f"MLX worker transcript for {key} must be str, got {type(value).__name__}"
            )
        transcripts[key] = value.strip()

    return engine_str, transcripts


def transcribe_directory(
    input_dir: str | os.PathLike[str],
    *,
    model: str = DEFAULT_TRANSCRIBE_MODEL,
    engine: str = DEFAULT_TRANSCRIBE_ENGINE,
    language: str = DEFAULT_TRANSCRIBE_LANGUAGE,
    prompt: str | None = None,
    overwrite: bool = False,
    python_executable: str | os.PathLike[str] | None = None,
    mlx_venv: str | os.PathLike[str] | None = None,
    runner: CommandRunner | None = None,
) -> TranscribeResult:
    """Batch-transcribe .wav/.flac files in input_dir into sibling .txt sidecars in one load."""
    root = Path(input_dir)
    if not root.is_dir():
        raise TranscribeError(f"Input directory does not exist: {root}")

    validated = TranscribeConfig(
        input_dir=root,
        model=model,
        engine=engine,
        language=language,
        prompt=prompt,
        overwrite=overwrite,
        python_executable=(
            _validate_python_str(python_executable, "python_executable")
            if python_executable is not None
            else None
        ),
        mlx_venv=Path(mlx_venv) if mlx_venv is not None else None,
    )

    audio_files = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in TRANSCRIBE_AUDIO_SUFFIXES
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )

    records_by_path: dict[Path, TranscribeFileRecord] = {}
    queued: list[Path] = []
    skipped_count = 0

    for audio_path in audio_files:
        txt_path = audio_path.with_suffix(".txt")
        if not validated.overwrite:
            existing = _read_nonempty_sidecar(txt_path)
            if existing is not None:
                skipped_count += 1
                records_by_path[audio_path] = TranscribeFileRecord(
                    audio_path=audio_path,
                    transcript_path=txt_path,
                    transcript=existing,
                    skipped_existing=True,
                )
                continue
        queued.append(audio_path)

    if not queued:
        ordered_records = tuple(records_by_path[path] for path in audio_files)
        return TranscribeResult(
            mode="batch",
            engine=None,
            model=validated.model,
            language=validated.language,
            transcribed_count=0,
            skipped_count=skipped_count,
            empty_count=0,
            records=ordered_records,
        )

    queued_strs = [str(path) for path in queued]
    with tempfile.TemporaryDirectory(prefix="qwen3_tts_ft_transcribe_") as tmp_dir_str:
        files_json = Path(tmp_dir_str) / "files.json"
        files_json.write_text(json.dumps({"files": queued_strs}), encoding="utf-8")

        worker_args = [
            "--files-json",
            str(files_json),
            "--model",
            validated.model,
            "--engine",
            validated.engine,
            "--language",
            validated.language,
        ]
        if validated.prompt is not None:
            worker_args.extend(["--prompt", validated.prompt])

        resolved_engine, transcripts = _run_transcribe_worker(
            worker_args,
            expected_keys=queued_strs,
            python_executable=validated.python_executable,
            mlx_venv=validated.mlx_venv,
            runner=runner,
        )

    transcribed_count = 0
    empty_count = 0
    for audio_path, key_str in zip(queued, queued_strs, strict=True):
        text = transcripts[key_str]
        txt_path = audio_path.with_suffix(".txt")
        if text:
            txt_path.write_text(f"{text}\n", encoding="utf-8")
            transcribed_count += 1
            records_by_path[audio_path] = TranscribeFileRecord(
                audio_path=audio_path,
                transcript_path=txt_path,
                transcript=text,
                skipped_existing=False,
            )
        else:
            empty_count += 1
            records_by_path[audio_path] = TranscribeFileRecord(
                audio_path=audio_path,
                transcript_path=None,
                transcript="",
                skipped_existing=False,
            )

    ordered_records = tuple(records_by_path[path] for path in audio_files)
    return TranscribeResult(
        mode="batch",
        engine=resolved_engine,
        model=validated.model,
        language=validated.language,
        transcribed_count=transcribed_count,
        skipped_count=skipped_count,
        empty_count=empty_count,
        records=ordered_records,
    )


def transcribe_file(
    audio_path: str | os.PathLike[str],
    *,
    model: str = DEFAULT_TRANSCRIBE_MODEL,
    engine: str = DEFAULT_TRANSCRIBE_ENGINE,
    language: str = DEFAULT_TRANSCRIBE_LANGUAGE,
    prompt: str | None = None,
    python_executable: str | os.PathLike[str] | None = None,
    mlx_venv: str | os.PathLike[str] | None = None,
    runner: CommandRunner | None = None,
) -> str:
    """Transcribe a single audio file via MLX and return the stripped transcript string."""
    target = Path(audio_path)
    if not target.is_file():
        raise TranscribeError(f"Audio file does not exist: {target}")

    validated = TranscribeConfig(
        audio=target,
        model=model,
        engine=engine,
        language=language,
        prompt=prompt,
        python_executable=(
            _validate_python_str(python_executable, "python_executable")
            if python_executable is not None
            else None
        ),
        mlx_venv=Path(mlx_venv) if mlx_venv is not None else None,
    )

    audio_str = str(target)
    worker_args = [
        "--audio",
        audio_str,
        "--model",
        validated.model,
        "--engine",
        validated.engine,
        "--language",
        validated.language,
    ]
    if validated.prompt is not None:
        worker_args.extend(["--prompt", validated.prompt])

    _resolved_engine, transcripts = _run_transcribe_worker(
        worker_args,
        expected_keys=[audio_str],
        python_executable=validated.python_executable,
        mlx_venv=validated.mlx_venv,
        runner=runner,
    )
    return transcripts[audio_str]


def transcribe_audio(
    config: TranscribeConfig,
    *,
    runner: CommandRunner | None = None,
) -> TranscribeResult:
    """Execute batch or single-file MLX transcription according to config."""
    if config.input_dir is not None:
        return transcribe_directory(
            config.input_dir,
            model=config.model,
            engine=config.engine,
            language=config.language,
            prompt=config.prompt,
            overwrite=config.overwrite,
            python_executable=config.python_executable,
            mlx_venv=config.mlx_venv,
            runner=runner,
        )
    assert config.audio is not None
    transcript = transcribe_file(
        config.audio,
        model=config.model,
        engine=config.engine,
        language=config.language,
        prompt=config.prompt,
        python_executable=config.python_executable,
        mlx_venv=config.mlx_venv,
        runner=runner,
    )
    return TranscribeResult(
        mode="single",
        engine=config.engine,
        model=config.model,
        language=config.language,
        transcribed_count=1 if transcript else 0,
        skipped_count=0,
        empty_count=0 if transcript else 1,
        records=(
            TranscribeFileRecord(
                audio_path=config.audio,
                transcript_path=None,
                transcript=transcript,
                skipped_existing=False,
            ),
        ),
    )
