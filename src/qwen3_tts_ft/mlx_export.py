"""Apple Silicon MLX conversion, checkpoint verification, and voice-cli smoke helpers."""

from __future__ import annotations

import json
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import soundfile

from qwen3_tts_ft.config import SPEAKER_NAME_RE, SUPPORTED_MLX_BITS
from qwen3_tts_ft.runner import CommandExecutionError, CommandRunner, SubprocessRunner

ExportBits = Literal[4, 6, 8, "bf16", "none"]
SUPPORTED_EXPORT_BITS: frozenset[ExportBits] = frozenset({4, 6, 8, "bf16", "none"})
DEFAULT_SMOKE_TEXT = "Hello, this is a voice export verification sample."
DEFAULT_SMOKE_PREFIX = "smoke_verify"
EXPORT_REPORT_FILENAME = "export_report.json"


class MlxExportError(RuntimeError):
    """Raised when MLX export preflight, artifact verification, or smoke checks fail."""


@dataclass(frozen=True)
class MlxExportReport:
    """Verified metadata and artifacts emitted by an export-mlx run."""

    checkpoint_dir: Path
    output_dir: Path
    speaker_name: str
    bits: ExportBits
    quantized: bool
    dtype: str | None
    speaker_verified: bool
    speaker_id: int | None
    speaker_mapping: dict[str, int] | None
    config_path: Path
    safetensors_files: tuple[Path, ...]
    smoke_skipped: bool
    smoke_wav_path: Path | None
    smoke_wav_sample_rate: int | None
    smoke_wav_duration_seconds: float | None
    convert_command: tuple[str, ...]
    smoke_command: tuple[str, ...] | None
    voice_cli_command: str
    report_path: Path

    def to_dict(self) -> dict[str, object]:
        """Serialize the report into JSON-compatible primitives."""
        return {
            "checkpoint_dir": str(self.checkpoint_dir),
            "output_dir": str(self.output_dir),
            "speaker_name": self.speaker_name,
            "bits": self.bits,
            "quantized": self.quantized,
            "dtype": self.dtype,
            "speaker_verified": self.speaker_verified,
            "speaker_id": self.speaker_id,
            "speaker_mapping": (
                dict(self.speaker_mapping) if self.speaker_mapping is not None else None
            ),
            "config_path": str(self.config_path),
            "safetensors_files": [str(path) for path in self.safetensors_files],
            "smoke_skipped": self.smoke_skipped,
            "smoke_wav_path": (
                str(self.smoke_wav_path) if self.smoke_wav_path is not None else None
            ),
            "smoke_wav_sample_rate": self.smoke_wav_sample_rate,
            "smoke_wav_duration_seconds": self.smoke_wav_duration_seconds,
            "convert_command": list(self.convert_command),
            "smoke_command": (list(self.smoke_command) if self.smoke_command is not None else None),
            "voice_cli_command": self.voice_cli_command,
            "report_path": str(self.report_path),
        }


def parse_export_bits(raw: str | int) -> ExportBits:
    """Parse a CLI or caller bit-width specification into a validated ExportBits value."""
    if isinstance(raw, bool):
        raise MlxExportError(f"bits must be 4, 6, 8, 'bf16', or 'none', got {raw!r}")
    if isinstance(raw, int):
        return _validate_export_bits(raw)
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned in {"bf16", "none"}:
            return cleaned  # type: ignore[return-value]
        if cleaned in {"4", "6", "8"}:
            return int(cleaned)  # type: ignore[return-value]
        raise MlxExportError(
            f"Unsupported --bits value {raw!r}; expected 4, 6, 8, 'bf16', or 'none'"
        )
    raise MlxExportError(f"bits must be 4, 6, 8, 'bf16', or 'none', got {type(raw).__name__}")


def _validate_export_bits(bits: object) -> ExportBits:
    if isinstance(bits, bool):
        raise MlxExportError(f"bits must be 4, 6, 8, 'bf16', or 'none', got {bits!r}")
    if isinstance(bits, int):
        if bits in SUPPORTED_MLX_BITS:
            return bits  # type: ignore[return-value]
        raise MlxExportError(
            f"Unsupported integer bits {bits}; expected one of {sorted(SUPPORTED_MLX_BITS)}"
        )
    if isinstance(bits, str) and bits in {"bf16", "none"}:
        return bits  # type: ignore[return-value]
    raise MlxExportError(f"bits must be 4, 6, 8, 'bf16', or 'none', got {bits!r}")


def _validate_speaker_name(speaker_name: object) -> str:
    if not isinstance(speaker_name, str) or not SPEAKER_NAME_RE.fullmatch(speaker_name):
        raise MlxExportError(
            "speaker_name must be 1-64 characters matching [A-Za-z0-9][A-Za-z0-9_-]*"
        )
    return speaker_name


def _validate_path_arg(value: object, label: str) -> Path:
    if isinstance(value, (bytes, bytearray)):
        raise MlxExportError(f"{label} must be a path string or PathLike, not bytes")
    try:
        raw = os.fspath(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise MlxExportError(f"{label} must be a path string or PathLike: {exc}") from exc
    if not isinstance(raw, str) or not raw.strip():
        raise MlxExportError(f"{label} must be a non-empty path")
    if "\x00" in raw:
        raise MlxExportError(f"{label} must not contain NUL bytes")
    return Path(raw)


def _validate_python_executable(python_executable: str | os.PathLike[str] | None) -> str:
    if python_executable is None:
        return sys.executable
    if isinstance(python_executable, (bytes, bytearray)):
        raise MlxExportError("python_executable must be a string or PathLike, not bytes")
    try:
        raw = os.fspath(python_executable)
    except TypeError as exc:
        raise MlxExportError(f"python_executable must be a string or PathLike: {exc}") from exc
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        raise MlxExportError(
            "python_executable must be a non-empty string without outer whitespace"
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise MlxExportError("python_executable must not contain control characters")
    return raw


def _validate_smoke_options(smoke_text: object, smoke_prefix: object) -> tuple[str, str]:
    if not isinstance(smoke_text, str) or not smoke_text.strip():
        raise MlxExportError(
            "smoke_text must be a non-empty string when smoke synthesis is enabled"
        )
    if "\x00" in smoke_text:
        raise MlxExportError("smoke_text must not contain NUL bytes")

    if (
        not isinstance(smoke_prefix, str)
        or not smoke_prefix
        or smoke_prefix != smoke_prefix.strip()
    ):
        raise MlxExportError("smoke_prefix must be a non-empty string without outer whitespace")
    if smoke_prefix in {".", ".."} or "/" in smoke_prefix or "\\" in smoke_prefix:
        raise MlxExportError("smoke_prefix must be a filename prefix without path separators")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in smoke_prefix):
        raise MlxExportError("smoke_prefix must not contain control characters")
    if any(ch in "*?[]" for ch in smoke_prefix):
        raise MlxExportError("smoke_prefix must not contain glob metacharacters (*, ?, [, ])")
    return smoke_text, smoke_prefix


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise MlxExportError(f"{label} config.json not found at {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise MlxExportError(f"Failed to read {label} config.json at {path}: {exc}") from exc
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise MlxExportError(f"Malformed JSON in {label} config.json at {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MlxExportError(
            f"{label} config.json at {path} must be a JSON object, got {type(parsed).__name__}"
        )
    return parsed


def _inspect_speaker_metadata(
    config_data: dict[str, Any],
    speaker_name: str,
    label: str,
) -> tuple[bool, int | None, dict[str, int] | None]:
    talker_config = config_data.get("talker_config")
    if talker_config is None:
        return False, None, None
    if not isinstance(talker_config, dict):
        raise MlxExportError(
            f"{label} config.json talker_config must be a JSON object, "
            f"got {type(talker_config).__name__}"
        )

    spk_id = talker_config.get("spk_id")
    if spk_id is None:
        return False, None, None
    if not isinstance(spk_id, dict):
        raise MlxExportError(
            f"{label} config.json talker_config.spk_id must be a JSON object, "
            f"got {type(spk_id).__name__}"
        )

    validated_mapping: dict[str, int] = {}
    for key, value in spk_id.items():
        if not isinstance(key, str) or not key:
            raise MlxExportError(
                f"{label} config.json talker_config.spk_id keys must be non-empty strings"
            )
        if isinstance(value, bool) or not isinstance(value, int):
            raise MlxExportError(
                f"{label} config.json talker_config.spk_id[{key!r}] must be an integer ID, "
                f"got {type(value).__name__}"
            )
        validated_mapping[key] = value

    if speaker_name not in validated_mapping:
        available = ", ".join(sorted(validated_mapping)) or "<empty>"
        raise MlxExportError(
            f"{label} config.json talker_config.spk_id is missing speaker {speaker_name!r} "
            f"(found: {available})"
        )

    return True, validated_mapping[speaker_name], validated_mapping


def _validate_wav_file(wav_path: Path) -> tuple[int, float]:
    if not wav_path.is_file():
        raise MlxExportError(f"Smoke WAV file does not exist: {wav_path}")
    try:
        size_bytes = wav_path.stat().st_size
    except OSError as exc:
        raise MlxExportError(f"Failed to stat smoke WAV file {wav_path}: {exc}") from exc
    if size_bytes <= 0:
        raise MlxExportError(f"Smoke WAV file is empty: {wav_path}")

    try:
        with soundfile.SoundFile(wav_path, mode="r") as sf_obj:
            if sf_obj.format != "WAV":
                raise MlxExportError(
                    f"Smoke audio file {wav_path} has format {sf_obj.format!r}, expected 'WAV'"
                )
            if sf_obj.samplerate <= 0 or sf_obj.channels <= 0 or sf_obj.frames <= 0:
                raise MlxExportError(
                    f"Smoke WAV file {wav_path} has invalid audio stream metadata "
                    f"(samplerate={sf_obj.samplerate}, channels={sf_obj.channels}, "
                    f"frames={sf_obj.frames})"
                )
            samples = sf_obj.read(dtype="float32")
            if samples.size == 0:
                raise MlxExportError(f"Smoke WAV file {wav_path} contains zero readable samples")
            sample_rate = int(sf_obj.samplerate)
            duration = float(sf_obj.frames / sf_obj.samplerate)
    except MlxExportError:
        raise
    except (OSError, RuntimeError, soundfile.LibsndfileError) as exc:
        raise MlxExportError(f"Unreadable smoke WAV file {wav_path}: {exc}") from exc

    return sample_rate, duration


def build_voice_cli_command(output_dir: str | os.PathLike[str], speaker_name: str) -> str:
    """Format a ready-to-run voice-cli command for the exported MLX model."""
    output_path = _validate_path_arg(output_dir, "output_dir")
    validated_speaker = _validate_speaker_name(speaker_name)
    return shlex.join(
        [
            "voice-cli",
            "--tts-model",
            str(output_path),
            "--tts-voice",
            validated_speaker,
        ]
    )


def export_mlx(
    checkpoint_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    speaker_name: str,
    *,
    bits: ExportBits = 8,
    skip_smoke: bool = False,
    smoke_text: str = DEFAULT_SMOKE_TEXT,
    smoke_prefix: str = DEFAULT_SMOKE_PREFIX,
    python_executable: str | os.PathLike[str] | None = None,
    runner: CommandRunner | None = None,
) -> MlxExportReport:
    """Convert a fine-tuned checkpoint to MLX, verify artifacts, and optionally run a smoke WAV."""
    validated_speaker = _validate_speaker_name(speaker_name)
    validated_bits = _validate_export_bits(bits)
    py = _validate_python_executable(python_executable)

    validated_smoke_text = ""
    validated_smoke_prefix = ""
    if not skip_smoke:
        validated_smoke_text, validated_smoke_prefix = _validate_smoke_options(
            smoke_text, smoke_prefix
        )

    checkpoint_path = _validate_path_arg(checkpoint_dir, "checkpoint_dir")
    output_path = _validate_path_arg(output_dir, "output_dir")

    if not checkpoint_path.is_dir():
        raise MlxExportError(f"Checkpoint directory does not exist: {checkpoint_path}")
    if output_path.resolve() == checkpoint_path.resolve():
        raise MlxExportError(
            f"output_dir ({output_path}) must not resolve to checkpoint_dir ({checkpoint_path})"
        )
    if output_path.exists() and not output_path.is_dir():
        raise MlxExportError(f"output_dir exists and is not a directory: {output_path}")

    source_config = _load_json_object(checkpoint_path / "config.json", "checkpoint")
    src_verified, src_speaker_id, _src_mapping = _inspect_speaker_metadata(
        source_config, validated_speaker, "checkpoint"
    )

    convert_cmd_list = [
        py,
        "-m",
        "mlx_audio.convert",
        "--hf-path",
        str(checkpoint_path),
        "--mlx-path",
        str(output_path),
    ]
    if isinstance(validated_bits, int):
        convert_cmd_list.extend(["--quantize", "--q-bits", str(validated_bits)])
        quantized = True
        dtype: str | None = None
    elif validated_bits == "bf16":
        convert_cmd_list.extend(["--dtype", "bfloat16"])
        quantized = False
        dtype = "bfloat16"
    else:
        quantized = False
        dtype = None

    convert_cmd = tuple(convert_cmd_list)

    # Create only parent directories so mlx_audio.convert does not reject an existing --mlx-path.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    active_runner = runner if runner is not None else SubprocessRunner()
    convert_result = active_runner.run(convert_cmd, check=True)
    if convert_result.returncode != 0:
        raise CommandExecutionError(convert_result)

    if not output_path.is_dir():
        raise MlxExportError(f"MLX conversion did not produce output directory: {output_path}")

    exported_config_path = output_path / "config.json"
    exported_config = _load_json_object(exported_config_path, "exported")
    exp_verified, exp_speaker_id, exp_mapping = _inspect_speaker_metadata(
        exported_config, validated_speaker, "exported"
    )

    if src_verified:
        if not exp_verified or exp_speaker_id != src_speaker_id:
            raise MlxExportError(
                f"Exported config.json did not preserve speaker {validated_speaker!r} "
                f"ID {src_speaker_id!r}"
            )
        final_verified = True
        final_speaker_id = src_speaker_id
        final_mapping = exp_mapping
    else:
        final_verified = exp_verified
        final_speaker_id = exp_speaker_id
        final_mapping = exp_mapping

    safetensors_files = tuple(
        sorted(path for path in output_path.glob("*.safetensors") if path.is_file())
    )
    if not safetensors_files:
        raise MlxExportError(f"No *.safetensors weight files produced in {output_path}")
    for weight_path in safetensors_files:
        try:
            weight_size = weight_path.stat().st_size
        except OSError as exc:
            raise MlxExportError(f"Failed to stat weight file {weight_path}: {exc}") from exc
        if weight_size <= 0:
            raise MlxExportError(f"Exported weight file is empty: {weight_path}")

    smoke_cmd: tuple[str, ...] | None = None
    smoke_wav_path: Path | None = None
    smoke_wav_sample_rate: int | None = None
    smoke_wav_duration: float | None = None

    if not skip_smoke:
        smoke_cmd = (
            py,
            "-m",
            "mlx_audio.tts.generate",
            "--model",
            str(output_path),
            "--text",
            validated_smoke_text,
            "--voice",
            validated_speaker,
            "--output_path",
            str(output_path),
            "--file_prefix",
            validated_smoke_prefix,
            "--audio_format",
            "wav",
        )
        smoke_result = active_runner.run(smoke_cmd, check=True)
        if smoke_result.returncode != 0:
            raise CommandExecutionError(smoke_result)

        wav_candidates = sorted(
            path for path in output_path.glob(f"{validated_smoke_prefix}*.wav") if path.is_file()
        )
        if not wav_candidates:
            raise MlxExportError(
                f"Smoke generation produced no WAV file matching {validated_smoke_prefix}*.wav "
                f"in {output_path}"
            )
        validated_wavs = [(_wav, *_validate_wav_file(_wav)) for _wav in wav_candidates]
        smoke_wav_path, smoke_wav_sample_rate, smoke_wav_duration = validated_wavs[0]

    voice_cli_command = build_voice_cli_command(output_path, validated_speaker)
    report_path = output_path / EXPORT_REPORT_FILENAME
    report = MlxExportReport(
        checkpoint_dir=checkpoint_path,
        output_dir=output_path,
        speaker_name=validated_speaker,
        bits=validated_bits,
        quantized=quantized,
        dtype=dtype,
        speaker_verified=final_verified,
        speaker_id=final_speaker_id,
        speaker_mapping=final_mapping,
        config_path=exported_config_path,
        safetensors_files=safetensors_files,
        smoke_skipped=bool(skip_smoke),
        smoke_wav_path=smoke_wav_path,
        smoke_wav_sample_rate=smoke_wav_sample_rate,
        smoke_wav_duration_seconds=smoke_wav_duration,
        convert_command=convert_cmd,
        smoke_command=smoke_cmd,
        voice_cli_command=voice_cli_command,
        report_path=report_path,
    )
    report_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
