"""Configuration schema, validation, and TOML I/O for qwen3-tts-fine-tune."""

from __future__ import annotations

import json
import math
import os
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_TOKENIZER_MODEL = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
DEFAULT_SAMPLE_RATE = 24000
SUPPORTED_SAMPLE_RATES: frozenset[int] = frozenset({24000, 48000})
SUPPORTED_MLX_BITS: frozenset[int] = frozenset({4, 6, 8})
SPEAKER_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


class ConfigError(ValueError):
    """Raised when a voice.toml configuration is malformed or fails validation."""


def _require_strict_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{field_name} must be an integer, got {type(value).__name__}")
    return value


def _require_model_id(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{field_name} must be a string, got {type(value).__name__}")
    if not value or value != value.strip():
        raise ConfigError(f"{field_name} must be a non-empty string without outer whitespace")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ConfigError(f"{field_name} must not contain control characters")
    return value


@dataclass(frozen=True)
class VoiceRunConfig:
    """Validated per-voice configuration backed by voice.toml."""

    speaker_name: str
    sample_rate: int = DEFAULT_SAMPLE_RATE
    base_model: str = DEFAULT_BASE_MODEL
    tokenizer_model: str = DEFAULT_TOKENIZER_MODEL
    learning_rate: float = 2e-6
    num_epochs: int = 10
    batch_size: int = 2
    grad_accum: int = 4
    mlx_bits: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.speaker_name, str) or not SPEAKER_NAME_RE.fullmatch(
            self.speaker_name
        ):
            raise ConfigError(
                "speaker_name must be 1-64 characters matching [A-Za-z0-9][A-Za-z0-9_-]*"
            )

        sample_rate = _require_strict_int(self.sample_rate, "sample_rate")
        if sample_rate not in SUPPORTED_SAMPLE_RATES:
            supported = ", ".join(str(rate) for rate in sorted(SUPPORTED_SAMPLE_RATES))
            raise ConfigError(f"sample_rate must be one of {{{supported}}}, got {sample_rate}")

        _require_model_id(self.base_model, "base_model")
        _require_model_id(self.tokenizer_model, "tokenizer_model")

        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, (int, float)):
            raise ConfigError(
                f"learning_rate must be a finite float, got {type(self.learning_rate).__name__}"
            )
        lr = float(self.learning_rate)
        if not math.isfinite(lr) or not (0.0 < lr < 1.0):
            raise ConfigError(f"learning_rate must be finite and in (0, 1), got {lr!r}")
        object.__setattr__(self, "learning_rate", lr)

        for int_field in ("num_epochs", "batch_size", "grad_accum"):
            val = _require_strict_int(getattr(self, int_field), int_field)
            if val <= 0:
                raise ConfigError(f"{int_field} must be positive, got {val}")

        mlx_bits = _require_strict_int(self.mlx_bits, "mlx_bits")
        if mlx_bits not in SUPPORTED_MLX_BITS:
            supported_bits = ", ".join(str(bits) for bits in sorted(SUPPORTED_MLX_BITS))
            raise ConfigError(f"mlx_bits must be one of {{{supported_bits}}}, got {mlx_bits}")


_CONFIG_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(VoiceRunConfig))


def load_config(path: str | os.PathLike[str]) -> VoiceRunConfig:
    """Load and validate a VoiceRunConfig from a voice.toml file."""
    raw_bytes = Path(path).read_bytes()
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"Invalid UTF-8 in config file {path}: {exc}") from exc

    try:
        data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Malformed TOML in config file {path}: {exc}") from exc

    unknown_keys = sorted(set(data) - _CONFIG_FIELD_NAMES)
    if unknown_keys:
        raise ConfigError(f"Unknown config key(s): {', '.join(unknown_keys)}")

    if "speaker_name" not in data:
        raise ConfigError("Missing required key: 'speaker_name'")

    return VoiceRunConfig(**data)


def dump_config(config: VoiceRunConfig) -> str:
    """Serialize a VoiceRunConfig into deterministic TOML text."""
    if not isinstance(config, VoiceRunConfig):
        raise ConfigError(f"Expected VoiceRunConfig, got {type(config).__name__}")

    lines: list[str] = []
    for field_info in fields(VoiceRunConfig):
        value = getattr(config, field_info.name)
        if isinstance(value, str):
            encoded = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, int):
            encoded = str(value)
        elif isinstance(value, float):
            encoded = repr(float(value))
        else:  # pragma: no cover - defensive guard
            raise ConfigError(f"Unsupported field type for {field_info.name}")
        lines.append(f"{field_info.name} = {encoded}")
    return "\n".join(lines) + "\n"


def save_config(
    config: VoiceRunConfig,
    path: str | os.PathLike[str],
    *,
    overwrite: bool = True,
) -> Path:
    """Write a VoiceRunConfig to disk as TOML, creating parent directories if needed."""
    content = dump_config(config)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        with target.open("x", encoding="utf-8") as handle:
            handle.write(content)
    else:
        target.write_text(content, encoding="utf-8")
    return target
