"""Offline unit tests for qwen3_tts_ft.config and top-level exports."""

from __future__ import annotations

import math
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import qwen3_tts_ft
from qwen3_tts_ft import ConfigError, VoiceRunConfig, dump_config, load_config, save_config


def test_top_level_exports_and_no_gpu_or_mlx_imports() -> None:
    expected = {
        "__version__",
        "VoiceRunConfig",
        "ConfigError",
        "load_config",
        "dump_config",
        "save_config",
        "CommandResult",
        "CommandExecutionError",
        "CommandRunner",
        "SubprocessRunner",
    }
    assert expected.issubset(set(qwen3_tts_ft.__all__))
    for name in expected:
        assert hasattr(qwen3_tts_ft, name)

    for forbidden_module in ("torch", "qwen_tts", "mlx", "mlx_audio", "flash_attn"):
        assert forbidden_module not in sys.modules


def test_defaults_and_immutability() -> None:
    cfg = VoiceRunConfig(speaker_name="voice_alpha")
    assert cfg.speaker_name == "voice_alpha"
    assert cfg.sample_rate == 24000
    assert cfg.base_model == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    assert cfg.tokenizer_model == "Qwen/Qwen3-TTS-Tokenizer-12Hz"
    assert cfg.learning_rate == 2e-6
    assert cfg.num_epochs == 10
    assert cfg.batch_size == 2
    assert cfg.grad_accum == 4
    assert cfg.mlx_bits == 8

    with pytest.raises(FrozenInstanceError):
        cfg.num_epochs = 20  # type: ignore[misc]


def test_toml_round_trip_defaults_and_custom(tmp_path: Path) -> None:
    default_cfg = VoiceRunConfig(speaker_name="speaker-01")
    default_path = tmp_path / "nested" / "voice.toml"
    saved = save_config(default_cfg, default_path)
    assert saved == default_path
    assert load_config(default_path) == default_cfg

    custom_cfg = VoiceRunConfig(
        speaker_name="Studio_Voice_48k",
        sample_rate=48000,
        base_model="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        tokenizer_model="Qwen/Qwen3-TTS-Tokenizer-12Hz",
        learning_rate=1.5e-5,
        num_epochs=12,
        batch_size=4,
        grad_accum=2,
        mlx_bits=4,
    )
    toml_text = dump_config(custom_cfg)
    custom_path = tmp_path / "custom.toml"
    custom_path.write_text(toml_text, encoding="utf-8")
    assert load_config(custom_path) == custom_cfg


def test_save_config_refuses_overwrite_when_disabled(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    first = VoiceRunConfig(speaker_name="first_speaker")
    second = VoiceRunConfig(speaker_name="second_speaker")

    save_config(first, path, overwrite=False)
    with pytest.raises(FileExistsError):
        save_config(second, path, overwrite=False)

    assert load_config(path) == first


def test_config_error_is_value_error_subclass() -> None:
    assert issubclass(ConfigError, ValueError)


@pytest.mark.parametrize(
    "bad_speaker",
    [
        "",
        "   ",
        "bad speaker",
        "../escape",
        "dir/speaker",
        "-leading-dash",
        "_leading_underscore",
        "trailing\n",
        "a" * 65,
        123,
    ],
)
def test_invalid_speaker_name_rejected(bad_speaker: object) -> None:
    with pytest.raises(ConfigError):
        VoiceRunConfig(speaker_name=bad_speaker)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_rate", [16000, 22050, 44100, 0, -24000, True, False, "24000"])
def test_invalid_sample_rate_rejected(bad_rate: object) -> None:
    with pytest.raises(ConfigError):
        VoiceRunConfig(speaker_name="valid", sample_rate=bad_rate)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_bits", [2, 3, 5, 16, 0, -8, True, False, "8"])
def test_invalid_mlx_bits_rejected(bad_bits: object) -> None:
    with pytest.raises(ConfigError):
        VoiceRunConfig(speaker_name="valid", mlx_bits=bad_bits)  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["num_epochs", "batch_size", "grad_accum"])
@pytest.mark.parametrize("bad_value", [0, -1, True, False, 1.5, "4"])
def test_invalid_positive_int_fields_rejected(field_name: str, bad_value: object) -> None:
    with pytest.raises(ConfigError):
        VoiceRunConfig(speaker_name="valid", **{field_name: bad_value})  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["base_model", "tokenizer_model"])
@pytest.mark.parametrize("bad_model", ["", "   ", " Qwen/model", "Qwen/model ", "bad\nmodel", 42])
def test_empty_or_invalid_model_ids_rejected(field_name: str, bad_model: object) -> None:
    with pytest.raises(ConfigError):
        VoiceRunConfig(speaker_name="valid", **{field_name: bad_model})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_lr",
    [0.0, -1e-6, 1.0, 2.5, math.nan, math.inf, -math.inf, True, False, "2e-6"],
)
def test_invalid_learning_rate_rejected(bad_lr: object) -> None:
    with pytest.raises(ConfigError):
        VoiceRunConfig(speaker_name="valid", learning_rate=bad_lr)  # type: ignore[arg-type]


def test_load_config_rejects_missing_speaker_unknown_keys_and_malformed_toml(
    tmp_path: Path,
) -> None:
    missing_speaker = tmp_path / "missing_speaker.toml"
    missing_speaker.write_text("sample_rate = 24000\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="speaker_name"):
        load_config(missing_speaker)

    unknown_key = tmp_path / "unknown_key.toml"
    unknown_key.write_text('speaker_name = "ok"\nextra_field = 123\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="extra_field"):
        load_config(unknown_key)

    unexpected_table = tmp_path / "table.toml"
    unexpected_table.write_text(
        'speaker_name = "ok"\n[training]\nnum_epochs = 5\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="training"):
        load_config(unexpected_table)

    malformed = tmp_path / "malformed.toml"
    malformed.write_text('speaker_name = "unterminated\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Malformed TOML"):
        load_config(malformed)

    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ConfigError, match="Invalid UTF-8"):
        load_config(bad_utf8)
