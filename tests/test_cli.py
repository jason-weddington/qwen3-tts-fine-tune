"""Offline unit tests for qwen3_tts_ft.cli."""

from __future__ import annotations

from pathlib import Path

import pytest

from qwen3_tts_ft import load_config
from qwen3_tts_ft.cli import WAVE2_SUBCOMMANDS, main


def test_cli_init_generates_generic_valid_voice_toml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "voice.toml"
    exit_code = main(["init", "-o", str(out), "--speaker", "narrator_01"])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert str(out) in captured.out
    assert captured.err == ""

    raw = out.read_text(encoding="utf-8")
    assert "/Users/" not in raw
    assert "/home/" not in raw

    cfg = load_config(out)
    assert cfg.speaker_name == "narrator_01"
    assert cfg.sample_rate == 24000
    assert cfg.base_model == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def test_cli_init_default_speaker_is_generic(tmp_path: Path) -> None:
    out = tmp_path / "default_voice.toml"
    assert main(["init", "--output", str(out)]) == 0
    cfg = load_config(out)
    assert cfg.speaker_name == "custom_speaker"


def test_cli_init_refuses_overwrite_without_force_and_allows_with_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "voice.toml"
    assert main(["init", "-o", str(out), "--speaker", "first_voice"]) == 0
    capsys.readouterr()

    exit_code = main(["init", "-o", str(out), "--speaker", "second_voice"])
    assert exit_code != 0
    captured = capsys.readouterr()
    assert "--force" in captured.err
    assert load_config(out).speaker_name == "first_voice"

    force_code = main(["init", "-o", str(out), "--speaker", "second_voice", "--force"])
    assert force_code == 0
    assert load_config(out).speaker_name == "second_voice"


def test_cli_init_invalid_speaker_returns_nonzero_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "invalid.toml"
    exit_code = main(["init", "-o", str(out), "--speaker", "../bad"])
    assert exit_code != 0
    captured = capsys.readouterr()
    assert captured.err != ""
    assert not out.exists()


@pytest.mark.parametrize("subcommand", WAVE2_SUBCOMMANDS)
def test_wave2_stub_subcommands_return_nonzero_with_stderr_message(
    subcommand: str, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main([subcommand])
    assert isinstance(exit_code, int)
    assert exit_code != 0
    captured = capsys.readouterr()
    assert subcommand in captured.err
    assert "not yet implemented" in captured.err
