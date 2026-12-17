"""Offline unit tests for qwen3_tts_ft.cli."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
import soundfile

from qwen3_tts_ft import (
    CommandExecutionError,
    CommandResult,
    VoiceRunConfig,
    load_config,
    save_config,
)
from qwen3_tts_ft.cli import WAVE2_SUBCOMMANDS, main
from qwen3_tts_ft.mlx_export import EXPORT_REPORT_FILENAME, build_voice_cli_command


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


def test_export_mlx_is_not_a_wave2_stub() -> None:
    assert "export-mlx" not in WAVE2_SUBCOMMANDS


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


class _CliFakeRunner:
    def __init__(self, *, fail_exit: int | None = None) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.fail_exit = fail_exit

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> CommandResult:
        del cwd, env, timeout
        argv = tuple(args)
        self.calls.append(argv)
        if self.fail_exit is not None:
            result = CommandResult(args=argv, returncode=self.fail_exit, stdout="", stderr="boom")
            if check:
                raise CommandExecutionError(result)
            return result

        if argv[1:3] == ("-m", "mlx_audio.convert"):
            hf_path = Path(argv[argv.index("--hf-path") + 1])
            mlx_path = Path(argv[argv.index("--mlx-path") + 1])
            mlx_path.mkdir(parents=True, exist_ok=True)
            (mlx_path / "config.json").write_text(
                (hf_path / "config.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (mlx_path / "model.safetensors").write_bytes(b"weights")
        elif argv[1:3] == ("-m", "mlx_audio.tts.generate"):
            out_dir = Path(argv[argv.index("--output_path") + 1])
            prefix = argv[argv.index("--file_prefix") + 1]
            samples = np.zeros(1200, dtype=np.float32)
            soundfile.write(out_dir / f"{prefix}.wav", samples, 24000, subtype="PCM_16")
        else:
            raise AssertionError(f"Unexpected command: {argv}")

        return CommandResult(args=argv, returncode=0, stdout="", stderr="")


def _make_cli_checkpoint(path: Path, speaker_name: str, speaker_id: int = 3000) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    payload = {"talker_config": {"spk_id": {speaker_name: speaker_id}}}
    (path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_export_mlx_uses_voice_toml_defaults_and_prints_voice_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = _make_cli_checkpoint(tmp_path / "ckpt", "studio_voice")
    out_dir = tmp_path / "mlx_out"
    cfg_path = tmp_path / "voice.toml"
    save_config(VoiceRunConfig(speaker_name="studio_voice", mlx_bits=4), cfg_path)
    runner = _CliFakeRunner()

    exit_code = main(
        [
            "export-mlx",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--config",
            str(cfg_path),
        ],
        runner=runner,
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    expected_cmd = build_voice_cli_command(out_dir, "studio_voice")
    assert expected_cmd in captured.out.splitlines()

    assert len(runner.calls) == 2
    convert_cmd, smoke_cmd = runner.calls
    assert "--q-bits" in convert_cmd
    assert convert_cmd[convert_cmd.index("--q-bits") + 1] == "4"
    assert smoke_cmd[smoke_cmd.index("--voice") + 1] == "studio_voice"
    assert (out_dir / EXPORT_REPORT_FILENAME).is_file()


def test_cli_export_mlx_flags_override_config_and_skip_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = _make_cli_checkpoint(tmp_path / "ckpt", "override_voice", speaker_id=3009)
    out_dir = tmp_path / "mlx_bf16"
    cfg_path = tmp_path / "voice.toml"
    save_config(VoiceRunConfig(speaker_name="config_voice", mlx_bits=8), cfg_path)
    runner = _CliFakeRunner()

    exit_code = main(
        [
            "export-mlx",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--config",
            str(cfg_path),
            "--speaker-name",
            "override_voice",
            "--bits",
            "bf16",
            "--skip-smoke",
            "--python",
            "/opt/mlx/bin/python",
        ],
        runner=runner,
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert build_voice_cli_command(out_dir, "override_voice") in captured.out.splitlines()
    assert len(runner.calls) == 1
    convert_cmd = runner.calls[0]
    assert convert_cmd[0] == "/opt/mlx/bin/python"
    assert "--dtype" in convert_cmd
    assert convert_cmd[convert_cmd.index("--dtype") + 1] == "bfloat16"
    assert "--quantize" not in convert_cmd


def test_cli_export_mlx_without_config_supports_none_bits_and_smoke_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = _make_cli_checkpoint(tmp_path / "ckpt", "raw_voice")
    out_dir = tmp_path / "mlx_none"
    runner = _CliFakeRunner()

    exit_code = main(
        [
            "export-mlx",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--speaker-name",
            "raw_voice",
            "--bits",
            "none",
            "--smoke-text",
            "Custom smoke check.",
            "--smoke-prefix",
            "custom_smoke",
        ],
        runner=runner,
    )

    assert exit_code == 0
    capsys.readouterr()
    assert len(runner.calls) == 2
    convert_cmd, smoke_cmd = runner.calls
    assert "--quantize" not in convert_cmd
    assert "--q-bits" not in convert_cmd
    assert "--dtype" not in convert_cmd
    assert smoke_cmd[smoke_cmd.index("--text") + 1] == "Custom smoke check."
    assert smoke_cmd[smoke_cmd.index("--file_prefix") + 1] == "custom_smoke"


def test_cli_export_mlx_failure_paths_return_nonzero_with_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = _make_cli_checkpoint(tmp_path / "ckpt", "narrator_01")
    out_dir = tmp_path / "out"

    # Missing both --config and --speaker-name
    code = main(["export-mlx", "--checkpoint", str(ckpt), "--output-dir", str(out_dir)])
    assert code != 0
    assert "speaker" in capsys.readouterr().err.lower()

    # Missing config file
    code = main(
        [
            "export-mlx",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--config",
            str(tmp_path / "missing.toml"),
        ]
    )
    assert code != 0
    assert capsys.readouterr().err != ""

    # Malformed config file
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text('speaker_name = "broken\n', encoding="utf-8")
    code = main(
        [
            "export-mlx",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--config",
            str(bad_cfg),
        ]
    )
    assert code != 0
    assert capsys.readouterr().err != ""

    # Invalid --bits
    code = main(
        [
            "export-mlx",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--speaker-name",
            "narrator_01",
            "--bits",
            "16",
        ]
    )
    assert code != 0
    assert "--bits" in capsys.readouterr().err

    # Speaker mismatch validation error
    code = main(
        [
            "export-mlx",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--speaker-name",
            "wrong_speaker",
        ],
        runner=_CliFakeRunner(),
    )
    assert code != 0
    assert "wrong_speaker" in capsys.readouterr().err

    # Subprocess execution failure
    code = main(
        [
            "export-mlx",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--speaker-name",
            "narrator_01",
        ],
        runner=_CliFakeRunner(fail_exit=5),
    )
    assert code != 0
    assert "exit code 5" in capsys.readouterr().err
