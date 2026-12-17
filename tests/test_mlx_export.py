"""Offline unit tests for qwen3_tts_ft.mlx_export."""

from __future__ import annotations

import json
import os
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile

import qwen3_tts_ft.mlx_export as mlx_export_mod
from qwen3_tts_ft import CommandExecutionError, CommandResult, CommandRunner
from qwen3_tts_ft.mlx_export import (
    DEFAULT_SMOKE_PREFIX,
    DEFAULT_SMOKE_TEXT,
    EXPORT_REPORT_FILENAME,
    MlxExportError,
    MlxExportReport,
    build_voice_cli_command,
    export_mlx,
    parse_export_bits,
)


class FakeRunner:
    """Deterministic CommandRunner double that simulates mlx_audio.convert and tts.generate."""

    def __init__(
        self,
        *,
        on_convert: Callable[[tuple[str, ...], Path, Path], CommandResult | None] | None = None,
        on_smoke: Callable[[tuple[str, ...], Path, str], CommandResult | None] | None = None,
        exported_config_override: dict[str, Any] | str | None = None,
        create_safetensors: bool = True,
        safetensors_names: tuple[str, ...] = ("model.safetensors",),
        safetensors_bytes: bytes = b"fake-safetensors-weights",
        create_wav: bool = True,
        wav_bytes: bytes | None = None,
        wav_subtype: str = "PCM_16",
    ) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.on_convert = on_convert
        self.on_smoke = on_smoke
        self.exported_config_override = exported_config_override
        self.create_safetensors = create_safetensors
        self.safetensors_names = safetensors_names
        self.safetensors_bytes = safetensors_bytes
        self.create_wav = create_wav
        self.wav_bytes = wav_bytes
        self.wav_subtype = wav_subtype
        self.output_existed_before_convert: bool | None = None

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

        if len(argv) >= 3 and argv[1:3] == ("-m", "mlx_audio.convert"):
            hf_path = Path(argv[argv.index("--hf-path") + 1])
            mlx_path = Path(argv[argv.index("--mlx-path") + 1])
            self.output_existed_before_convert = mlx_path.exists()

            if self.on_convert is not None:
                custom = self.on_convert(argv, hf_path, mlx_path)
                if custom is not None:
                    if check and custom.returncode != 0:
                        raise CommandExecutionError(custom)
                    return custom

            mlx_path.mkdir(parents=True, exist_ok=True)
            if isinstance(self.exported_config_override, str):
                (mlx_path / "config.json").write_text(
                    self.exported_config_override, encoding="utf-8"
                )
            elif self.exported_config_override is not None:
                (mlx_path / "config.json").write_text(
                    json.dumps(self.exported_config_override, indent=2),
                    encoding="utf-8",
                )
            else:
                (mlx_path / "config.json").write_text(
                    (hf_path / "config.json").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )

            if self.create_safetensors:
                for shard in self.safetensors_names:
                    (mlx_path / shard).write_bytes(self.safetensors_bytes)

            return CommandResult(args=argv, returncode=0, stdout="converted", stderr="")

        if len(argv) >= 3 and argv[1:3] == ("-m", "mlx_audio.tts.generate"):
            out_dir = Path(argv[argv.index("--output_path") + 1])
            prefix = argv[argv.index("--file_prefix") + 1]

            if self.on_smoke is not None:
                custom = self.on_smoke(argv, out_dir, prefix)
                if custom is not None:
                    if check and custom.returncode != 0:
                        raise CommandExecutionError(custom)
                    return custom

            if self.create_wav:
                wav_path = out_dir / f"{prefix}_000.wav"
                if self.wav_bytes is not None:
                    wav_path.write_bytes(self.wav_bytes)
                else:
                    samples = np.sin(np.linspace(0, 2 * np.pi * 440, 2400, dtype=np.float32))
                    soundfile.write(wav_path, samples, 24000, subtype=self.wav_subtype)

            return CommandResult(args=argv, returncode=0, stdout="generated", stderr="")

        raise AssertionError(f"Unexpected command invoked: {argv}")


def _make_checkpoint(
    root: Path,
    *,
    config_data: dict[str, Any] | None = None,
    raw_config: str | None = None,
    speaker_name: str = "narrator_01",
    speaker_id: int = 3000,
    include_spk_id: bool = True,
) -> Path:
    ckpt = root / "checkpoint-epoch-5"
    ckpt.mkdir(parents=True, exist_ok=True)
    if raw_config is not None:
        (ckpt / "config.json").write_text(raw_config, encoding="utf-8")
    else:
        payload = config_data if config_data is not None else {"model_type": "qwen3_tts"}
        if config_data is None and include_spk_id:
            payload["talker_config"] = {"spk_id": {speaker_name: speaker_id}}
        (ckpt / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return ckpt


def test_import_hygiene_and_public_symbols() -> None:
    assert isinstance(FakeRunner(), CommandRunner)
    for forbidden in ("mlx", "mlx_audio", "torch", "qwen_tts", "flash_attn"):
        assert forbidden not in sys.modules
    for symbol in ("export_mlx", "MlxExportReport", "MlxExportError", "build_voice_cli_command"):
        assert hasattr(mlx_export_mod, symbol)


def test_build_voice_cli_command_quotes_paths_with_shlex() -> None:
    cmd = build_voice_cli_command(Path("/tmp/my models/speaker 01"), "speaker_01")
    tokens = shlex.split(cmd)
    assert tokens == [
        "voice-cli",
        "--tts-model",
        "/tmp/my models/speaker 01",
        "--tts-voice",
        "speaker_01",
    ]

    with pytest.raises(MlxExportError):
        build_voice_cli_command("", "speaker_01")
    with pytest.raises(MlxExportError):
        build_voice_cli_command("/tmp/out", "../bad")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4", 4),
        ("6", 6),
        ("8", 8),
        (4, 4),
        (6, 6),
        (8, 8),
        ("bf16", "bf16"),
        ("none", "none"),
    ],
)
def test_parse_export_bits_accepts_valid_values(raw: str | int, expected: int | str) -> None:
    assert parse_export_bits(raw) == expected


@pytest.mark.parametrize("bad", ["2", "16", "fp16", "BF16", True, False, 2, 16])
def test_parse_export_bits_rejects_invalid_values(bad: object) -> None:
    with pytest.raises(MlxExportError):
        parse_export_bits(bad)  # type: ignore[arg-type]


def test_preconversion_validation_fails_before_running_commands(tmp_path: Path) -> None:
    runner = FakeRunner()
    out_dir = tmp_path / "mlx-out"

    # Missing checkpoint directory
    with pytest.raises(MlxExportError, match="does not exist"):
        export_mlx(tmp_path / "missing", out_dir, "narrator_01", runner=runner)

    # Checkpoint path is a file
    file_ckpt = tmp_path / "not_a_dir"
    file_ckpt.write_text("hi", encoding="utf-8")
    with pytest.raises(MlxExportError, match="does not exist"):
        export_mlx(file_ckpt, out_dir, "narrator_01", runner=runner)

    # Missing config.json
    empty_ckpt = tmp_path / "empty_ckpt"
    empty_ckpt.mkdir()
    with pytest.raises(MlxExportError, match=r"config\.json not found"):
        export_mlx(empty_ckpt, out_dir, "narrator_01", runner=runner)

    # Malformed config.json and non-object JSON config.json
    bad_json_ckpt = _make_checkpoint(tmp_path / "bad_json", raw_config="{broken")
    with pytest.raises(MlxExportError, match="Malformed JSON"):
        export_mlx(bad_json_ckpt, out_dir, "narrator_01", runner=runner)

    list_json_ckpt = _make_checkpoint(tmp_path / "list_json", raw_config="[1, 2, 3]")
    with pytest.raises(MlxExportError, match="JSON object"):
        export_mlx(list_json_ckpt, out_dir, "narrator_01", runner=runner)

    # Valid checkpoint for remaining preflight checks
    valid_ckpt = _make_checkpoint(tmp_path / "valid", speaker_name="narrator_01")

    # Invalid speaker_name
    for bad_speaker in ("", "bad speaker", "../escape", "-dash", "a" * 65):
        with pytest.raises(MlxExportError, match="speaker_name"):
            export_mlx(valid_ckpt, out_dir, bad_speaker, runner=runner)

    # Invalid bits (including string "8", bools, unsupported ints/strings)
    for bad_bits in ("8", "BF16", True, False, 2, 16, "fp16", None):
        with pytest.raises(MlxExportError):
            export_mlx(
                valid_ckpt,
                out_dir,
                "narrator_01",
                bits=bad_bits,  # type: ignore[arg-type]
                runner=runner,
            )

    # output_dir resolves to checkpoint_dir (direct, relative .., and symlink)
    with pytest.raises(MlxExportError, match="must not resolve to checkpoint_dir"):
        export_mlx(valid_ckpt, valid_ckpt, "narrator_01", runner=runner)
    with pytest.raises(MlxExportError, match="must not resolve to checkpoint_dir"):
        export_mlx(
            valid_ckpt,
            valid_ckpt.parent / "nested" / ".." / valid_ckpt.name,
            "narrator_01",
            runner=runner,
        )
    symlink_out = tmp_path / "ckpt_link"
    symlink_out.symlink_to(valid_ckpt)
    with pytest.raises(MlxExportError, match="must not resolve to checkpoint_dir"):
        export_mlx(valid_ckpt, symlink_out, "narrator_01", runner=runner)

    # output_dir already exists as a file
    file_out = tmp_path / "existing_file"
    file_out.write_text("occupied", encoding="utf-8")
    with pytest.raises(MlxExportError, match="not a directory"):
        export_mlx(valid_ckpt, file_out, "narrator_01", runner=runner)

    # Invalid smoke options
    with pytest.raises(MlxExportError, match="smoke_text"):
        export_mlx(valid_ckpt, out_dir, "narrator_01", smoke_text="   ", runner=runner)
    for bad_prefix in ("", "../bad", "a/b", "prefix*", "prefix?"):
        with pytest.raises(MlxExportError, match="smoke_prefix"):
            export_mlx(valid_ckpt, out_dir, "narrator_01", smoke_prefix=bad_prefix, runner=runner)

    assert runner.calls == []


@pytest.mark.parametrize(
    "bad_config",
    [
        {"talker_config": ["not", "a", "dict"]},
        {"talker_config": {"spk_id": ["narrator_01"]}},
        {"talker_config": {"spk_id": {"other_speaker": 3000}}},
        {"talker_config": {"spk_id": {"narrator_01": "3000"}}},
        {"talker_config": {"spk_id": {"narrator_01": True}}},
        {"talker_config": {"spk_id": {"narrator_01": 3000.5}}},
        {"talker_config": {"spk_id": {"narrator_01": None}}},
    ],
)
def test_checkpoint_spk_id_validation_fails_closed(
    tmp_path: Path, bad_config: dict[str, Any]
) -> None:
    ckpt = _make_checkpoint(tmp_path / "ckpt", config_data=bad_config)
    runner = FakeRunner()

    with pytest.raises(MlxExportError):
        export_mlx(ckpt, tmp_path / "mlx-out", "narrator_01", runner=runner)

    assert runner.calls == []


@pytest.mark.parametrize(
    ("bits", "expected_tail", "expected_quantized", "expected_dtype"),
    [
        (4, ["--quantize", "--q-bits", "4"], True, None),
        (6, ["--quantize", "--q-bits", "6"], True, None),
        (8, ["--quantize", "--q-bits", "8"], True, None),
        ("bf16", ["--dtype", "bfloat16"], False, "bfloat16"),
        ("none", [], False, None),
    ],
)
def test_export_mlx_convert_modes_and_smoke_success(
    tmp_path: Path,
    bits: int | str,
    expected_tail: list[str],
    expected_quantized: bool,
    expected_dtype: str | None,
) -> None:
    ckpt = _make_checkpoint(tmp_path / "src", speaker_name="narrator_01", speaker_id=3007)
    out_dir = tmp_path / "exports" / f"out-{bits}"
    runner = FakeRunner()

    report = export_mlx(
        ckpt,
        out_dir,
        "narrator_01",
        bits=bits,  # type: ignore[arg-type]
        smoke_text="Test prompt.",
        smoke_prefix="verify_clip",
        python_executable="/custom/bin/python3",
        runner=runner,
    )

    assert isinstance(report, MlxExportReport)
    assert runner.output_existed_before_convert is False
    assert len(runner.calls) == 2

    convert_call, smoke_call = runner.calls
    assert list(convert_call) == [
        "/custom/bin/python3",
        "-m",
        "mlx_audio.convert",
        "--hf-path",
        str(ckpt),
        "--mlx-path",
        str(out_dir),
        *expected_tail,
    ]
    assert list(smoke_call) == [
        "/custom/bin/python3",
        "-m",
        "mlx_audio.tts.generate",
        "--model",
        str(out_dir),
        "--text",
        "Test prompt.",
        "--voice",
        "narrator_01",
        "--output_path",
        str(out_dir),
        "--file_prefix",
        "verify_clip",
        "--audio_format",
        "wav",
    ]

    assert report.bits == bits
    assert report.quantized is expected_quantized
    assert report.dtype == expected_dtype
    assert report.speaker_verified is True
    assert report.speaker_id == 3007
    assert report.speaker_mapping == {"narrator_01": 3007}
    assert report.safetensors_files == (out_dir / "model.safetensors",)
    assert report.smoke_skipped is False
    assert report.smoke_wav_path == out_dir / "verify_clip_000.wav"
    assert report.smoke_wav_sample_rate == 24000
    assert report.smoke_wav_duration_seconds == pytest.approx(0.1, abs=1e-4)
    assert report.voice_cli_command == build_voice_cli_command(out_dir, "narrator_01")
    assert report.report_path == out_dir / EXPORT_REPORT_FILENAME

    saved = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert saved["bits"] == bits
    assert saved["quantized"] is expected_quantized
    assert saved["dtype"] == expected_dtype
    assert saved["speaker_verified"] is True
    assert saved["speaker_id"] == 3007
    assert saved["speaker_mapping"] == {"narrator_01": 3007}
    assert saved["smoke_skipped"] is False
    assert saved["smoke_wav_path"] == str(out_dir / "verify_clip_000.wav")
    assert saved["voice_cli_command"] == report.voice_cli_command


def test_export_mlx_without_spk_id_records_unverified_and_skip_smoke(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "src", include_spk_id=False)
    out_dir = tmp_path / "out-nosmoke"
    runner = FakeRunner(
        safetensors_names=("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    )

    report = export_mlx(
        ckpt,
        out_dir,
        "custom_speaker",
        bits="bf16",
        skip_smoke=True,
        smoke_text="",
        smoke_prefix="",
        runner=runner,
    )

    assert len(runner.calls) == 1
    assert report.speaker_verified is False
    assert report.speaker_id is None
    assert report.speaker_mapping is None
    assert report.smoke_skipped is True
    assert report.smoke_wav_path is None
    assert report.smoke_wav_sample_rate is None
    assert report.smoke_wav_duration_seconds is None
    assert report.smoke_command is None
    assert [p.name for p in report.safetensors_files] == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    assert report.report_path.is_file()
    saved = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert saved["smoke_skipped"] is True
    assert saved["smoke_wav_path"] is None
    assert saved["speaker_verified"] is False
    assert saved["voice_cli_command"] == report.voice_cli_command


def test_post_conversion_artifact_verification_failures(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "src", speaker_name="narrator_01", speaker_id=3001)

    # Missing safetensors
    out_no_weights = tmp_path / "no_weights"
    with pytest.raises(MlxExportError, match="safetensors"):
        export_mlx(
            ckpt,
            out_no_weights,
            "narrator_01",
            skip_smoke=True,
            runner=FakeRunner(create_safetensors=False),
        )
    assert not (out_no_weights / EXPORT_REPORT_FILENAME).exists()

    # Empty safetensors
    out_empty_weights = tmp_path / "empty_weights"
    with pytest.raises(MlxExportError, match="empty"):
        export_mlx(
            ckpt,
            out_empty_weights,
            "narrator_01",
            skip_smoke=True,
            runner=FakeRunner(safetensors_bytes=b""),
        )

    # Exported config drops spk_id that source had
    out_dropped_spk = tmp_path / "dropped_spk"
    with pytest.raises(MlxExportError, match="did not preserve speaker"):
        export_mlx(
            ckpt,
            out_dropped_spk,
            "narrator_01",
            skip_smoke=True,
            runner=FakeRunner(exported_config_override={"model_type": "qwen3_tts"}),
        )

    # Exported config mutates speaker ID
    out_mutated_id = tmp_path / "mutated_id"
    with pytest.raises(MlxExportError, match="did not preserve speaker"):
        export_mlx(
            ckpt,
            out_mutated_id,
            "narrator_01",
            skip_smoke=True,
            runner=FakeRunner(
                exported_config_override={"talker_config": {"spk_id": {"narrator_01": 9999}}}
            ),
        )

    # Exported config is malformed JSON
    out_bad_cfg = tmp_path / "bad_cfg"
    with pytest.raises(MlxExportError, match="Malformed JSON"):
        export_mlx(
            ckpt,
            out_bad_cfg,
            "narrator_01",
            skip_smoke=True,
            runner=FakeRunner(exported_config_override="{not json"),
        )


def test_smoke_wav_validation_and_subprocess_failure_propagation(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "src", speaker_name="narrator_01")

    # Float32 WAV succeeds
    out_ok = tmp_path / "out_float_wav"
    report = export_mlx(
        ckpt,
        out_ok,
        "narrator_01",
        runner=FakeRunner(wav_subtype="FLOAT"),
    )
    assert report.smoke_wav_path is not None and report.smoke_wav_path.is_file()

    # No WAV produced
    out_no_wav = tmp_path / "out_no_wav"
    with pytest.raises(MlxExportError, match="no WAV file"):
        export_mlx(ckpt, out_no_wav, "narrator_01", runner=FakeRunner(create_wav=False))
    assert not (out_no_wav / EXPORT_REPORT_FILENAME).exists()

    # 0-byte WAV
    out_zero_wav = tmp_path / "out_zero_wav"
    with pytest.raises(MlxExportError, match="empty"):
        export_mlx(ckpt, out_zero_wav, "narrator_01", runner=FakeRunner(wav_bytes=b""))

    # Corrupt WAV bytes
    out_corrupt_wav = tmp_path / "out_corrupt_wav"
    with pytest.raises(MlxExportError, match="Unreadable smoke WAV"):
        export_mlx(
            ckpt,
            out_corrupt_wav,
            "narrator_01",
            runner=FakeRunner(wav_bytes=b"not a real riff wave"),
        )

    # Convert non-zero exit propagates CommandExecutionError
    out_convert_fail = tmp_path / "out_convert_fail"
    convert_fail_runner = FakeRunner(
        on_convert=lambda argv, _hf, _mlx: CommandResult(
            args=argv, returncode=2, stdout="", stderr="convert boom"
        )
    )
    with pytest.raises(CommandExecutionError) as exc_convert:
        export_mlx(ckpt, out_convert_fail, "narrator_01", runner=convert_fail_runner)
    assert exc_convert.value.result.returncode == 2
    assert len(convert_fail_runner.calls) == 1

    # Smoke non-zero exit propagates CommandExecutionError
    out_smoke_fail = tmp_path / "out_smoke_fail"
    smoke_fail_runner = FakeRunner(
        on_smoke=lambda argv, _out, _prefix: CommandResult(
            args=argv, returncode=3, stdout="", stderr="smoke boom"
        )
    )
    with pytest.raises(CommandExecutionError) as exc_smoke:
        export_mlx(ckpt, out_smoke_fail, "narrator_01", runner=smoke_fail_runner)
    assert exc_smoke.value.result.returncode == 3
    assert len(smoke_fail_runner.calls) == 2
    assert not (out_smoke_fail / EXPORT_REPORT_FILENAME).exists()


def test_default_smoke_constants_are_generic() -> None:
    assert DEFAULT_SMOKE_TEXT
    assert DEFAULT_SMOKE_PREFIX
    assert "/Users/" not in DEFAULT_SMOKE_TEXT
    assert "/home/" not in DEFAULT_SMOKE_TEXT
