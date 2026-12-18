"""Offline unit tests for qwen3_tts_ft.cli."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
import soundfile

from qwen3_tts_ft import (
    CommandExecutionError,
    CommandResult,
    VoiceRunConfig,
    cuda,
    load_config,
    save_config,
)
from qwen3_tts_ft.audio import write_pcm16_wav
from qwen3_tts_ft.cli import WAVE2_SUBCOMMANDS, main
from qwen3_tts_ft.curate import CommandTranscriber
from qwen3_tts_ft.extract import EXTRACTION_REPORT_FILENAME
from qwen3_tts_ft.mlx_export import EXPORT_REPORT_FILENAME, build_voice_cli_command
from qwen3_tts_ft.record import CaptureBackendUnavailableError


def _clean_audio(duration_sec: float, sample_rate: int = 24000) -> np.ndarray:
    pause = 0.6
    half_pause = round((pause / 2.0) * sample_rate)
    n_speech = round((duration_sec - pause) * sample_rate)
    t = np.arange(n_speech, dtype=np.float64) / float(sample_rate)
    return np.concatenate(
        [
            np.zeros(half_pause, dtype=np.float64),
            0.25 * np.sin(2.0 * np.pi * 220.0 * t),
            np.zeros(half_pause, dtype=np.float64),
        ]
    )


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


def test_curate_and_record_removed_from_wave2_stubs() -> None:
    assert "curate" not in WAVE2_SUBCOMMANDS
    assert "record" not in WAVE2_SUBCOMMANDS
    assert WAVE2_SUBCOMMANDS == ()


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


def test_cli_curate_reads_voice_toml_and_honors_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "voice.toml"
    save_config(VoiceRunConfig(speaker_name="studio_voice", sample_rate=48000), cfg_path)

    src = tmp_path / "raw_clips"
    src.mkdir()
    write_pcm16_wav(src / "clip1.wav", _clean_audio(5.5, 24000), 24000)
    (src / "clip1.txt").write_text("CLI curated utterance.", encoding="utf-8")

    out_48k = tmp_path / "curated_48k"
    exit_code = main(
        [
            "curate",
            "--config",
            str(cfg_path),
            "--source",
            str(src),
            "--output",
            str(out_48k),
            "--no-split-long",
            "--target-minutes",
            "5.0",
            "--min-snr-db",
            "15.0",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Curated 1 clip(s)" in captured.out

    report = json.loads((out_48k / "curation_report.json").read_text(encoding="utf-8"))
    assert report["speaker_name"] == "studio_voice"
    assert report["sample_rate"] == 48000
    assert soundfile.info(str(out_48k / "ref.wav")).samplerate == 48000

    out_24k = tmp_path / "curated_24k"
    override_code = main(
        [
            "curate",
            "--config",
            str(cfg_path),
            "--source",
            str(src),
            "--output",
            str(out_24k),
            "--sample-rate",
            "24000",
            "--speaker",
            "override_voice",
        ]
    )
    assert override_code == 0
    report_24k = json.loads((out_24k / "curation_report.json").read_text(encoding="utf-8"))
    assert report_24k["speaker_name"] == "override_voice"
    assert report_24k["sample_rate"] == 24000
    assert soundfile.info(str(out_24k / "ref.wav")).samplerate == 24000


def test_cli_curate_fails_closed_on_missing_source_or_zero_survivors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_code = main(
        ["curate", "--source", str(tmp_path / "missing"), "--output", str(tmp_path / "out")]
    )
    assert missing_code != 0
    assert capsys.readouterr().err != ""

    empty_src = tmp_path / "empty_src"
    empty_src.mkdir()
    zero_code = main(["curate", "--source", str(empty_src), "--output", str(tmp_path / "out2")])
    assert zero_code != 0
    assert "0 clips survived" in capsys.readouterr().err


def test_cli_record_wires_config_and_overrides_and_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "voice.toml"
    save_config(VoiceRunConfig(speaker_name="rec_speaker", sample_rate=48000), cfg_path)
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("Custom prompt line.\n", encoding="utf-8")

    captured_configs: list[object] = []

    def _fake_session(record_cfg: object) -> object:
        captured_configs.append(record_cfg)
        out_dir = record_cfg.output_dir  # type: ignore[attr-defined]
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = out_dir / "train_raw.jsonl"
        manifest.write_text('{"audio": "a.wav", "text": "x", "ref_audio": "r.wav"}\n')
        return type(
            "FakeRes",
            (),
            {
                "accepted_count": 1,
                "total_duration_sec": 6.0,
                "manifest_path": manifest,
            },
        )()

    monkeypatch.setattr("qwen3_tts_ft.cli.run_recording_session", _fake_session)
    out_dir = tmp_path / "rec_out"
    code = main(
        [
            "record",
            "--config",
            str(cfg_path),
            "--output",
            str(out_dir),
            "--prompts",
            str(prompts_file),
        ]
    )
    assert code == 0
    assert "Saved 1 take(s)" in capsys.readouterr().out
    assert len(captured_configs) == 1
    assert captured_configs[0].sample_rate == 48000  # type: ignore[attr-defined]
    assert captured_configs[0].speaker_name == "rec_speaker"  # type: ignore[attr-defined]
    assert captured_configs[0].prompts_path == prompts_file  # type: ignore[attr-defined]

    def _raise_unavailable(_cfg: object) -> object:
        raise CaptureBackendUnavailableError("no audio device")

    monkeypatch.setattr("qwen3_tts_ft.cli.run_recording_session", _raise_unavailable)
    fail_code = main(["record", "--output", str(out_dir), "--sample-rate", "24000"])
    assert fail_code != 0
    assert "no audio device" in capsys.readouterr().err

    for forbidden in ("torch", "qwen_tts", "mlx", "mlx_audio", "flash_attn", "sounddevice"):
        assert forbidden not in sys.modules


def test_cli_verify_env_delegates_and_handles_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_kwargs: dict[str, object] = {}

    def _fake_verify_env(**kwargs: object) -> cuda.EnvVerifyResult:
        captured_kwargs.update(kwargs)
        return cuda.EnvVerifyResult(
            python_executable="/opt/cuda/bin/python",
            python_version="3.12.8",
            torch_version="2.7.0+cu128",
            cuda_version="12.8",
            qwen_tts_version="0.1.0",
            gpu_name="RTX PRO 6000",
            vram_gb=96.0,
            device_count=1,
            matmul_ok=True,
            prepare_script=tmp_path / "prepare_data.py",
            train_script=tmp_path / "sft_12hz.py",
        )

    monkeypatch.setattr(cuda, "verify_env", _fake_verify_env)

    exit_code = main(
        [
            "verify-env",
            "--python",
            "/opt/cuda/bin/python",
            "--qwen3-tts-repo",
            str(tmp_path / "Qwen3-TTS"),
        ]
    )
    assert exit_code == 0
    assert captured_kwargs["python_executable"] == "/opt/cuda/bin/python"
    assert captured_kwargs["qwen3_tts_repo"] == tmp_path / "Qwen3-TTS"
    out = capsys.readouterr().out
    assert "RTX PRO 6000" in out

    def _fail_verify_env(**_kwargs: object) -> cuda.EnvVerifyResult:
        raise cuda.CudaPipelineError("CUDA missing")

    monkeypatch.setattr(cuda, "verify_env", _fail_verify_env)
    fail_code = main(["verify-env"])
    assert fail_code != 0
    assert "CUDA missing" in capsys.readouterr().err


def test_cli_prepare_loads_config_with_overrides_and_handles_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "voice.toml"
    save_config(
        VoiceRunConfig(speaker_name="speaker_cfg", tokenizer_model="Org/Tokenizer-Config"),
        cfg_path,
    )
    in_jsonl = tmp_path / "raw.jsonl"
    out_jsonl = tmp_path / "codes.jsonl"
    recorded: dict[str, object] = {}

    def _fake_prepare(
        input_jsonl: Path,
        output_jsonl: Path,
        **kwargs: object,
    ) -> cuda.PrepareResult:
        recorded["input_jsonl"] = input_jsonl
        recorded["output_jsonl"] = output_jsonl
        recorded.update(kwargs)
        return cuda.PrepareResult(
            input_jsonl=input_jsonl,
            output_jsonl=output_jsonl,
            record_count=3,
            tokenizer_model="Org/Tokenizer-Override",
            device="cuda:1",
            command=("python", "prepare_data.py"),
        )

    monkeypatch.setattr(cuda, "prepare_dataset", _fake_prepare)
    exit_code = main(
        [
            "prepare",
            "--config",
            str(cfg_path),
            "--input-jsonl",
            str(in_jsonl),
            "--output-jsonl",
            str(out_jsonl),
            "--tokenizer-model",
            "Org/Tokenizer-Override",
            "--device",
            "cuda:1",
        ]
    )
    assert exit_code == 0
    assert recorded["input_jsonl"] == in_jsonl
    assert recorded["output_jsonl"] == out_jsonl
    assert isinstance(recorded["config"], VoiceRunConfig)
    assert recorded["tokenizer_model"] == "Org/Tokenizer-Override"
    assert recorded["device"] == "cuda:1"
    assert "Prepared 3 record(s)" in capsys.readouterr().out

    def _fail_prepare(*_args: object, **_kwargs: object) -> cuda.PrepareResult:
        raise CommandExecutionError(
            CommandResult(args=("prepare_data.py",), returncode=2, stdout="", stderr="bad input")
        )

    monkeypatch.setattr(cuda, "prepare_dataset", _fail_prepare)
    fail_code = main(["prepare", "--input-jsonl", str(in_jsonl), "--output-jsonl", str(out_jsonl)])
    assert fail_code != 0
    assert "exit code 2" in capsys.readouterr().err


def test_cli_train_loads_config_overrides_and_reports_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "voice.toml"
    save_config(
        VoiceRunConfig(
            speaker_name="cfg_voice",
            base_model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            learning_rate=2e-6,
            num_epochs=10,
            batch_size=2,
        ),
        cfg_path,
    )
    train_jsonl = tmp_path / "train.jsonl"
    out_dir = tmp_path / "model_out"
    recorded: dict[str, object] = {}

    def _fake_train(
        train_path: Path,
        output_model_path: Path,
        **kwargs: object,
    ) -> cuda.TrainResult:
        recorded["train_jsonl"] = train_path
        recorded["output_model_path"] = output_model_path
        recorded.update(kwargs)
        return cuda.TrainResult(
            train_jsonl=train_path,
            output_model_path=output_model_path,
            metadata_path=output_model_path / "run_metadata.json",
            speaker_name="cli_voice",
            init_model_path="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            batch_size=4,
            learning_rate=1e-5,
            num_epochs=5,
            command=("python", "sft_12hz.py"),
            exit_code=0,
        )

    monkeypatch.setattr(cuda, "train_model", _fake_train)
    exit_code = main(
        [
            "train",
            "--config",
            str(cfg_path),
            "--train-jsonl",
            str(train_jsonl),
            "--output-model-path",
            str(out_dir),
            "--speaker",
            "cli_voice",
            "--init-model-path",
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "--batch-size",
            "4",
            "--lr",
            "1e-5",
            "--num-epochs",
            "5",
            "--extra-arg=--seed",
            "--extra-arg",
            "42",
        ]
    )
    assert exit_code == 0
    assert recorded["speaker_name"] == "cli_voice"
    assert recorded["init_model_path"] == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    assert recorded["batch_size"] == 4
    assert recorded["lr"] == 1e-5
    assert recorded["num_epochs"] == 5
    assert recorded["extra_args"] == ("--seed", "42")
    assert isinstance(recorded["config"], VoiceRunConfig)
    assert "cli_voice" in capsys.readouterr().out

    bad_cfg = tmp_path / "missing_voice.toml"
    missing_code = main(
        [
            "train",
            "--config",
            str(bad_cfg),
            "--train-jsonl",
            str(train_jsonl),
            "--output-model-path",
            str(out_dir),
        ]
    )
    assert missing_code != 0
    assert capsys.readouterr().err != ""


def test_cli_eval_epochs_loads_config_and_handles_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "voice.toml"
    save_config(VoiceRunConfig(speaker_name="eval_voice"), cfg_path)
    ckpts_dir = tmp_path / "ckpts"
    eval_dir = tmp_path / "evals"
    recorded: dict[str, object] = {}

    def _fake_eval(
        checkpoints_dir: Path,
        eval_output_dir: Path,
        **kwargs: object,
    ) -> cuda.EvalEpochsResult:
        recorded["checkpoints_dir"] = checkpoints_dir
        recorded["eval_output_dir"] = eval_output_dir
        recorded.update(kwargs)
        return cuda.EvalEpochsResult(
            checkpoints_dir=checkpoints_dir,
            eval_output_dir=eval_output_dir,
            report_path=eval_output_dir / "eval_report.json",
            speaker_name="eval_voice",
            prompts=("Prompt one",),
            epochs=(),
        )

    monkeypatch.setattr(cuda, "eval_epochs", _fake_eval)
    exit_code = main(
        [
            "eval-epochs",
            "--config",
            str(cfg_path),
            "--checkpoints-dir",
            str(ckpts_dir),
            "--output-dir",
            str(eval_dir),
            "--prompt",
            "Prompt one",
            "--dtype",
            "float16",
        ]
    )
    assert exit_code == 0
    assert recorded["prompts"] == ("Prompt one",)
    assert recorded["dtype"] == "float16"
    assert isinstance(recorded["config"], VoiceRunConfig)
    assert "eval_report.json" in capsys.readouterr().out

    def _fail_eval(*_args: object, **_kwargs: object) -> cuda.EvalEpochsResult:
        raise cuda.CudaPipelineError("no checkpoints found")

    monkeypatch.setattr(cuda, "eval_epochs", _fail_eval)
    fail_code = main(
        [
            "eval-epochs",
            "--checkpoints-dir",
            str(ckpts_dir),
            "--output-dir",
            str(eval_dir),
            "--speaker",
            "eval_voice",
        ]
    )
    assert fail_code != 0
    assert "no checkpoints found" in capsys.readouterr().err


def test_cli_mps_backend_and_mps_venv_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mps_venv = tmp_path / ".venv-mps"
    verify_calls: list[dict[str, object]] = []

    def _fake_verify_env(**kwargs: object) -> cuda.EnvVerifyResult:
        verify_calls.append(dict(kwargs))
        return cuda.EnvVerifyResult(
            python_executable=str(mps_venv / "bin" / "python"),
            python_version="3.12.8",
            torch_version="2.16.0",
            cuda_version=None,
            qwen_tts_version="0.1.1",
            gpu_name="Apple M5 Max",
            vram_gb=128.0,
            device_count=1,
            matmul_ok=True,
            prepare_script=tmp_path / "prepare_data.py",
            train_script=tmp_path / "sft_12hz.py",
            backend="mps",
        )

    monkeypatch.setattr(cuda, "verify_env", _fake_verify_env)
    assert main(["verify-env", "--backend", "mps", "--mps-venv", str(mps_venv)]) == 0
    assert verify_calls[-1]["backend"] == "mps"
    assert verify_calls[-1]["mps_venv"] == mps_venv
    verify_out = capsys.readouterr().out
    assert "Verified MPS env:" in verify_out
    assert "Apple M5 Max" in verify_out
    assert "128.00 GiB unified" in verify_out

    assert main(["verify-env"]) == 0
    assert verify_calls[-1]["backend"] == "auto"
    assert verify_calls[-1]["mps_venv"] is None

    in_jsonl = tmp_path / "raw.jsonl"
    out_jsonl = tmp_path / "codes.jsonl"
    prep_calls: list[dict[str, object]] = []

    def _fake_prepare(
        input_jsonl: Path,
        output_jsonl: Path,
        **kwargs: object,
    ) -> cuda.PrepareResult:
        prep_calls.append(dict(kwargs))
        return cuda.PrepareResult(
            input_jsonl=input_jsonl,
            output_jsonl=output_jsonl,
            record_count=2,
            tokenizer_model="Qwen/Qwen3-TTS-Tokenizer-12Hz",
            device="mps",
            command=("python", "prepare_data.py"),
        )

    monkeypatch.setattr(cuda, "prepare_dataset", _fake_prepare)
    assert (
        main(
            [
                "prepare",
                "--input-jsonl",
                str(in_jsonl),
                "--output-jsonl",
                str(out_jsonl),
                "--backend",
                "mps",
                "--mps-venv",
                str(mps_venv),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert prep_calls[-1]["backend"] == "mps"
    assert prep_calls[-1]["mps_venv"] == mps_venv
    assert prep_calls[-1]["device"] is None

    train_calls: list[dict[str, object]] = []

    def _fake_train(
        train_path: Path,
        output_model_path: Path,
        **kwargs: object,
    ) -> cuda.TrainResult:
        train_calls.append(dict(kwargs))
        return cuda.TrainResult(
            train_jsonl=train_path,
            output_model_path=output_model_path,
            metadata_path=output_model_path / "run_metadata.json",
            speaker_name="mps_voice",
            init_model_path="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            batch_size=2,
            learning_rate=2e-6,
            num_epochs=5,
            command=("python", "sft_12hz.py"),
            exit_code=0,
        )

    monkeypatch.setattr(cuda, "train_model", _fake_train)
    assert (
        main(
            [
                "train",
                "--train-jsonl",
                str(out_jsonl),
                "--output-model-path",
                str(tmp_path / "ckpts"),
                "--speaker",
                "mps_voice",
                "--backend",
                "mps",
                "--mps-venv",
                str(mps_venv),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert train_calls[-1]["backend"] == "mps"
    assert train_calls[-1]["mps_venv"] == mps_venv

    eval_calls: list[dict[str, object]] = []

    def _fake_eval(
        checkpoints_dir: Path,
        eval_output_dir: Path,
        **kwargs: object,
    ) -> cuda.EvalEpochsResult:
        eval_calls.append(dict(kwargs))
        return cuda.EvalEpochsResult(
            checkpoints_dir=checkpoints_dir,
            eval_output_dir=eval_output_dir,
            report_path=eval_output_dir / "eval_report.json",
            speaker_name="mps_voice",
            prompts=("Prompt one",),
            epochs=(),
        )

    monkeypatch.setattr(cuda, "eval_epochs", _fake_eval)
    assert (
        main(
            [
                "eval-epochs",
                "--checkpoints-dir",
                str(tmp_path / "ckpts"),
                "--output-dir",
                str(tmp_path / "evals"),
                "--speaker",
                "mps_voice",
                "--backend",
                "mps",
                "--mps-venv",
                str(mps_venv),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert eval_calls[-1]["backend"] == "mps"
    assert eval_calls[-1]["mps_venv"] == mps_venv
    assert eval_calls[-1]["device"] is None

    with pytest.raises(SystemExit) as exc_info:
        main(["verify-env", "--backend", "rocm"])
    assert exc_info.value.code != 0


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

    code = main(["export-mlx", "--checkpoint", str(ckpt), "--output-dir", str(out_dir)])
    assert code != 0
    assert "speaker" in capsys.readouterr().err.lower()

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


def test_cli_extract_speaker_channel_and_mixed_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sr = 16000
    t = np.arange(round(3.0 * sr), dtype=np.float64) / float(sr)
    speech = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    silence = np.zeros(round(0.3 * sr), dtype=np.float64)
    left = np.concatenate([silence, speech, silence])
    right = np.zeros_like(left)
    stereo = np.column_stack([left, right])

    meeting_wav = tmp_path / "meeting.wav"
    soundfile.write(meeting_wav, stereo, sr, subtype="PCM_16")

    out_channel = tmp_path / "out_channel"
    exit_code = main(
        [
            "extract-speaker",
            "--input",
            str(meeting_wav),
            "--output-dir",
            str(out_channel),
            "--channel",
            "left",
            "--sample-rate",
            "24000",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "Extracted 1 clip(s)" in captured.out
    assert (out_channel / EXTRACTION_REPORT_FILENAME).is_file()

    # Zero surviving clips fails closed
    empty_out = tmp_path / "out_empty"
    zero_code = main(
        [
            "extract-speaker",
            "--input",
            str(meeting_wav),
            "--output-dir",
            str(empty_out),
            "--channel",
            "right",
        ]
    )
    assert zero_code == 1
    assert "0 clips" in capsys.readouterr().err

    # Mixed mode via injected fake runner
    mono_wav = tmp_path / "mixed.wav"
    ref_wav = tmp_path / "ref.wav"
    soundfile.write(mono_wav, left, sr, subtype="PCM_16")
    soundfile.write(ref_wav, speech, sr, subtype="PCM_16")

    class _FakeEmbedRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[str, ...]] = []

        def run(
            self,
            args: Sequence[str],
            *,
            cwd: str | os.PathLike[str] | None = None,
            env: Mapping[str, str] | None = None,
            check: bool = True,
            timeout: float | None = None,
        ) -> CommandResult:
            del cwd, env, check, timeout
            argv = tuple(args)
            self.calls.append(argv)
            spans_path = Path(argv[argv.index("--spans-file") + 1])
            spans = json.loads(spans_path.read_text(encoding="utf-8"))["spans"]
            payload = {
                "ref_embedding": [1.0, 0.0],
                "spans": [
                    {"start_sample": s, "end_sample": e, "embedding": [1.0, 0.0]} for s, e in spans
                ],
            }
            return CommandResult(args=argv, returncode=0, stdout=json.dumps(payload), stderr="")

    embed_runner = _FakeEmbedRunner()
    out_mixed = tmp_path / "out_mixed"
    mixed_code = main(
        [
            "extract-speaker",
            "--input",
            str(mono_wav),
            "--output-dir",
            str(out_mixed),
            "--ref-voice",
            str(ref_wav),
            "--python",
            "/fake/mps/python",
            "--backend",
            "mps",
        ],
        runner=embed_runner,
    )
    assert mixed_code == 0
    assert len(embed_runner.calls) == 1
    assert embed_runner.calls[0][0] == "/fake/mps/python"
    assert "Extracted 1 clip(s)" in capsys.readouterr().out

    # Mutually exclusive flags fail closed
    bad_code = main(
        [
            "extract-speaker",
            "--input",
            str(meeting_wav),
            "--output-dir",
            str(tmp_path / "bad_flags"),
            "--channel",
            "left",
            "--ref-voice",
            str(ref_wav),
        ]
    )
    assert bad_code == 1
    assert capsys.readouterr().err != ""


def test_cli_transcribe_mlx_batch_and_single_audio_stdout_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    clip1 = clips_dir / "clip_0001.wav"
    clip2 = clips_dir / "clip_0002.wav"
    soundfile.write(clip1, _clean_audio(2.5), 24000, subtype="PCM_16")
    soundfile.write(clip2, _clean_audio(2.5), 24000, subtype="PCM_16")

    class _FakeTranscribeRunner:
        def __init__(self, *, fail_exit: int = 0) -> None:
            self.fail_exit = fail_exit
            self.calls: list[tuple[str, ...]] = []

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
            if self.fail_exit != 0:
                res = CommandResult(
                    args=argv, returncode=self.fail_exit, stdout="", stderr="asr err"
                )
                if check:
                    raise CommandExecutionError(res)
                return res
            if "--files-json" in argv:
                files_json = Path(argv[argv.index("--files-json") + 1])
                files = json.loads(files_json.read_text(encoding="utf-8"))["files"]
                payload = {
                    "engine": "mlx-audio",
                    "transcripts": {path: f"Batch {Path(path).stem}." for path in files},
                }
            else:
                audio_path = argv[argv.index("--audio") + 1]
                payload = {
                    "engine": "mlx-audio",
                    "transcripts": {audio_path: "Clean single utterance."},
                }
            return CommandResult(args=argv, returncode=0, stdout=json.dumps(payload), stderr="")

    batch_runner = _FakeTranscribeRunner()
    batch_code = main(
        [
            "transcribe-mlx",
            "--input-dir",
            str(clips_dir),
            "--python",
            "/fake/mlx/python",
        ],
        runner=batch_runner,
    )
    assert batch_code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "Transcribed 2 file(s)" in captured.out
    assert (clips_dir / "clip_0001.txt").read_text(encoding="utf-8") == "Batch clip_0001.\n"

    # Single-file --audio prints ONLY the transcript to stdout (curate --transcribe-cmd).
    single_runner = _FakeTranscribeRunner()
    single_code = main(
        ["transcribe-mlx", "--audio", str(clip1), "--python", "/fake/mlx/python"],
        runner=single_runner,
    )
    assert single_code == 0
    single_captured = capsys.readouterr()
    assert single_captured.err == ""
    assert single_captured.out == "Clean single utterance.\n"

    # Verify CommandTranscriber round-trip using a runner that dispatches into CLI main
    class _CliDispatchRunner:
        def run(
            self,
            args: Sequence[str],
            *,
            cwd: str | os.PathLike[str] | None = None,
            env: Mapping[str, str] | None = None,
            check: bool = True,
            timeout: float | None = None,
        ) -> CommandResult:
            del cwd, env, check, timeout
            argv = tuple(args)
            assert argv[0] == "qwen3-tts-ft"
            code = main(list(argv[1:]), runner=_FakeTranscribeRunner())
            out = capsys.readouterr()
            return CommandResult(args=argv, returncode=code, stdout=out.out, stderr=out.err)

    transcriber = CommandTranscriber(
        "qwen3-tts-ft transcribe-mlx --audio {audio}",
        runner=_CliDispatchRunner(),
    )
    assert transcriber.transcribe(clip1) == "Clean single utterance."

    # Flag validation and worker failure paths
    assert main(["transcribe-mlx"]) == 1
    assert capsys.readouterr().err != ""

    assert main(["transcribe-mlx", "--input-dir", str(clips_dir), "--audio", str(clip1)]) == 1
    assert capsys.readouterr().err != ""

    fail_code = main(
        ["transcribe-mlx", "--audio", str(clip1)],
        runner=_FakeTranscribeRunner(fail_exit=3),
    )
    assert fail_code == 1
    assert "asr err" in capsys.readouterr().err


def test_cli_does_not_import_forbidden_ml_modules() -> None:
    forbidden = {"torch", "qwen_tts", "mlx", "mlx_audio", "mlx_whisper"}
    assert forbidden.isdisjoint(sys.modules)
