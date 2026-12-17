"""Offline unit tests for scripts/setup-cuda.sh, qwen3_tts_ft.cuda, and eval_worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from qwen3_tts_ft import (
    CommandExecutionError,
    CommandResult,
    ConfigError,
    SubprocessRunner,
    VoiceRunConfig,
    cuda,
    eval_worker,
)
from qwen3_tts_ft.config import DEFAULT_BASE_MODEL, DEFAULT_TOKENIZER_MODEL

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_CUDA_SH = REPO_ROOT / "scripts" / "setup-cuda.sh"


class FakeRunner:
    """Deterministic fake CommandRunner recording invocations and returning scripted results."""

    def __init__(
        self,
        handler: Callable[[tuple[str, ...], bool], CommandResult],
    ) -> None:
        self._handler = handler
        self.calls: list[tuple[tuple[str, ...], bool]] = []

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
        self.calls.append((argv, check))
        result = self._handler(argv, check)
        if check and result.returncode != 0:
            raise CommandExecutionError(result)
        return result


def _make_qwen_repo(root: Path) -> Path:
    repo = root / "Qwen3-TTS"
    finetuning = repo / "finetuning"
    finetuning.mkdir(parents=True)
    (finetuning / "prepare_data.py").write_text("# stub prepare_data\n", encoding="utf-8")
    (finetuning / "sft_12hz.py").write_text("# stub sft_12hz\n", encoding="utf-8")
    return repo


def _valid_probe_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "python_version": "3.12.8",
        "python_version_info": [3, 12],
        "torch_available": True,
        "torch_version": "2.7.0+cu128",
        "cuda_version": "12.8",
        "qwen_tts_available": True,
        "qwen_tts_version": "0.1.0",
        "cuda_available": True,
        "device_count": 1,
        "gpu_name": "NVIDIA RTX PRO 6000",
        "vram_gb": 96.0,
        "matmul_ok": True,
        "error": None,
    }
    payload.update(overrides)
    return payload


def test_cuda_and_eval_worker_do_not_import_gpu_or_mlx_modules() -> None:
    for forbidden in ("torch", "qwen_tts", "mlx", "mlx_audio", "flash_attn"):
        assert forbidden not in sys.modules


def test_setup_cuda_script_syntax_executable_and_no_personal_paths() -> None:
    assert SETUP_CUDA_SH.is_file()
    assert os.access(SETUP_CUDA_SH, os.X_OK)

    content = SETUP_CUDA_SH.read_text(encoding="utf-8")
    assert "/Users/" not in content
    assert "/home/" not in content

    syntax_check = subprocess.run(
        ["bash", "-n", str(SETUP_CUDA_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax_check.returncode == 0, syntax_check.stderr


def test_setup_cuda_dry_run_defaults_and_env_overrides(tmp_path: Path) -> None:
    dry_default = subprocess.run(
        ["bash", str(SETUP_CUDA_SH), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_default.returncode == 0, dry_default.stderr
    out = dry_default.stdout
    assert "/Users/" not in out
    assert "/home/" not in out
    assert ".venv-cuda" in out
    assert "https://download.pytorch.org/whl/cu128" in out
    assert "qwen-tts" in out
    assert "https://github.com/QwenLM/Qwen3-TTS.git" in out
    assert "vendor/Qwen3-TTS" in out
    assert "finetuning/prepare_data.py" in out
    assert "finetuning/sft_12hz.py" in out

    custom_venv = tmp_path / "custom-cuda-venv"
    custom_repo = tmp_path / "custom-qwen-repo"
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VENV": str(custom_venv),
            "PYTORCH_CUDA_INDEX_URL": "https://mirror.example.invalid/whl/cu128",
            "QWEN3_TTS_REPO_DIR": str(custom_repo),
            "QWEN3_TTS_REF": "v1.2.3",
            "QWEN3_TTS_REPO_URL": "https://git.example.invalid/Qwen3-TTS.git",
        }
    )
    dry_override = subprocess.run(
        ["bash", str(SETUP_CUDA_SH), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_override.returncode == 0, dry_override.stderr
    assert str(custom_venv) in dry_override.stdout
    assert str(custom_venv / "bin" / "python") in dry_override.stdout
    assert "https://mirror.example.invalid/whl/cu128" in dry_override.stdout
    assert str(custom_repo) in dry_override.stdout
    assert "v1.2.3" in dry_override.stdout
    assert "https://git.example.invalid/Qwen3-TTS.git" in dry_override.stdout
    assert not custom_venv.exists()
    assert not custom_repo.exists()

    bad_arg = subprocess.run(
        ["bash", str(SETUP_CUDA_SH), "--unknown-flag"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_arg.returncode != 0
    assert "unknown argument" in bad_arg.stderr


def test_verify_env_succeeds_and_returns_details(tmp_path: Path) -> None:
    repo = _make_qwen_repo(tmp_path)
    runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(_valid_probe_payload()),
            stderr="",
        )
    )

    result = cuda.verify_env(
        python_executable="/opt/cuda-venv/bin/python",
        qwen3_tts_repo=repo,
        runner=runner,
    )

    assert len(runner.calls) == 1
    assert runner.calls[0][0][0] == "/opt/cuda-venv/bin/python"
    assert runner.calls[0][0][1] == "-c"
    assert result.python_version == "3.12.8"
    assert result.torch_version == "2.7.0+cu128"
    assert result.cuda_version == "12.8"
    assert result.qwen_tts_version == "0.1.0"
    assert result.gpu_name == "NVIDIA RTX PRO 6000"
    assert result.vram_gb == 96.0
    assert result.device_count == 1
    assert result.matmul_ok is True
    assert result.prepare_script == repo / "finetuning" / "prepare_data.py"
    assert result.train_script == repo / "finetuning" / "sft_12hz.py"


@pytest.mark.parametrize(
    ("patch_payload", "expected_fragment"),
    [
        ({"torch_available": False, "torch_version": None}, "PyTorch"),
        ({"qwen_tts_available": False, "qwen_tts_version": None}, "qwen_tts"),
        ({"cuda_available": False, "device_count": 0}, "CUDA"),
        ({"gpu_name": None}, "GPU device name"),
        ({"vram_gb": 0}, "VRAM"),
        ({"matmul_ok": False}, "matmul"),
    ],
)
def test_verify_env_fails_closed_on_probe_failures(
    tmp_path: Path,
    patch_payload: dict[str, object],
    expected_fragment: str,
) -> None:
    repo = _make_qwen_repo(tmp_path)
    payload = _valid_probe_payload(**patch_payload)
    runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )
    )

    with pytest.raises(cuda.CudaPipelineError, match=expected_fragment):
        cuda.verify_env(python_executable="python", qwen3_tts_repo=repo, runner=runner)


def test_verify_env_fails_closed_on_nonzero_invalid_json_or_missing_scripts(tmp_path: Path) -> None:
    repo = _make_qwen_repo(tmp_path)

    nonzero_runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=2,
            stdout="",
            stderr="missing venv python",
        )
    )
    with pytest.raises(cuda.CudaPipelineError, match=r"setup-cuda\.sh"):
        cuda.verify_env(python_executable="python", qwen3_tts_repo=repo, runner=nonzero_runner)

    bad_json_runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=0,
            stdout="not-json{",
            stderr="",
        )
    )
    with pytest.raises(cuda.CudaPipelineError, match="invalid JSON"):
        cuda.verify_env(python_executable="python", qwen3_tts_repo=repo, runner=bad_json_runner)

    (repo / "finetuning" / "sft_12hz.py").unlink()
    ok_probe_runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(_valid_probe_payload()),
            stderr="",
        )
    )
    with pytest.raises(cuda.CudaPipelineError, match=r"sft_12hz\.py"):
        cuda.verify_env(python_executable="python", qwen3_tts_repo=repo, runner=ok_probe_runner)


def test_prepare_dataset_validates_manifest_invokes_prepare_and_verifies_output(
    tmp_path: Path,
) -> None:
    repo = _make_qwen_repo(tmp_path)
    audio1 = tmp_path / "clip_01.wav"
    audio2 = tmp_path / "clip_02.wav"
    ref_wav = tmp_path / "ref.wav"
    for wav in (audio1, audio2, ref_wav):
        wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    raw_jsonl = tmp_path / "train_raw.jsonl"
    raw_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {"audio": str(audio1), "text": "Hello world.", "ref_audio": str(ref_wav)}
                ),
                json.dumps(
                    {"audio": "clip_02.wav", "text": "Second line.", "ref_audio": "ref.wav"}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "prepared" / "train_codes.jsonl"

    def _handler(argv: tuple[str, ...], _check: bool) -> CommandResult:
        out_path = Path(argv[argv.index("--output_jsonl") + 1])
        out_path.write_text('{"audio_codes":[1,2,3]}\n', encoding="utf-8")
        return CommandResult(args=argv, returncode=0, stdout="ok", stderr="")

    runner = FakeRunner(_handler)
    cfg = VoiceRunConfig(speaker_name="voice_a", tokenizer_model="Custom/Tokenizer-12Hz")

    res = cuda.prepare_dataset(
        raw_jsonl,
        out_jsonl,
        config=cfg,
        device="cuda:1",
        python_executable="cuda-py",
        qwen3_tts_repo=repo,
        runner=runner,
    )

    assert len(runner.calls) == 1
    argv = runner.calls[0][0]
    assert argv == (
        "cuda-py",
        str(repo / "finetuning" / "prepare_data.py"),
        "--device",
        "cuda:1",
        "--tokenizer_model_path",
        "Custom/Tokenizer-12Hz",
        "--input_jsonl",
        str(raw_jsonl),
        "--output_jsonl",
        str(out_jsonl),
    )
    assert res.record_count == 2
    assert res.tokenizer_model == "Custom/Tokenizer-12Hz"
    assert res.device == "cuda:1"

    # Default tokenizer fallback when config is None
    out_jsonl_default = tmp_path / "prepared" / "default_codes.jsonl"
    res_default = cuda.prepare_dataset(
        raw_jsonl,
        out_jsonl_default,
        python_executable="cuda-py",
        qwen3_tts_repo=repo,
        runner=runner,
    )
    assert res_default.tokenizer_model == DEFAULT_TOKENIZER_MODEL


@pytest.mark.parametrize(
    "bad_manifest_builder",
    [
        lambda p, _w: None,  # missing file
        lambda p, _w: p.write_text("", encoding="utf-8"),
        lambda p, _w: p.write_text("{not json\n", encoding="utf-8"),
        lambda p, _w: p.write_text('["not-an-object"]\n', encoding="utf-8"),
        lambda p, w: p.write_text(
            json.dumps({"audio": "", "text": "hi", "ref_audio": str(w)}) + "\n",
            encoding="utf-8",
        ),
        lambda p, w: p.write_text(
            json.dumps({"audio": str(w), "text": "   ", "ref_audio": str(w)}) + "\n",
            encoding="utf-8",
        ),
        lambda p, w: p.write_text(
            json.dumps({"audio": str(w), "text": "hi", "ref_audio": ""}) + "\n",
            encoding="utf-8",
        ),
        lambda p, w: p.write_text(
            json.dumps({"audio": str(p.parent / "missing.wav"), "text": "hi", "ref_audio": str(w)})
            + "\n",
            encoding="utf-8",
        ),
    ],
)
def test_prepare_dataset_rejects_bad_manifest_before_running_subprocess(
    tmp_path: Path,
    bad_manifest_builder: Callable[[Path, Path], object],
) -> None:
    repo = _make_qwen_repo(tmp_path)
    wav = tmp_path / "existing.wav"
    wav.write_bytes(b"RIFF")
    manifest = tmp_path / "bad.jsonl"
    bad_manifest_builder(manifest, wav)

    runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=0, stdout="", stderr="")
    )
    with pytest.raises(cuda.CudaPipelineError):
        cuda.prepare_dataset(
            manifest,
            tmp_path / "out.jsonl",
            python_executable="cuda-py",
            qwen3_tts_repo=repo,
            runner=runner,
        )
    assert runner.calls == []


def test_prepare_dataset_fails_closed_on_nonzero_or_missing_or_empty_output(tmp_path: Path) -> None:
    repo = _make_qwen_repo(tmp_path)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF")
    manifest = tmp_path / "raw.jsonl"
    manifest.write_text(
        json.dumps({"audio": str(wav), "text": "Valid text", "ref_audio": str(wav)}) + "\n",
        encoding="utf-8",
    )

    fail_runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=4, stdout="", stderr="OOM")
    )
    with pytest.raises(CommandExecutionError) as exc_info:
        cuda.prepare_dataset(
            manifest,
            tmp_path / "out_fail.jsonl",
            python_executable="cuda-py",
            qwen3_tts_repo=repo,
            runner=fail_runner,
        )
    assert exc_info.value.result.returncode == 4

    noop_runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=0, stdout="", stderr="")
    )
    with pytest.raises(cuda.CudaPipelineError, match="was not created"):
        cuda.prepare_dataset(
            manifest,
            tmp_path / "out_missing.jsonl",
            python_executable="cuda-py",
            qwen3_tts_repo=repo,
            runner=noop_runner,
        )

    def _write_empty(argv: tuple[str, ...], _check: bool) -> CommandResult:
        out_path = Path(argv[argv.index("--output_jsonl") + 1])
        out_path.write_text("", encoding="utf-8")
        return CommandResult(args=argv, returncode=0, stdout="", stderr="")

    empty_runner = FakeRunner(_write_empty)
    with pytest.raises(cuda.CudaPipelineError, match="empty"):
        cuda.prepare_dataset(
            manifest,
            tmp_path / "out_empty.jsonl",
            python_executable="cuda-py",
            qwen3_tts_repo=repo,
            runner=empty_runner,
        )


def test_train_model_constructs_exact_args_and_writes_metadata_on_success(tmp_path: Path) -> None:
    repo = _make_qwen_repo(tmp_path)
    train_jsonl = tmp_path / "train_codes.jsonl"
    train_jsonl.write_text('{"audio_codes":[1,2]}\n', encoding="utf-8")
    out_dir = tmp_path / "checkpoints"

    runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=0, stdout="done", stderr="")
    )
    cfg = VoiceRunConfig(
        speaker_name="narrator",
        base_model=DEFAULT_BASE_MODEL,
        batch_size=2,
        learning_rate=2e-6,
        num_epochs=10,
        grad_accum=4,
    )

    res = cuda.train_model(
        train_jsonl,
        out_dir,
        config=cfg,
        lr=1.5e-5,
        num_epochs=6,
        extra_args=("--save_every", "1"),
        python_executable="cuda-py",
        qwen3_tts_repo=repo,
        runner=runner,
    )

    assert len(runner.calls) == 1
    argv = runner.calls[0][0]
    assert argv == (
        "cuda-py",
        str(repo / "finetuning" / "sft_12hz.py"),
        "--init_model_path",
        DEFAULT_BASE_MODEL,
        "--output_model_path",
        str(out_dir),
        "--train_jsonl",
        str(train_jsonl),
        "--batch_size",
        "2",
        "--lr",
        repr(1.5e-5),
        "--num_epochs",
        "6",
        "--speaker_name",
        "narrator",
        "--save_every",
        "1",
    )
    assert "--grad_accum" not in argv
    assert res.exit_code == 0
    assert res.metadata_path == out_dir / "run_metadata.json"

    meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
    assert meta["status"] == "succeeded"
    assert meta["exit_code"] == 0
    assert meta["command"] == list(argv)
    assert meta["started_at"]
    assert meta["finished_at"]
    assert meta["config"]["speaker_name"] == "narrator"
    assert meta["config"]["learning_rate"] == 1.5e-5
    assert meta["config"]["num_epochs"] == 6
    assert meta["extra_args"] == ["--save_every", "1"]


def test_train_model_writes_metadata_and_raises_on_failure(tmp_path: Path) -> None:
    repo = _make_qwen_repo(tmp_path)
    train_jsonl = tmp_path / "train_codes.jsonl"
    train_jsonl.write_text('{"audio_codes":[1]}\n', encoding="utf-8")
    out_dir = tmp_path / "failed_run"

    fail_runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=17, stdout="", stderr="CUDA OOM")
    )

    with pytest.raises(CommandExecutionError) as exc_info:
        cuda.train_model(
            train_jsonl,
            out_dir,
            speaker_name="narrator",
            python_executable="cuda-py",
            qwen3_tts_repo=repo,
            runner=fail_runner,
        )

    assert exc_info.value.result.returncode == 17
    meta_path = out_dir / "run_metadata.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert meta["exit_code"] == 17
    assert meta["started_at"]
    assert meta["finished_at"]
    assert meta["config"]["speaker_name"] == "narrator"


def test_train_model_validates_inputs_before_running(tmp_path: Path) -> None:
    repo = _make_qwen_repo(tmp_path)
    train_jsonl = tmp_path / "train_codes.jsonl"
    runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=0, stdout="", stderr="")
    )

    # Missing train_jsonl
    with pytest.raises(cuda.CudaPipelineError, match="does not exist"):
        cuda.train_model(
            train_jsonl,
            tmp_path / "out",
            speaker_name="narrator",
            python_executable="cuda-py",
            qwen3_tts_repo=repo,
            runner=runner,
        )

    # Missing sft_12hz.py
    train_jsonl.write_text('{"audio_codes":[1]}\n', encoding="utf-8")
    (repo / "finetuning" / "sft_12hz.py").unlink()
    with pytest.raises(cuda.CudaPipelineError, match=r"sft_12hz\.py"):
        cuda.train_model(
            train_jsonl,
            tmp_path / "out",
            speaker_name="narrator",
            python_executable="cuda-py",
            qwen3_tts_repo=repo,
            runner=runner,
        )

    # Invalid speaker rejected via ConfigError
    with pytest.raises(ConfigError):
        cuda.train_model(
            train_jsonl,
            tmp_path / "out",
            speaker_name="bad speaker",
            python_executable="cuda-py",
            qwen3_tts_repo=repo,
            runner=runner,
        )
    assert runner.calls == []


def test_eval_epochs_sorts_numerically_generates_report_and_supports_default_prompts(
    tmp_path: Path,
) -> None:
    ckpt_root = tmp_path / "checkpoints"
    for name in ("checkpoint-epoch-10", "checkpoint-epoch-2", "checkpoint-epoch-0", "notes.txt"):
        target = ckpt_root / name
        if name.endswith(".txt"):
            ckpt_root.mkdir(parents=True, exist_ok=True)
            target.write_text("ignore", encoding="utf-8")
        else:
            target.mkdir(parents=True, exist_ok=True)
    (ckpt_root / "checkpoint-epoch-notanint").mkdir(parents=True, exist_ok=True)

    eval_out = tmp_path / "eval_out"

    def _handler(argv: tuple[str, ...], _check: bool) -> CommandResult:
        out_dir = Path(argv[argv.index("--output-dir") + 1])
        prompt_count = sum(1 for token in argv if token == "--prompt")
        for idx in range(1, prompt_count + 1):
            (out_dir / f"prompt_{idx:02d}.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
        return CommandResult(args=argv, returncode=0, stdout="{}", stderr="")

    runner = FakeRunner(_handler)
    res = cuda.eval_epochs(
        ckpt_root,
        eval_out,
        speaker_name="speaker_x",
        python_executable="cuda-py",
        runner=runner,
    )

    assert [entry.epoch for entry in res.epochs] == [0, 2, 10]
    assert res.prompts == cuda.DEFAULT_EVAL_PROMPTS
    assert len(runner.calls) == 3
    for entry in res.epochs:
        assert len(entry.wav_files) == len(cuda.DEFAULT_EVAL_PROMPTS)
        assert entry.command[1] == str(cuda.EVAL_WORKER_PATH)
        assert "--speaker" in entry.command

    report = json.loads(res.report_path.read_text(encoding="utf-8"))
    assert report["speaker_name"] == "speaker_x"
    assert [item["epoch"] for item in report["epochs"]] == [0, 2, 10]
    assert report["prompts"] == list(cuda.DEFAULT_EVAL_PROMPTS)


def test_eval_epochs_fails_closed_on_missing_checkpoints_nonzero_missing_or_empty_wav(
    tmp_path: Path,
) -> None:
    empty_ckpts = tmp_path / "empty_ckpts"
    empty_ckpts.mkdir()
    runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=0, stdout="", stderr="")
    )
    with pytest.raises(cuda.CudaPipelineError, match="No checkpoint-epoch-"):
        cuda.eval_epochs(
            empty_ckpts,
            tmp_path / "eval_none",
            speaker_name="voice_a",
            python_executable="cuda-py",
            runner=runner,
        )

    ckpts = tmp_path / "ckpts"
    (ckpts / "checkpoint-epoch-1").mkdir(parents=True)

    fail_runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=5, stdout="", stderr="synth err")
    )
    with pytest.raises(CommandExecutionError):
        cuda.eval_epochs(
            ckpts,
            tmp_path / "eval_fail",
            speaker_name="voice_a",
            prompts=("Hello",),
            python_executable="cuda-py",
            runner=fail_runner,
        )

    missing_wav_runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=0, stdout="", stderr="")
    )
    with pytest.raises(cuda.CudaPipelineError, match="missing"):
        cuda.eval_epochs(
            ckpts,
            tmp_path / "eval_missing_wav",
            speaker_name="voice_a",
            prompts=("Hello",),
            python_executable="cuda-py",
            runner=missing_wav_runner,
        )

    def _write_zero_byte_wav(argv: tuple[str, ...], _check: bool) -> CommandResult:
        out_dir = Path(argv[argv.index("--output-dir") + 1])
        (out_dir / "prompt_01.wav").write_bytes(b"")
        return CommandResult(args=argv, returncode=0, stdout="", stderr="")

    zero_wav_runner = FakeRunner(_write_zero_byte_wav)
    with pytest.raises(cuda.CudaPipelineError, match="empty WAV"):
        cuda.eval_epochs(
            ckpts,
            tmp_path / "eval_empty_wav",
            speaker_name="voice_a",
            prompts=("Hello",),
            python_executable="cuda-py",
            runner=zero_wav_runner,
        )


def test_eval_worker_help_and_lazy_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = SubprocessRunner()
    help_res = runner.run([sys.executable, str(cuda.EVAL_WORKER_PATH), "--help"])
    assert help_res.returncode == 0
    assert "--checkpoint" in help_res.stdout
    assert "--speaker" in help_res.stdout
    assert "--output-dir" in help_res.stdout

    # Confirm importing eval_worker did not touch torch or qwen_tts
    assert "torch" not in sys.modules
    assert "qwen_tts" not in sys.modules

    ckpt_dir = tmp_path / "checkpoint-epoch-1"
    ckpt_dir.mkdir()
    out_dir = tmp_path / "wavs"

    recorded_calls: list[tuple[str, str, str]] = []

    class _FakeModel:
        @classmethod
        def from_pretrained(cls, path: str, *, device_map: str, dtype: object) -> _FakeModel:
            recorded_calls.append(("from_pretrained", path, f"{device_map}:{dtype}"))
            return cls()

        def generate_custom_voice(
            self,
            *,
            text: str,
            language: str,
            speaker: str,
        ) -> tuple[list[list[float]], int]:
            recorded_calls.append(("generate", text, f"{language}:{speaker}"))
            return ([[0.0, 0.1, -0.1, 0.0]], 24000)

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16-sentinel"  # type: ignore[attr-defined]
    fake_qwen_tts = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = _FakeModel  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)

    exit_code = eval_worker.main(
        [
            "--checkpoint",
            str(ckpt_dir),
            "--speaker",
            "voice_alpha",
            "--output-dir",
            str(out_dir),
            "--prompt",
            "First test prompt.",
            "--prompt",
            "Second test prompt.",
        ]
    )

    assert exit_code == 0
    wav1 = out_dir / "prompt_01.wav"
    wav2 = out_dir / "prompt_02.wav"
    assert wav1.is_file() and wav1.stat().st_size > 0
    assert wav2.is_file() and wav2.stat().st_size > 0
    assert recorded_calls[0] == ("from_pretrained", str(ckpt_dir), "cuda:0:bf16-sentinel")
    assert recorded_calls[1] == ("generate", "First test prompt.", "English:voice_alpha")
    assert recorded_calls[2] == ("generate", "Second test prompt.", "English:voice_alpha")
