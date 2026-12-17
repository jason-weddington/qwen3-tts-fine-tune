"""Offline unit tests for setup-cuda.sh, qwen3_tts_ft.cuda, eval_worker, and train_worker."""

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
    train_worker,
)
from qwen3_tts_ft.config import DEFAULT_BASE_MODEL, DEFAULT_TOKENIZER_MODEL

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_CUDA_SH = REPO_ROOT / "scripts" / "setup-cuda.sh"
SETUP_MPS_SH = REPO_ROOT / "scripts" / "setup-mps.sh"


class FakeRunner:
    """Deterministic fake CommandRunner recording invocations and returning scripted results."""

    def __init__(
        self,
        handler: Callable[[tuple[str, ...], bool], CommandResult],
    ) -> None:
        self._handler = handler
        self.calls: list[tuple[tuple[str, ...], bool]] = []
        self.envs: list[dict[str, str] | None] = []

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> CommandResult:
        del cwd, timeout
        argv = tuple(args)
        self.calls.append((argv, check))
        self.envs.append(dict(env) if env is not None else None)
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
    for forbidden in (
        "accelerate",
        "torch",
        "qwen_tts",
        "mlx",
        "mlx_audio",
        "flash_attn",
        "huggingface_hub",
    ):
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

    pip_qwen_lines = [
        line
        for line in out.splitlines()
        if "uv pip install" in line and "qwen-tts" in line and "accelerate" in line
    ]
    assert len(pip_qwen_lines) == 1
    assert "tensorboard" in pip_qwen_lines[0].split()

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


def test_cuda_probe_script_redirects_noisy_import_stdout_to_stderr(tmp_path: Path) -> None:
    fake_site = tmp_path / "fake_site"
    fake_site.mkdir()
    (fake_site / "torch.py").write_text(
        """
import types

print("noisy torch stdout warning")
__version__ = "2.11.0+cu128"
bfloat16 = "bf16"
version = types.SimpleNamespace(cuda="12.8")


class _FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def __matmul__(self, _other):
        return _FakeTensor((16, 16))


class _Cuda:
    @staticmethod
    def is_available():
        print("noisy cuda init stdout")
        return True

    @staticmethod
    def device_count():
        return 1

    @staticmethod
    def get_device_properties(_index):
        return types.SimpleNamespace(name="Fake RTX 5090", total_memory=32 * (1024 ** 3))

    @staticmethod
    def synchronize():
        return None


cuda = _Cuda()


def randn(shape, **_kwargs):
    return _FakeTensor(shape)
""".lstrip(),
        encoding="utf-8",
    )
    (fake_site / "qwen_tts.py").write_text(
        """
print("sox warning: binary not found on PATH")
print("flash-attn warning: falling back")
__version__ = "0.1.1"
""".lstrip(),
        encoding="utf-8",
    )

    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{fake_site}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(fake_site)
    )
    result = SubprocessRunner().run(
        [sys.executable, "-c", cuda._CUDA_PROBE_SCRIPT],
        env=env,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    stdout_lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert len(stdout_lines) == 1
    assert "sox warning" not in result.stdout
    assert "flash-attn warning" not in result.stdout
    assert "noisy torch stdout warning" in result.stderr
    assert "noisy cuda init stdout" in result.stderr
    assert "sox warning: binary not found on PATH" in result.stderr
    assert "flash-attn warning: falling back" in result.stderr

    parsed = json.loads(result.stdout)
    assert parsed["torch_available"] is True
    assert parsed["torch_version"] == "2.11.0+cu128"
    assert parsed["cuda_version"] == "12.8"
    assert parsed["qwen_tts_available"] is True
    assert parsed["qwen_tts_version"] == "0.1.1"
    assert parsed["cuda_available"] is True
    assert parsed["device_count"] == 1
    assert parsed["gpu_name"] == "Fake RTX 5090"
    assert parsed["vram_gb"] == 32.0
    assert parsed["matmul_ok"] is True
    assert parsed["error"] is None


def test_verify_env_accepts_leading_warning_lines_and_fails_closed_on_bad_json(
    tmp_path: Path,
) -> None:
    repo = _make_qwen_repo(tmp_path)
    noisy_stdout = (
        "WARNING: sox executable not found\n"
        "WARNING: flash-attn not installed\n"
        f"{json.dumps(_valid_probe_payload())}\n"
    )
    noisy_runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=0,
            stdout=noisy_stdout,
            stderr="",
        )
    )
    result = cuda.verify_env(
        python_executable="cuda-py",
        qwen3_tts_repo=repo,
        runner=noisy_runner,
    )
    assert result.gpu_name == "NVIDIA RTX PRO 6000"
    assert result.matmul_ok is True

    valid_line = json.dumps(_valid_probe_payload())
    for bad_stdout, expected_err in (
        ("", "invalid JSON"),
        ("   \n\n", "invalid JSON"),
        ("warning line\n{broken json\n", "invalid JSON"),
        (f"{valid_line}\ntrailing garbage\n", "invalid JSON"),
        (f"{valid_line} trailing garbage", "invalid JSON"),
        ("[1, 2, 3]\n", "instead of a JSON object"),
        ("warning line\n[1, 2, 3]\n", "instead of a JSON object"),
        ('warning line\n"plain-string"\n', "instead of a JSON object"),
    ):
        bad_runner = FakeRunner(
            lambda argv, _check, out=bad_stdout: CommandResult(
                args=argv,
                returncode=0,
                stdout=out,
                stderr="",
            )
        )
        with pytest.raises(cuda.CudaPipelineError, match=expected_err):
            cuda.verify_env(python_executable="cuda-py", qwen3_tts_repo=repo, runner=bad_runner)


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
    assert cuda.TRAIN_WORKER_PATH.is_file()
    argv = runner.calls[0][0]
    assert argv == (
        "cuda-py",
        str(cuda.TRAIN_WORKER_PATH),
        "--train-script",
        str(repo / "finetuning" / "sft_12hz.py"),
        "--",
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


def test_train_worker_help_keeps_gpu_and_hf_imports_lazy() -> None:
    runner = SubprocessRunner()
    help_res = runner.run([sys.executable, str(cuda.TRAIN_WORKER_PATH), "--help"])
    assert help_res.returncode == 0
    assert "--train-script" in help_res.stdout

    probe_code = """
import sys
from qwen3_tts_ft import train_worker

try:
    train_worker.main(["--help"])
except SystemExit as exc:
    assert exc.code == 0

forbidden = (
    "accelerate",
    "torch",
    "qwen_tts",
    "flash_attn",
    "huggingface_hub",
    "mlx",
    "mlx_audio",
)
loaded = [name for name in forbidden if name in sys.modules]
assert not loaded, f"unexpected lazy imports loaded: {loaded}"
""".strip()
    lazy_res = runner.run([sys.executable, "-c", probe_code])
    assert lazy_res.returncode == 0, lazy_res.stderr


def test_train_worker_local_dir_passthrough_skips_snapshot_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_model_dir = tmp_path / "local-model"
    local_model_dir.mkdir()
    captured_path = tmp_path / "captured.json"
    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text(
        f"""
import json
import sys
from pathlib import Path

Path({str(captured_path)!r}).write_text(json.dumps(sys.argv), encoding="utf-8")
""".lstrip(),
        encoding="utf-8",
    )

    snapshot_calls: list[str] = []
    fake_hf = types.ModuleType("huggingface_hub")

    def _forbid_snapshot(repo_id: str) -> str:
        snapshot_calls.append(repo_id)
        raise AssertionError("snapshot_download must not be called for local directories")

    fake_hf.snapshot_download = _forbid_snapshot  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    exit_code = train_worker.main(
        [
            "--train-script",
            str(train_script),
            "--",
            "--init_model_path",
            "Qwen/ShouldBeOverridden",
            "--init_model_path",
            str(local_model_dir),
            "--speaker_name",
            "narrator",
        ]
    )

    assert exit_code == 0
    assert snapshot_calls == []
    recorded_argv = json.loads(captured_path.read_text(encoding="utf-8"))
    assert recorded_argv == [
        str(train_script.resolve()),
        "--init_model_path",
        "Qwen/ShouldBeOverridden",
        "--init_model_path",
        str(local_model_dir),
        "--speaker_name",
        "narrator",
    ]


@pytest.mark.parametrize("use_equals", [False, True])
@pytest.mark.parametrize("use_separator", [True, False])
def test_train_worker_resolves_hf_repo_id_with_last_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_equals: bool,
    use_separator: bool,
) -> None:
    resolved_dir = tmp_path / "hf_snapshot"
    resolved_dir.mkdir()
    captured_path = tmp_path / "captured.json"
    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text(
        f"""
import json
import sys
from pathlib import Path

Path({str(captured_path)!r}).write_text(json.dumps(sys.argv), encoding="utf-8")
""".lstrip(),
        encoding="utf-8",
    )

    snapshot_calls: list[str] = []
    fake_hf = types.ModuleType("huggingface_hub")

    def _fake_snapshot(repo_id: str) -> str:
        snapshot_calls.append(repo_id)
        return str(resolved_dir)

    fake_hf.snapshot_download = _fake_snapshot  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    argv: list[str] = ["--train-script", str(train_script)]
    if use_separator:
        argv.append("--")
    argv.extend(["--init_model_path", "First/Model-To-Ignore"])
    if use_equals:
        argv.append("--init_model_path=Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    else:
        argv.extend(["--init_model_path", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"])
    argv.extend(["--num_epochs", "3"])

    exit_code = train_worker.main(argv)

    assert exit_code == 0
    assert snapshot_calls == ["Qwen/Qwen3-TTS-12Hz-1.7B-Base"]
    recorded_argv = json.loads(captured_path.read_text(encoding="utf-8"))
    assert recorded_argv[0] == str(train_script.resolve())
    assert recorded_argv[1:3] == ["--init_model_path", "First/Model-To-Ignore"]
    if use_equals:
        assert recorded_argv[3] == f"--init_model_path={resolved_dir}"
        assert recorded_argv[4:] == ["--num_epochs", "3"]
    else:
        assert recorded_argv[3:5] == ["--init_model_path", str(resolved_dir)]
        assert recorded_argv[5:] == ["--num_epochs", "3"]


def test_train_worker_sdpa_fallback_when_flash_attn_absent_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    helper_name = "_train_worker_sibling_helper"
    (tmp_path / f"{helper_name}.py").write_text("SIBLING_VALUE = 'loaded-ok'\n", encoding="utf-8")

    observed_impls: list[object] = []

    class _FakeQwenModel:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: object) -> str:
            del cls
            observed_impls.append((path, kwargs.get("attn_implementation")))
            return "model"

    original_descriptor = _FakeQwenModel.__dict__["from_pretrained"]
    fake_qwen_tts = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = _FakeQwenModel  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)
    monkeypatch.setitem(sys.modules, "flash_attn", None)  # type: ignore[arg-type]

    captured_sibling: list[str] = []
    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text(
        f"""
import {helper_name}
from qwen_tts import Qwen3TTSModel

assert {helper_name}.SIBLING_VALUE == "loaded-ok"
Qwen3TTSModel.from_pretrained({str(model_dir)!r}, attn_implementation="flash_attention_2")
Qwen3TTSModel.from_pretrained({str(model_dir)!r}, attn_implementation="eager")
Qwen3TTSModel.from_pretrained({str(model_dir)!r})
""".lstrip(),
        encoding="utf-8",
    )

    sentinel_argv = ["original_prog", "--keep"]
    monkeypatch.setattr(sys, "argv", list(sentinel_argv))
    original_path = list(sys.path)
    try:
        exit_code = train_worker.main(
            [
                "--train-script",
                str(train_script),
                "--",
                "--init_model_path",
                str(model_dir),
            ]
        )
        captured_sibling.append(str(sys.modules.get(helper_name) is not None))
    finally:
        sys.modules.pop(helper_name, None)

    assert exit_code == 0
    assert captured_sibling == ["True"]
    assert observed_impls == [
        (str(model_dir), "sdpa"),
        (str(model_dir), "eager"),
        (str(model_dir), None),
    ]
    assert _FakeQwenModel.__dict__["from_pretrained"] is original_descriptor
    assert sys.argv == sentinel_argv
    assert sys.path == original_path


def test_train_worker_preserves_flash_attention_2_when_flash_attn_importable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    observed_impls: list[object] = []

    class _FakeQwenModel:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: object) -> str:
            del cls
            observed_impls.append((path, kwargs.get("attn_implementation")))
            return "model"

    original_descriptor = _FakeQwenModel.__dict__["from_pretrained"]
    fake_qwen_tts = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = _FakeQwenModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text(
        f"""
from qwen_tts import Qwen3TTSModel

Qwen3TTSModel.from_pretrained({str(model_dir)!r}, attn_implementation="flash_attention_2")
""".lstrip(),
        encoding="utf-8",
    )

    exit_code = train_worker.main(
        [
            "--train-script",
            str(train_script),
            "--",
            "--init_model_path",
            str(model_dir),
        ]
    )

    assert exit_code == 0
    assert observed_impls == [(str(model_dir), "flash_attention_2")]
    assert _FakeQwenModel.__dict__["from_pretrained"] is original_descriptor


def test_train_worker_fails_closed_and_propagates_system_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot_called = False
    fake_hf = types.ModuleType("huggingface_hub")

    def _unexpected_snapshot(repo_id: str) -> str:
        nonlocal snapshot_called
        snapshot_called = True
        return repo_id

    fake_hf.snapshot_download = _unexpected_snapshot  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    missing_script = tmp_path / "does_not_exist.py"
    missing_code = train_worker.main(
        [
            "--train-script",
            str(missing_script),
            "--",
            "--init_model_path",
            "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        ]
    )
    assert missing_code != 0
    assert snapshot_called is False
    assert "does not exist" in capsys.readouterr().err

    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text("import sys\nsys.exit(7)\n", encoding="utf-8")

    fake_hf_missing_dir = types.ModuleType("huggingface_hub")
    fake_hf_missing_dir.snapshot_download = lambda _repo_id: str(tmp_path / "not-created")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_missing_dir)

    bad_snapshot_code = train_worker.main(
        [
            "--train-script",
            str(train_script),
            "--",
            "--init_model_path",
            "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        ]
    )
    assert bad_snapshot_code != 0
    assert "not an existing directory" in capsys.readouterr().err

    empty_init_code = train_worker.main(
        [
            "--train-script",
            str(train_script),
            "--",
            "--init_model_path=",
        ]
    )
    assert empty_init_code != 0
    assert "must not be empty" in capsys.readouterr().err

    local_dir = tmp_path / "local"
    local_dir.mkdir()
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
    exit_code = train_worker.main(
        [
            "--train-script",
            str(train_script),
            "--",
            "--init_model_path",
            str(local_dir),
        ]
    )
    assert exit_code == 7


def test_train_worker_accelerator_project_dir_fallback_and_passthrough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "checkpoints"
    explicit_dir = tmp_path / "explicit-logs"
    sentinel_config = object()
    recorded_kwargs: list[dict[str, object]] = []

    class _FakeAccelerator:
        def __init__(self, **kwargs: object) -> None:
            recorded_kwargs.append(dict(kwargs))

    original_init = _FakeAccelerator.__dict__["__init__"]
    fake_accelerate = types.ModuleType("accelerate")
    fake_accelerate.Accelerator = _FakeAccelerator  # type: ignore[attr-defined]
    fake_accelerate.SENTINEL_CONFIG = sentinel_config  # type: ignore[attr-defined]
    fake_accelerate.EXPLICIT_DIR = str(explicit_dir)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "accelerate", fake_accelerate)
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text(
        """
import accelerate
from accelerate import Accelerator

Accelerator(gradient_accumulation_steps=4, mixed_precision="bf16", log_with="tensorboard")
Accelerator(log_with=["tensorboard"], project_dir=None, project_config=None)
Accelerator(log_with="tensorboard", project_dir=accelerate.EXPLICIT_DIR)
Accelerator(log_with="tensorboard", project_config=accelerate.SENTINEL_CONFIG)
Accelerator(log_with="tensorboard", project_dir="")
Accelerator(mixed_precision="bf16")
Accelerator(log_with=None)
Accelerator(log_with="")
Accelerator(log_with=[])
""".lstrip(),
        encoding="utf-8",
    )

    exit_code = train_worker.main(
        [
            "--train-script",
            str(train_script),
            "--",
            "--output_model_path",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    expected_logs_dir = str(output_dir / "logs")
    assert recorded_kwargs == [
        {
            "gradient_accumulation_steps": 4,
            "mixed_precision": "bf16",
            "log_with": "tensorboard",
            "project_dir": expected_logs_dir,
        },
        {
            "log_with": ["tensorboard"],
            "project_dir": expected_logs_dir,
            "project_config": None,
        },
        {
            "log_with": "tensorboard",
            "project_dir": str(explicit_dir),
        },
        {
            "log_with": "tensorboard",
            "project_config": sentinel_config,
        },
        {
            "log_with": "tensorboard",
            "project_dir": "",
        },
        {
            "mixed_precision": "bf16",
        },
        {
            "log_with": None,
        },
        {
            "log_with": "",
        },
        {
            "log_with": [],
        },
    ]
    assert _FakeAccelerator.__dict__["__init__"] is original_init


@pytest.mark.parametrize(
    ("extra_argv", "expected_subdir"),
    [
        (["--", "--output_model_path", "{first}", "--output_model_path={second}"], "second"),
        (["--", "--output_model_path={first}", "--output_model_path", "{second}"], "second"),
        (
            [
                "--",
                "--output_model_path",
                "{first}",
                "--",
                "--output_model_path",
                "{second}",
            ],
            "first",
        ),
        (["--", "--flag", "--", "--output_model_path", "{first}"], None),
        (["--output_model_path={first}", "--output_model_path", "{second}"], "second"),
    ],
)
def test_train_worker_output_model_path_last_wins_and_ignores_after_separator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_argv: list[str],
    expected_subdir: str | None,
) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    recorded_kwargs: list[dict[str, object]] = []

    class _FakeAccelerator:
        def __init__(self, **kwargs: object) -> None:
            recorded_kwargs.append(dict(kwargs))

    original_init = _FakeAccelerator.__dict__["__init__"]
    fake_accelerate = types.ModuleType("accelerate")
    fake_accelerate.Accelerator = _FakeAccelerator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "accelerate", fake_accelerate)
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text(
        """
from accelerate import Accelerator

Accelerator(log_with="tensorboard")
""".lstrip(),
        encoding="utf-8",
    )

    formatted_argv = [
        token.format(first=str(first_dir), second=str(second_dir)) for token in extra_argv
    ]
    exit_code = train_worker.main(["--train-script", str(train_script), *formatted_argv])

    assert exit_code == 0
    if expected_subdir is None:
        assert recorded_kwargs == [{"log_with": "tensorboard"}]
    else:
        expected_dir = first_dir if expected_subdir == "first" else second_dir
        assert recorded_kwargs == [
            {"log_with": "tensorboard", "project_dir": str(expected_dir / "logs")}
        ]
    assert _FakeAccelerator.__dict__["__init__"] is original_init


@pytest.mark.parametrize(
    "forwarded_tokens",
    [
        [],
        ["--output_model_path="],
        ["--output_model_path", "   "],
        ["--output_model_path", "{valid}", "--output_model_path="],
        ["--output_model_path", "{valid}", "--output_model_path"],
        ["--output_model_path"],
    ],
)
def test_train_worker_output_model_path_absent_blank_or_dangling_skips_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forwarded_tokens: list[str],
) -> None:
    valid_dir = tmp_path / "valid-out"
    recorded_kwargs: list[dict[str, object]] = []

    class _FakeAccelerator:
        def __init__(self, **kwargs: object) -> None:
            recorded_kwargs.append(dict(kwargs))

    original_init = _FakeAccelerator.__dict__["__init__"]
    fake_accelerate = types.ModuleType("accelerate")
    fake_accelerate.Accelerator = _FakeAccelerator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "accelerate", fake_accelerate)
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text(
        """
from accelerate import Accelerator

Accelerator(log_with="tensorboard")
""".lstrip(),
        encoding="utf-8",
    )

    formatted_tokens = [token.format(valid=str(valid_dir)) for token in forwarded_tokens]
    exit_code = train_worker.main(["--train-script", str(train_script), "--", *formatted_tokens])

    assert exit_code == 0
    assert recorded_kwargs == [{"log_with": "tensorboard"}]
    assert _FakeAccelerator.__dict__["__init__"] is original_init


def test_train_worker_restores_accelerator_init_on_exit_and_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "out"
    recorded_kwargs: list[dict[str, object]] = []

    class _BaseAccelerator:
        def __init__(self, **kwargs: object) -> None:
            recorded_kwargs.append(dict(kwargs))

    class _FakeAccelerator(_BaseAccelerator):
        pass

    assert "__init__" not in _FakeAccelerator.__dict__
    fake_accelerate = types.ModuleType("accelerate")
    fake_accelerate.Accelerator = _FakeAccelerator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "accelerate", fake_accelerate)
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    exit_script = tmp_path / "exit_script.py"
    exit_script.write_text(
        """
import sys
from accelerate import Accelerator

Accelerator(log_with="tensorboard")
sys.exit(3)
""".lstrip(),
        encoding="utf-8",
    )

    exit_code = train_worker.main(
        [
            "--train-script",
            str(exit_script),
            "--",
            "--output_model_path",
            str(output_dir),
        ]
    )
    assert exit_code == 3
    assert recorded_kwargs == [{"log_with": "tensorboard", "project_dir": str(output_dir / "logs")}]
    assert "__init__" not in _FakeAccelerator.__dict__

    recorded_kwargs.clear()
    own_recorded: list[dict[str, object]] = []

    class _OwnInitAccelerator:
        def __init__(self, **kwargs: object) -> None:
            own_recorded.append(dict(kwargs))

    original_own_init = _OwnInitAccelerator.__dict__["__init__"]
    fake_accelerate.Accelerator = _OwnInitAccelerator  # type: ignore[attr-defined]

    boom_script = tmp_path / "boom_script.py"
    boom_script.write_text(
        """
from accelerate import Accelerator

Accelerator(log_with="tensorboard")
raise RuntimeError("boom")
""".lstrip(),
        encoding="utf-8",
    )

    sentinel_argv = ["orig_prog", "--flag"]
    monkeypatch.setattr(sys, "argv", list(sentinel_argv))
    original_path = list(sys.path)

    with pytest.raises(RuntimeError, match="boom"):
        train_worker.main(
            [
                "--train-script",
                str(boom_script),
                "--",
                "--output_model_path",
                str(output_dir),
            ]
        )

    assert own_recorded == [{"log_with": "tensorboard", "project_dir": str(output_dir / "logs")}]
    assert _OwnInitAccelerator.__dict__["__init__"] is original_own_init
    assert sys.argv == sentinel_argv
    assert sys.path == original_path


def test_train_worker_accelerator_fallback_handles_missing_and_transitive_import_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.abc
    import importlib.machinery

    output_dir = tmp_path / "out"
    monkeypatch.setitem(sys.modules, "accelerate", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    assert (
        train_worker._install_accelerator_project_dir_fallback(
            ["--output_model_path", str(output_dir)]
        )
        is None
    )

    plain_script = tmp_path / "plain_script.py"
    plain_script.write_text("VALUE = 1\n", encoding="utf-8")
    exit_code = train_worker.main(
        [
            "--train-script",
            str(plain_script),
            "--",
            "--output_model_path",
            str(output_dir),
        ]
    )
    assert exit_code == 0

    class _TransitiveErrorLoader(importlib.abc.Loader):
        def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
            del spec
            return None

        def exec_module(self, module: types.ModuleType) -> None:
            del module
            raise ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")

    class _TransitiveErrorFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Sequence[str] | None,
            target: types.ModuleType | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            del path, target
            if fullname == "accelerate":
                return importlib.machinery.ModuleSpec("accelerate", _TransitiveErrorLoader())
            return None

    class _FakeQwenModel:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: object) -> str:
            del cls, path, kwargs
            return "model"

    original_from_pretrained = _FakeQwenModel.__dict__["from_pretrained"]
    fake_qwen_tts = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = _FakeQwenModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)
    monkeypatch.setitem(sys.modules, "flash_attn", None)  # type: ignore[arg-type]
    monkeypatch.delitem(sys.modules, "accelerate", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_TransitiveErrorFinder(), *sys.meta_path])

    with pytest.raises(ModuleNotFoundError, match="missing_dep"):
        train_worker._install_accelerator_project_dir_fallback(
            ["--output_model_path", str(output_dir)]
        )

    sentinel_argv = ["orig_prog", "--keep"]
    monkeypatch.setattr(sys, "argv", list(sentinel_argv))
    original_path = list(sys.path)

    with pytest.raises(ModuleNotFoundError, match="missing_dep"):
        train_worker.main(
            [
                "--train-script",
                str(plain_script),
                "--",
                "--output_model_path",
                str(output_dir),
            ]
        )

    assert _FakeQwenModel.__dict__["from_pretrained"] is original_from_pretrained
    assert sys.argv == sentinel_argv
    assert sys.path == original_path


def _valid_mps_probe_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "backend": "mps",
        "python_version": "3.12.8",
        "python_version_info": [3, 12],
        "torch_available": True,
        "torch_version": "2.16.0",
        "cuda_version": None,
        "qwen_tts_available": True,
        "qwen_tts_version": "0.1.1",
        "mps_available": True,
        "mps_built": True,
        "device_count": 1,
        "gpu_name": "Apple M5 Max",
        "vram_gb": 128.0,
        "matmul_ok": True,
        "error": None,
    }
    payload.update(overrides)
    return payload


def test_setup_mps_script_syntax_executable_help_and_no_personal_paths() -> None:
    assert SETUP_MPS_SH.is_file()
    assert os.access(SETUP_MPS_SH, os.X_OK)

    content = SETUP_MPS_SH.read_text(encoding="utf-8")
    assert "/Users/" not in content
    assert "/home/" not in content

    syntax_check = subprocess.run(
        ["bash", "-n", str(SETUP_MPS_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax_check.returncode == 0, syntax_check.stderr

    help_res = subprocess.run(
        ["bash", str(SETUP_MPS_SH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0, help_res.stderr
    assert "MPS_VENV" in help_res.stdout
    assert "MPS_PYTHON" in help_res.stdout


def test_setup_mps_dry_run_defaults_overrides_and_unknown_flag(tmp_path: Path) -> None:
    dry_default = subprocess.run(
        ["bash", str(SETUP_MPS_SH), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_default.returncode == 0, dry_default.stderr
    out = dry_default.stdout
    assert "/Users/" not in out
    assert "/home/" not in out
    assert ".venv-mps" in out
    assert "--index-url" not in out
    assert "cu128" not in out
    assert "download.pytorch.org/whl" not in out
    assert "https://github.com/QwenLM/Qwen3-TTS.git" in out
    assert "vendor/Qwen3-TTS" in out
    assert "finetuning/prepare_data.py" in out
    assert "finetuning/sft_12hz.py" in out

    torch_lines = [
        line for line in out.splitlines() if "uv pip install" in line and "torch" in line.split()
    ]
    assert len(torch_lines) == 1
    assert set(["torch", "torchvision", "torchaudio"]).issubset(torch_lines[0].split())

    pip_qwen_lines = [
        line
        for line in out.splitlines()
        if "uv pip install" in line and "qwen-tts" in line and "accelerate" in line
    ]
    assert len(pip_qwen_lines) == 1
    for pkg in ("qwen-tts", "accelerate", "tensorboard", "soundfile", "safetensors", "numpy"):
        assert pkg in pip_qwen_lines[0].split()

    editable_lines = [
        line for line in out.splitlines() if "uv pip install" in line and "--no-deps" in line
    ]
    assert len(editable_lines) == 1
    assert "-e" in editable_lines[0].split()

    custom_venv = tmp_path / "custom-mps-venv"
    custom_repo = tmp_path / "custom-qwen-repo"
    env = dict(os.environ)
    env.update(
        {
            "MPS_VENV": str(custom_venv),
            "MPS_PYTHON": "3.13",
            "QWEN3_TTS_REPO_DIR": str(custom_repo),
            "QWEN3_TTS_REF": "v2.0.0",
            "QWEN3_TTS_REPO_URL": "https://git.example.invalid/Qwen3-TTS.git",
        }
    )
    dry_override = subprocess.run(
        ["bash", str(SETUP_MPS_SH), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_override.returncode == 0, dry_override.stderr
    assert str(custom_venv) in dry_override.stdout
    assert str(custom_venv / "bin" / "python") in dry_override.stdout
    assert "3.13" in dry_override.stdout
    assert str(custom_repo) in dry_override.stdout
    assert "v2.0.0" in dry_override.stdout
    assert "https://git.example.invalid/Qwen3-TTS.git" in dry_override.stdout
    assert not custom_venv.exists()
    assert not custom_repo.exists()

    bad_arg = subprocess.run(
        ["bash", str(SETUP_MPS_SH), "--unknown-flag"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_arg.returncode != 0
    assert "unknown argument" in bad_arg.stderr


def test_resolve_backend_precedence_and_fail_closed_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDA_VENV", raising=False)
    monkeypatch.delenv("MPS_VENV", raising=False)

    assert Path(".venv-mps") == cuda.DEFAULT_MPS_VENV
    assert str(cuda.DEFAULT_MPS_DEVICE) == "mps"

    with pytest.raises(cuda.CudaPipelineError, match="Unsupported backend"):
        cuda.resolve_backend("rocm")
    with pytest.raises(cuda.CudaPipelineError, match="Unsupported backend"):
        cuda.resolve_backend(123)  # type: ignore[arg-type]

    assert cuda.resolve_backend("cuda") == "cuda"
    assert cuda.resolve_backend("mps") == "mps"
    assert cuda.resolve_backend("  MPS ") == "mps"

    with pytest.raises(cuda.CudaPipelineError, match="Conflicting"):
        cuda.resolve_backend("auto", cuda_venv=tmp_path / "c", mps_venv=tmp_path / "m")

    assert cuda.resolve_backend("auto", mps_venv=tmp_path / "m") == "mps"
    assert cuda.resolve_backend("auto", cuda_venv=tmp_path / "c") == "cuda"

    monkeypatch.setenv("MPS_VENV", str(tmp_path / "env-mps"))
    assert cuda.resolve_backend("auto") == "mps"
    monkeypatch.delenv("MPS_VENV")

    monkeypatch.setenv("CUDA_VENV", str(tmp_path / "env-cuda"))
    assert cuda.resolve_backend("auto") == "cuda"
    monkeypatch.delenv("CUDA_VENV")

    monkeypatch.setattr(cuda.sys, "platform", "darwin")
    monkeypatch.setattr(cuda.platform, "machine", lambda: "arm64")
    assert cuda.resolve_backend("auto") == "mps"

    (tmp_path / ".venv-cuda").mkdir()
    assert cuda.resolve_backend("auto") == "cuda"

    (tmp_path / ".venv-mps").mkdir()
    assert cuda.resolve_backend("auto") == "mps"

    monkeypatch.setattr(cuda.sys, "platform", "linux")
    monkeypatch.setattr(cuda.platform, "machine", lambda: "x86_64")
    assert cuda.resolve_backend("auto") == "cuda"


def test_mps_probe_script_redirects_stdout_and_reports_mps_fields(tmp_path: Path) -> None:
    fake_site = tmp_path / "fake_mps_site"
    fake_site.mkdir()
    (fake_site / "torch.py").write_text(
        """
import types

print("noisy mps torch stdout warning")
__version__ = "2.16.0"
bfloat16 = "bf16"


class _FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def __matmul__(self, _other):
        return _FakeTensor((16, 16))


class _MpsBackend:
    @staticmethod
    def is_built():
        return True

    @staticmethod
    def is_available():
        print("noisy mps init stdout")
        return True


class _Mps:
    @staticmethod
    def synchronize():
        return None

    @staticmethod
    def recommended_max_memory():
        return 64 * (1024 ** 3)


backends = types.SimpleNamespace(mps=_MpsBackend())
mps = _Mps()


def randn(shape, **_kwargs):
    return _FakeTensor(shape)
""".lstrip(),
        encoding="utf-8",
    )
    (fake_site / "qwen_tts.py").write_text(
        """
print("sox warning: binary not found on PATH")
__version__ = "0.1.1"
""".lstrip(),
        encoding="utf-8",
    )

    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{fake_site}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(fake_site)
    )
    result = SubprocessRunner().run(
        [sys.executable, "-c", cuda._MPS_PROBE_SCRIPT],
        env=env,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    stdout_lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert len(stdout_lines) == 1
    assert "noisy mps" not in result.stdout
    assert "sox warning" not in result.stdout
    assert "noisy mps torch stdout warning" in result.stderr
    assert "noisy mps init stdout" in result.stderr
    assert "sox warning: binary not found on PATH" in result.stderr

    parsed = json.loads(result.stdout)
    assert parsed["backend"] == "mps"
    assert parsed["torch_available"] is True
    assert parsed["torch_version"] == "2.16.0"
    assert parsed["cuda_version"] is None
    assert parsed["qwen_tts_available"] is True
    assert parsed["qwen_tts_version"] == "0.1.1"
    assert parsed["mps_built"] is True
    assert parsed["mps_available"] is True
    assert parsed["device_count"] == 1
    assert isinstance(parsed["gpu_name"], str) and parsed["gpu_name"]
    assert isinstance(parsed["vram_gb"], (int, float)) and parsed["vram_gb"] > 0
    assert parsed["matmul_ok"] is True
    assert parsed["error"] is None


def test_verify_env_mps_resolves_venv_passes_fallback_env_and_preserves_cuda_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _make_qwen_repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MPS_VENV", raising=False)

    runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(_valid_mps_probe_payload()),
            stderr="",
        )
    )

    result = cuda.verify_env(backend="mps", qwen3_tts_repo=repo, runner=runner)
    assert runner.calls[0][0][0] == str(Path(".venv-mps") / "bin" / "python")
    assert runner.envs[0] == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    assert result.backend == "mps"
    assert result.cuda_version is None
    assert result.gpu_name == "Apple M5 Max"
    assert result.vram_gb == 128.0
    assert result.torch_version == "2.16.0"
    assert result.qwen_tts_version == "0.1.1"
    assert result.matmul_ok is True

    custom_mps_env = tmp_path / "env-mps"
    monkeypatch.setenv("MPS_VENV", str(custom_mps_env))
    cuda.verify_env(backend="mps", qwen3_tts_repo=repo, runner=runner)
    assert runner.calls[1][0][0] == str(custom_mps_env / "bin" / "python")

    explicit_mps = tmp_path / "explicit-mps"
    cuda.verify_env(backend="mps", mps_venv=explicit_mps, qwen3_tts_repo=repo, runner=runner)
    assert runner.calls[2][0][0] == str(explicit_mps / "bin" / "python")

    # Backward compatibility: EnvVerifyResult defaults backend to "cuda"
    legacy_result = cuda.EnvVerifyResult(
        python_executable="python",
        python_version="3.12.8",
        torch_version="2.7.0+cu128",
        cuda_version="12.8",
        qwen_tts_version="0.1.0",
        gpu_name="RTX PRO 6000",
        vram_gb=96.0,
        device_count=1,
        matmul_ok=True,
        prepare_script=repo / "finetuning" / "prepare_data.py",
        train_script=repo / "finetuning" / "sft_12hz.py",
    )
    assert legacy_result.backend == "cuda"


@pytest.mark.parametrize(
    ("patch_payload", "expected_fragment"),
    [
        ({"torch_available": False, "torch_version": None}, "PyTorch"),
        ({"qwen_tts_available": False, "qwen_tts_version": None}, "qwen_tts"),
        ({"mps_available": False, "device_count": 0}, "mps"),
        ({"gpu_name": None}, "Apple Silicon device name"),
        ({"vram_gb": 0}, "Unified memory"),
        ({"matmul_ok": False}, "matmul"),
    ],
)
def test_verify_env_mps_fails_closed_with_setup_mps_hint(
    tmp_path: Path,
    patch_payload: dict[str, object],
    expected_fragment: str,
) -> None:
    repo = _make_qwen_repo(tmp_path)
    payload = _valid_mps_probe_payload(**patch_payload)
    runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )
    )
    with pytest.raises(cuda.CudaPipelineError, match=r"setup-mps\.sh") as exc_info:
        cuda.verify_env(
            backend="mps",
            python_executable="mps-py",
            qwen3_tts_repo=repo,
            runner=runner,
        )
    assert expected_fragment in str(exc_info.value)


def test_verify_env_mps_fails_closed_on_nonzero_bad_json_and_missing_scripts(
    tmp_path: Path,
) -> None:
    repo = _make_qwen_repo(tmp_path)

    nonzero_runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=2, stdout="", stderr="no python")
    )
    with pytest.raises(cuda.CudaPipelineError, match=r"setup-mps\.sh"):
        cuda.verify_env(
            backend="mps",
            python_executable="mps-py",
            qwen3_tts_repo=repo,
            runner=nonzero_runner,
        )

    bad_json_runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=0, stdout="{bad", stderr="")
    )
    with pytest.raises(cuda.CudaPipelineError, match=r"setup-mps\.sh"):
        cuda.verify_env(
            backend="mps",
            python_executable="mps-py",
            qwen3_tts_repo=repo,
            runner=bad_json_runner,
        )

    (repo / "finetuning" / "prepare_data.py").unlink()
    ok_runner = FakeRunner(
        lambda argv, _check: CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(_valid_mps_probe_payload()),
            stderr="",
        )
    )
    with pytest.raises(cuda.CudaPipelineError, match=r"setup-mps\.sh"):
        cuda.verify_env(
            backend="mps",
            python_executable="mps-py",
            qwen3_tts_repo=repo,
            runner=ok_runner,
        )


def test_prepare_train_and_eval_mps_defaults_fallback_env_and_metadata(tmp_path: Path) -> None:
    repo = _make_qwen_repo(tmp_path)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    raw_jsonl = tmp_path / "raw.jsonl"
    raw_jsonl.write_text(
        json.dumps({"audio": str(wav), "text": "Hello", "ref_audio": str(wav)}) + "\n",
        encoding="utf-8",
    )

    def _prep_handler(argv: tuple[str, ...], _check: bool) -> CommandResult:
        out_path = Path(argv[argv.index("--output_jsonl") + 1])
        out_path.write_text('{"audio_codes":[1,2,3]}\n', encoding="utf-8")
        return CommandResult(args=argv, returncode=0, stdout="ok", stderr="")

    prep_runner = FakeRunner(_prep_handler)
    mps_venv = tmp_path / ".venv-mps"
    prep_res = cuda.prepare_dataset(
        raw_jsonl,
        tmp_path / "mps_codes.jsonl",
        backend="mps",
        mps_venv=mps_venv,
        qwen3_tts_repo=repo,
        runner=prep_runner,
    )
    assert prep_res.device == "mps"
    assert prep_runner.calls[0][0][0] == str(mps_venv / "bin" / "python")
    assert prep_runner.calls[0][0][prep_runner.calls[0][0].index("--device") + 1] == "mps"
    assert prep_runner.envs[0] == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}

    # Explicit device="mps:0" under default backend="cuda" also passes MPS fallback env
    cuda.prepare_dataset(
        raw_jsonl,
        tmp_path / "explicit_mps_codes.jsonl",
        device="mps:0",
        python_executable="custom-py",
        qwen3_tts_repo=repo,
        runner=prep_runner,
    )
    assert prep_runner.envs[1] == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}

    # Standard CUDA prepare does not inject MPS fallback env
    cuda.prepare_dataset(
        raw_jsonl,
        tmp_path / "cuda_codes.jsonl",
        python_executable="cuda-py",
        qwen3_tts_repo=repo,
        runner=prep_runner,
    )
    assert prep_runner.envs[2] is None

    train_jsonl = tmp_path / "mps_codes.jsonl"
    train_runner = FakeRunner(
        lambda argv, _check: CommandResult(args=argv, returncode=0, stdout="ok", stderr="")
    )
    mps_out = tmp_path / "mps_ckpts"
    train_res = cuda.train_model(
        train_jsonl,
        mps_out,
        speaker_name="mps_voice",
        backend="mps",
        mps_venv=mps_venv,
        qwen3_tts_repo=repo,
        runner=train_runner,
    )
    assert train_runner.calls[0][0][0] == str(mps_venv / "bin" / "python")
    assert train_runner.envs[0] == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    train_meta = json.loads(train_res.metadata_path.read_text(encoding="utf-8"))
    assert train_meta["backend"] == "mps"

    cuda_out = tmp_path / "cuda_ckpts"
    cuda_train_res = cuda.train_model(
        train_jsonl,
        cuda_out,
        speaker_name="cuda_voice",
        python_executable="cuda-py",
        qwen3_tts_repo=repo,
        runner=train_runner,
    )
    assert train_runner.envs[1] is None
    cuda_train_meta = json.loads(cuda_train_res.metadata_path.read_text(encoding="utf-8"))
    assert cuda_train_meta["backend"] == "cuda"

    (mps_out / "checkpoint-epoch-1").mkdir()

    def _eval_handler(argv: tuple[str, ...], _check: bool) -> CommandResult:
        out_dir = Path(argv[argv.index("--output-dir") + 1])
        (out_dir / "prompt_01.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
        return CommandResult(args=argv, returncode=0, stdout="{}", stderr="")

    eval_runner = FakeRunner(_eval_handler)
    eval_res = cuda.eval_epochs(
        mps_out,
        tmp_path / "eval_mps",
        speaker_name="mps_voice",
        prompts=("Test prompt.",),
        backend="mps",
        mps_venv=mps_venv,
        runner=eval_runner,
    )
    assert eval_runner.calls[0][0][0] == str(mps_venv / "bin" / "python")
    assert eval_runner.calls[0][0][eval_runner.calls[0][0].index("--device") + 1] == "mps"
    assert eval_runner.envs[0] == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    eval_report = json.loads(eval_res.report_path.read_text(encoding="utf-8"))
    assert eval_report["backend"] == "mps"
    assert eval_report["device"] == "mps"

    # Explicit device="mps" under backend="cuda" also passes PYTORCH_ENABLE_MPS_FALLBACK=1
    cuda.eval_epochs(
        mps_out,
        tmp_path / "eval_explicit_mps",
        speaker_name="mps_voice",
        prompts=("Test prompt.",),
        device="mps",
        python_executable="custom-py",
        runner=eval_runner,
    )
    assert eval_runner.envs[1] == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}


def test_train_worker_sets_mps_fallback_only_on_darwin_without_clobbering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_file = tmp_path / "observed_env.json"
    train_script = tmp_path / "sft_12hz.py"
    train_script.write_text(
        f"""
import json
import os
from pathlib import Path

Path({str(observed_file)!r}).write_text(
    json.dumps({{"mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")}}),
    encoding="utf-8",
)
""".lstrip(),
        encoding="utf-8",
    )

    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    # On darwin when unset: sets PYTORCH_ENABLE_MPS_FALLBACK="1"
    monkeypatch.setattr(train_worker.sys, "platform", "darwin")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    assert train_worker.main(["--train-script", str(train_script)]) == 0
    assert json.loads(observed_file.read_text(encoding="utf-8")) == {"mps_fallback": "1"}
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

    # On darwin when already set: preserves existing value
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    assert train_worker.main(["--train-script", str(train_script)]) == 0
    assert json.loads(observed_file.read_text(encoding="utf-8")) == {"mps_fallback": "0"}
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"

    # On non-darwin: does not mutate os.environ
    monkeypatch.setattr(train_worker.sys, "platform", "linux")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    assert train_worker.main(["--train-script", str(train_script)]) == 0
    assert json.loads(observed_file.read_text(encoding="utf-8")) == {"mps_fallback": None}
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ
