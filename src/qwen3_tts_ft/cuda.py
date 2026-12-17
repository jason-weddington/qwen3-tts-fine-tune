"""CUDA 12.8 environment verification, preparation, training, and epoch evaluation wrappers."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from qwen3_tts_ft.config import (
    DEFAULT_BASE_MODEL,
    DEFAULT_TOKENIZER_MODEL,
    VoiceRunConfig,
)
from qwen3_tts_ft.runner import (
    CommandExecutionError,
    CommandResult,
    CommandRunner,
    SubprocessRunner,
)

DEFAULT_CUDA_VENV = Path(".venv-cuda")
DEFAULT_QWEN3_TTS_REPO_DIR = Path("vendor/Qwen3-TTS")
DEFAULT_DEVICE = "cuda:0"
DEFAULT_DTYPE = "bfloat16"
DEFAULT_LANGUAGE = "English"
EVAL_WORKER_PATH = Path(__file__).resolve().with_name("eval_worker.py")
TRAIN_WORKER_PATH = Path(__file__).resolve().with_name("train_worker.py")

DEFAULT_EVAL_PROMPTS: tuple[str, ...] = (
    "Welcome to the studio check. Every sentence should sound natural, balanced, and clear.",
    (
        "Quick question: did you remember to double check the audio levels "
        "before starting the session?"
    ),
    (
        "On Tuesday, October fourteenth, seventeen engineers tested "
        "forty-two distinct microphone setups."
    ),
    (
        "Low latency speech synthesis requires steady pacing, "
        "crisp consonants, and consistent room tone."
    ),
)

_CHECKPOINT_DIR_RE = re.compile(r"\Acheckpoint-epoch-(\d+)\Z")

_CUDA_PROBE_SCRIPT = """
import contextlib
import importlib.metadata
import json
import sys

payload = {
    "python_version": sys.version.split()[0],
    "python_version_info": [sys.version_info.major, sys.version_info.minor],
    "torch_available": False,
    "torch_version": None,
    "cuda_version": None,
    "qwen_tts_available": False,
    "qwen_tts_version": None,
    "cuda_available": False,
    "device_count": 0,
    "gpu_name": None,
    "vram_gb": None,
    "matmul_ok": False,
    "error": None,
}

with contextlib.redirect_stdout(sys.stderr):
    try:
        import torch

        payload["torch_available"] = True
        payload["torch_version"] = getattr(torch, "__version__", None)
        payload["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        cuda_ok = bool(torch.cuda.is_available())
        payload["cuda_available"] = cuda_ok
        if cuda_ok:
            count = int(torch.cuda.device_count())
            payload["device_count"] = count
            if count > 0:
                props = torch.cuda.get_device_properties(0)
                payload["gpu_name"] = str(props.name)
                payload["vram_gb"] = round(float(props.total_memory) / (1024 ** 3), 2)
                a = torch.randn((16, 16), device="cuda:0", dtype=torch.bfloat16)
                b = torch.randn((16, 16), device="cuda:0", dtype=torch.bfloat16)
                c = a @ b
                torch.cuda.synchronize()
                payload["matmul_ok"] = tuple(c.shape) == (16, 16)
    except Exception as exc:
        payload["error"] = f"torch probe failed: {exc}"

    try:
        import qwen_tts  # noqa: F401

        payload["qwen_tts_available"] = True
        try:
            payload["qwen_tts_version"] = importlib.metadata.version("qwen-tts")
        except Exception:
            payload["qwen_tts_version"] = getattr(qwen_tts, "__version__", "installed")
    except Exception as exc:
        existing = payload["error"]
        msg = f"qwen_tts import failed: {exc}"
        payload["error"] = f"{existing}; {msg}" if existing else msg

print(json.dumps(payload))
""".strip()


class CudaPipelineError(RuntimeError):
    """Raised when CUDA environment verification, manifest checks, or outputs fail closed."""


@dataclass(frozen=True)
class EnvVerifyResult:
    """Verified CUDA environment details and Qwen3-TTS script paths."""

    python_executable: str
    python_version: str
    torch_version: str
    cuda_version: str | None
    qwen_tts_version: str
    gpu_name: str
    vram_gb: float
    device_count: int
    matmul_ok: bool
    prepare_script: Path
    train_script: Path


@dataclass(frozen=True)
class PrepareResult:
    """Result from running QwenLM/Qwen3-TTS prepare_data.py."""

    input_jsonl: Path
    output_jsonl: Path
    record_count: int
    tokenizer_model: str
    device: str
    command: tuple[str, ...]


@dataclass(frozen=True)
class TrainResult:
    """Result from running QwenLM/Qwen3-TTS sft_12hz.py."""

    train_jsonl: Path
    output_model_path: Path
    metadata_path: Path
    speaker_name: str
    init_model_path: str
    batch_size: int
    learning_rate: float
    num_epochs: int
    command: tuple[str, ...]
    exit_code: int


@dataclass(frozen=True)
class EpochEvalEntry:
    """Evaluation synthesis outputs for a single saved epoch checkpoint."""

    epoch: int
    checkpoint_dir: Path
    output_dir: Path
    wav_files: tuple[Path, ...]
    command: tuple[str, ...]


@dataclass(frozen=True)
class EvalEpochsResult:
    """Aggregated evaluation synthesis report across all discovered epoch checkpoints."""

    checkpoints_dir: Path
    eval_output_dir: Path
    report_path: Path
    speaker_name: str
    prompts: tuple[str, ...]
    epochs: tuple[EpochEvalEntry, ...]


def _get_runner(runner: CommandRunner | None) -> CommandRunner:
    return runner if runner is not None else SubprocessRunner()


def _resolve_python_executable(
    python_executable: str | os.PathLike[str] | None,
    cuda_venv: str | os.PathLike[str] | None,
) -> str:
    if python_executable is not None:
        resolved = os.fspath(python_executable).strip()
        if not resolved:
            raise CudaPipelineError("python_executable must not be empty")
        return resolved

    venv_env = os.environ.get("CUDA_VENV", "").strip()
    venv_path = (
        Path(cuda_venv)
        if cuda_venv is not None
        else (Path(venv_env) if venv_env else DEFAULT_CUDA_VENV)
    )
    return str(venv_path / "bin" / "python")


def _resolve_manifest_audio_path(raw_value: str, manifest_dir: Path) -> Path:
    candidate = Path(raw_value)
    if candidate.is_absolute():
        return candidate
    if candidate.is_file():
        return candidate
    return manifest_dir / candidate


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CudaPipelineError(f"{name} must be a non-empty string")
    return value.strip()


def _validate_extra_args(extra_args: Sequence[str]) -> tuple[str, ...]:
    if isinstance(extra_args, (str, bytes, bytearray)) or not isinstance(extra_args, Sequence):
        raise CudaPipelineError("extra_args must be a sequence of strings, not a bare string/bytes")
    validated: list[str] = []
    for index, arg in enumerate(extra_args):
        if not isinstance(arg, str):
            raise CudaPipelineError(
                f"extra_args[{index}] must be a string, got {type(arg).__name__}"
            )
        validated.append(arg)
    return tuple(validated)


def _validate_prompts(prompts: Sequence[str] | None) -> tuple[str, ...]:
    if prompts is None:
        return DEFAULT_EVAL_PROMPTS
    if isinstance(prompts, (str, bytes, bytearray)) or not isinstance(prompts, Sequence):
        raise CudaPipelineError("prompts must be a sequence of strings, not a bare string/bytes")
    cleaned: list[str] = []
    for index, item in enumerate(prompts):
        if not isinstance(item, str) or not item.strip():
            raise CudaPipelineError(f"prompts[{index}] must be a non-empty string")
        cleaned.append(item.strip())
    if not cleaned:
        raise CudaPipelineError("prompts must contain at least one prompt")
    return tuple(cleaned)


def validate_raw_manifest(input_jsonl: str | os.PathLike[str]) -> int:
    """Validate every JSONL line of a raw manifest before invoking prepare_data.py."""
    manifest_path = Path(input_jsonl)
    if not manifest_path.is_file():
        raise CudaPipelineError(f"Input manifest does not exist: {manifest_path}")

    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CudaPipelineError(
            f"Input manifest {manifest_path} is not valid UTF-8: {exc}"
        ) from exc

    if not raw_text.strip():
        raise CudaPipelineError(f"Input manifest is empty: {manifest_path}")

    lines = raw_text.splitlines()
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            raise CudaPipelineError(
                f"Manifest {manifest_path} line {line_no}: blank lines are not allowed"
            )
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CudaPipelineError(
                f"Manifest {manifest_path} line {line_no}: invalid JSON ({exc})"
            ) from exc

        if not isinstance(record, dict):
            raise CudaPipelineError(
                f"Manifest {manifest_path} line {line_no}: expected JSON object, "
                f"got {type(record).__name__}"
            )

        for field_name in ("audio", "text", "ref_audio"):
            field_val = record.get(field_name)
            if not isinstance(field_val, str) or not field_val.strip():
                raise CudaPipelineError(
                    f"Manifest {manifest_path} line {line_no}: '{field_name}' must be a "
                    "non-empty string"
                )

        for path_field in ("audio", "ref_audio"):
            raw_audio = record[path_field].strip()
            resolved_audio = _resolve_manifest_audio_path(raw_audio, manifest_path.parent)
            if not resolved_audio.is_file():
                raise CudaPipelineError(
                    f"Manifest {manifest_path} line {line_no}: {path_field} file does not "
                    f"exist: {raw_audio}"
                )

    return len(lines)


def _parse_probe_payload(stdout: str, py_exec: str) -> dict[str, object]:
    """Parse the probe JSON object, tolerating warning lines before the final JSON line."""
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as first_exc:
        non_empty_lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        if len(non_empty_lines) >= 2:
            try:
                payload = json.loads(non_empty_lines[-1])
            except json.JSONDecodeError as exc:
                raise CudaPipelineError(
                    f"CUDA environment probe returned invalid JSON from {py_exec}: {exc}"
                ) from exc
        else:
            raise CudaPipelineError(
                f"CUDA environment probe returned invalid JSON from {py_exec}: {first_exc}"
            ) from first_exc

    if not isinstance(payload, dict):
        raise CudaPipelineError(
            f"CUDA environment probe returned {type(payload).__name__} instead of a JSON object"
        )
    return payload


def verify_env(
    *,
    python_executable: str | os.PathLike[str] | None = None,
    cuda_venv: str | os.PathLike[str] | None = None,
    qwen3_tts_repo: str | os.PathLike[str] = DEFAULT_QWEN3_TTS_REPO_DIR,
    runner: CommandRunner | None = None,
) -> EnvVerifyResult:
    """Verify CUDA venv Python, PyTorch CUDA matmul, qwen_tts, and Qwen3-TTS scripts."""
    active_runner = _get_runner(runner)
    py_exec = _resolve_python_executable(python_executable, cuda_venv)
    repo_path = Path(qwen3_tts_repo)
    prepare_script = repo_path / "finetuning" / "prepare_data.py"
    train_script = repo_path / "finetuning" / "sft_12hz.py"

    try:
        probe_result: CommandResult = active_runner.run(
            [py_exec, "-c", _CUDA_PROBE_SCRIPT],
            check=False,
        )
    except CommandExecutionError as exc:
        raise CudaPipelineError(
            f"CUDA environment probe failed using {py_exec}: {exc}. "
            "Run `bash scripts/setup-cuda.sh` to provision the CUDA environment."
        ) from exc

    if probe_result.returncode != 0:
        detail = probe_result.stderr.strip() or probe_result.stdout.strip() or "no output"
        raise CudaPipelineError(
            f"CUDA environment probe exited with code {probe_result.returncode} using {py_exec}: "
            f"{detail}. Run `bash scripts/setup-cuda.sh` to provision the CUDA environment."
        )

    payload = _parse_probe_payload(probe_result.stdout, py_exec)

    failures: list[str] = []

    python_version = payload.get("python_version")
    if not isinstance(python_version, str) or not python_version.strip():
        failures.append("missing python_version in probe output")
        python_version_str = ""
    else:
        python_version_str = python_version.strip()

    py_info = payload.get("python_version_info")
    if isinstance(py_info, list) and len(py_info) >= 2:
        major, minor = py_info[0], py_info[1]
        if (
            isinstance(major, int)
            and isinstance(minor, int)
            and (major < 3 or (major == 3 and minor < 11))
        ):
            failures.append(f"Python >= 3.11 required, got {python_version_str or py_info}")

    torch_version = payload.get("torch_version")
    if (
        payload.get("torch_available") is not True
        or not isinstance(torch_version, str)
        or not torch_version.strip()
    ):
        failures.append("PyTorch (torch) is not importable in the CUDA environment")

    qwen_tts_version = payload.get("qwen_tts_version")
    if payload.get("qwen_tts_available") is not True:
        failures.append("qwen_tts package is not importable in the CUDA environment")

    device_count = payload.get("device_count")
    if (
        payload.get("cuda_available") is not True
        or isinstance(device_count, bool)
        or not isinstance(device_count, int)
        or device_count < 1
    ):
        failures.append("torch.cuda.is_available() is False or no CUDA devices detected")

    gpu_name = payload.get("gpu_name")
    if not isinstance(gpu_name, str) or not gpu_name.strip():
        failures.append("GPU device name is unavailable")

    vram_gb = payload.get("vram_gb")
    if (
        isinstance(vram_gb, bool)
        or not isinstance(vram_gb, (int, float))
        or not math.isfinite(float(vram_gb))
        or float(vram_gb) <= 0.0
    ):
        failures.append("GPU VRAM size is unavailable or invalid")

    if payload.get("matmul_ok") is not True:
        failures.append("CUDA bfloat16 matmul smoke check failed")

    if not prepare_script.is_file():
        failures.append(f"Qwen3-TTS prepare script missing: {prepare_script}")

    if not train_script.is_file():
        failures.append(f"Qwen3-TTS training script missing: {train_script}")

    if failures:
        probe_error = payload.get("error")
        extra_note = f" Probe error: {probe_error}." if probe_error else ""
        joined = "; ".join(failures)
        raise CudaPipelineError(
            f"CUDA environment verification failed ({joined}).{extra_note} "
            "Run `bash scripts/setup-cuda.sh` and verify GPU drivers."
        )

    cuda_version = payload.get("cuda_version")
    cuda_version_str = (
        cuda_version.strip() if isinstance(cuda_version, str) and cuda_version.strip() else None
    )
    qwen_version_str = (
        qwen_tts_version.strip()
        if isinstance(qwen_tts_version, str) and qwen_tts_version.strip()
        else "installed"
    )

    return EnvVerifyResult(
        python_executable=py_exec,
        python_version=python_version_str,
        torch_version=str(torch_version).strip(),
        cuda_version=cuda_version_str,
        qwen_tts_version=qwen_version_str,
        gpu_name=str(gpu_name).strip(),
        vram_gb=float(vram_gb),
        device_count=int(device_count),
        matmul_ok=True,
        prepare_script=prepare_script,
        train_script=train_script,
    )


def prepare_dataset(
    input_jsonl: str | os.PathLike[str],
    output_jsonl: str | os.PathLike[str],
    *,
    config: VoiceRunConfig | None = None,
    tokenizer_model: str | None = None,
    device: str = DEFAULT_DEVICE,
    python_executable: str | os.PathLike[str] | None = None,
    cuda_venv: str | os.PathLike[str] | None = None,
    qwen3_tts_repo: str | os.PathLike[str] = DEFAULT_QWEN3_TTS_REPO_DIR,
    runner: CommandRunner | None = None,
) -> PrepareResult:
    """Validate a raw JSONL manifest and run QwenLM/Qwen3-TTS prepare_data.py."""
    input_path = Path(input_jsonl)
    output_path = Path(output_jsonl)
    record_count = validate_raw_manifest(input_path)

    resolved_tokenizer = (
        _require_non_empty_str(tokenizer_model, "tokenizer_model")
        if tokenizer_model is not None
        else (config.tokenizer_model if config is not None else DEFAULT_TOKENIZER_MODEL)
    )
    resolved_device = _require_non_empty_str(device, "device")

    prepare_script = Path(qwen3_tts_repo) / "finetuning" / "prepare_data.py"
    if not prepare_script.is_file():
        raise CudaPipelineError(
            f"Qwen3-TTS prepare_data.py not found at {prepare_script}. "
            "Run `bash scripts/setup-cuda.sh` first."
        )

    py_exec = _resolve_python_executable(python_executable, cuda_venv)
    active_runner = _get_runner(runner)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        py_exec,
        str(prepare_script),
        "--device",
        resolved_device,
        "--tokenizer_model_path",
        resolved_tokenizer,
        "--input_jsonl",
        str(input_path),
        "--output_jsonl",
        str(output_path),
    )

    result = active_runner.run(cmd, check=True)
    if result.returncode != 0:
        raise CommandExecutionError(result)

    if not output_path.is_file():
        raise CudaPipelineError(
            f"prepare_data.py exited 0 but expected output_jsonl was not created: {output_path}"
        )
    if output_path.stat().st_size == 0 or not output_path.read_text(encoding="utf-8").strip():
        raise CudaPipelineError(
            f"prepare_data.py exited 0 but produced an empty output_jsonl: {output_path}"
        )

    return PrepareResult(
        input_jsonl=input_path,
        output_jsonl=output_path,
        record_count=record_count,
        tokenizer_model=resolved_tokenizer,
        device=resolved_device,
        command=cmd,
    )


def train_model(
    train_jsonl: str | os.PathLike[str],
    output_model_path: str | os.PathLike[str],
    *,
    config: VoiceRunConfig | None = None,
    speaker_name: str | None = None,
    init_model_path: str | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    num_epochs: int | None = None,
    extra_args: Sequence[str] = (),
    python_executable: str | os.PathLike[str] | None = None,
    cuda_venv: str | os.PathLike[str] | None = None,
    qwen3_tts_repo: str | os.PathLike[str] = DEFAULT_QWEN3_TTS_REPO_DIR,
    runner: CommandRunner | None = None,
) -> TrainResult:
    """Wrap QwenLM/Qwen3-TTS sft_12hz.py and record run_metadata.json on success or failure."""
    validated_extra_args = _validate_extra_args(extra_args)

    resolved_speaker = (
        speaker_name
        if speaker_name is not None
        else (config.speaker_name if config is not None else None)
    )
    if resolved_speaker is None:
        raise CudaPipelineError("speaker_name is required (pass speaker_name or --config)")

    resolved_cfg = VoiceRunConfig(
        speaker_name=resolved_speaker,
        sample_rate=config.sample_rate if config is not None else 24000,
        base_model=(
            init_model_path
            if init_model_path is not None
            else (config.base_model if config is not None else DEFAULT_BASE_MODEL)
        ),
        tokenizer_model=config.tokenizer_model if config is not None else DEFAULT_TOKENIZER_MODEL,
        learning_rate=(
            lr if lr is not None else (config.learning_rate if config is not None else 2e-6)
        ),
        num_epochs=(
            num_epochs
            if num_epochs is not None
            else (config.num_epochs if config is not None else 10)
        ),
        batch_size=(
            batch_size
            if batch_size is not None
            else (config.batch_size if config is not None else 2)
        ),
        grad_accum=config.grad_accum if config is not None else 4,
        mlx_bits=config.mlx_bits if config is not None else 8,
    )

    train_path = Path(train_jsonl)
    if not train_path.is_file():
        raise CudaPipelineError(f"Training manifest does not exist: {train_path}")
    if train_path.stat().st_size == 0 or not train_path.read_text(encoding="utf-8").strip():
        raise CudaPipelineError(f"Training manifest is empty: {train_path}")

    train_script = Path(qwen3_tts_repo) / "finetuning" / "sft_12hz.py"
    if not train_script.is_file():
        raise CudaPipelineError(
            f"Qwen3-TTS sft_12hz.py not found at {train_script}. "
            "Run `bash scripts/setup-cuda.sh` first."
        )

    output_dir = Path(output_model_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "run_metadata.json"

    py_exec = _resolve_python_executable(python_executable, cuda_venv)
    active_runner = _get_runner(runner)

    cmd = (
        py_exec,
        str(TRAIN_WORKER_PATH),
        "--train-script",
        str(train_script),
        "--",
        "--init_model_path",
        resolved_cfg.base_model,
        "--output_model_path",
        str(output_dir),
        "--train_jsonl",
        str(train_path),
        "--batch_size",
        str(resolved_cfg.batch_size),
        "--lr",
        repr(resolved_cfg.learning_rate),
        "--num_epochs",
        str(resolved_cfg.num_epochs),
        "--speaker_name",
        resolved_cfg.speaker_name,
        *validated_extra_args,
    )

    started_at = datetime.now(UTC).isoformat()
    exit_code: int | None = None
    failure_exc: CommandExecutionError | None = None

    try:
        result = active_runner.run(cmd, check=True)
        exit_code = result.returncode
        if exit_code != 0:
            failure_exc = CommandExecutionError(result)
    except CommandExecutionError as exc:
        exit_code = exc.result.returncode
        failure_exc = exc
    finally:
        finished_at = datetime.now(UTC).isoformat()
        metadata = {
            "status": "succeeded" if failure_exc is None and exit_code == 0 else "failed",
            "exit_code": exit_code,
            "started_at": started_at,
            "finished_at": finished_at,
            "command": list(cmd),
            "train_jsonl": str(train_path),
            "output_model_path": str(output_dir),
            "extra_args": list(validated_extra_args),
            "config": asdict(resolved_cfg),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if failure_exc is not None:
        raise failure_exc

    return TrainResult(
        train_jsonl=train_path,
        output_model_path=output_dir,
        metadata_path=metadata_path,
        speaker_name=resolved_cfg.speaker_name,
        init_model_path=resolved_cfg.base_model,
        batch_size=resolved_cfg.batch_size,
        learning_rate=resolved_cfg.learning_rate,
        num_epochs=resolved_cfg.num_epochs,
        command=cmd,
        exit_code=int(exit_code or 0),
    )


def discover_epoch_checkpoints(checkpoints_dir: str | os.PathLike[str]) -> list[tuple[int, Path]]:
    """Discover checkpoint-epoch-<N> directories sorted numerically by integer epoch N."""
    root = Path(checkpoints_dir)
    if not root.is_dir():
        raise CudaPipelineError(f"Checkpoints directory does not exist: {root}")

    discovered: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _CHECKPOINT_DIR_RE.fullmatch(entry.name)
        if match is not None:
            discovered.append((int(match.group(1)), entry))

    discovered.sort(key=lambda item: item[0])
    if not discovered:
        raise CudaPipelineError(f"No checkpoint-epoch-<N> directories found in {root}")
    return discovered


def eval_epochs(
    checkpoints_dir: str | os.PathLike[str],
    eval_output_dir: str | os.PathLike[str],
    *,
    config: VoiceRunConfig | None = None,
    speaker_name: str | None = None,
    prompts: Sequence[str] | None = None,
    language: str = DEFAULT_LANGUAGE,
    device: str = DEFAULT_DEVICE,
    dtype: str = DEFAULT_DTYPE,
    python_executable: str | os.PathLike[str] | None = None,
    cuda_venv: str | os.PathLike[str] | None = None,
    runner: CommandRunner | None = None,
) -> EvalEpochsResult:
    """Synthesize evaluation WAV files across all checkpoint-epoch-<N> directories."""
    ckpt_root = Path(checkpoints_dir)
    checkpoints = discover_epoch_checkpoints(ckpt_root)

    raw_speaker = (
        speaker_name
        if speaker_name is not None
        else (config.speaker_name if config is not None else None)
    )
    if raw_speaker is None:
        raise CudaPipelineError("speaker_name is required (pass speaker_name or --config)")
    resolved_speaker = _require_non_empty_str(raw_speaker, "speaker_name")

    resolved_prompts = _validate_prompts(prompts)
    resolved_language = _require_non_empty_str(language, "language")
    resolved_device = _require_non_empty_str(device, "device")
    resolved_dtype = _require_non_empty_str(dtype, "dtype")

    out_root = Path(eval_output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    report_path = out_root / "eval_report.json"

    py_exec = _resolve_python_executable(python_executable, cuda_venv)
    active_runner = _get_runner(runner)

    prompt_flags: list[str] = []
    for prompt in resolved_prompts:
        prompt_flags.extend(("--prompt", prompt))

    epoch_entries: list[EpochEvalEntry] = []
    for epoch, ckpt_dir in checkpoints:
        epoch_out_dir = out_root / f"epoch-{epoch}"
        epoch_out_dir.mkdir(parents=True, exist_ok=True)

        cmd = (
            py_exec,
            str(EVAL_WORKER_PATH),
            "--checkpoint",
            str(ckpt_dir),
            "--speaker",
            resolved_speaker,
            "--output-dir",
            str(epoch_out_dir),
            "--language",
            resolved_language,
            "--device",
            resolved_device,
            "--dtype",
            resolved_dtype,
            *prompt_flags,
        )

        result = active_runner.run(cmd, check=True)
        if result.returncode != 0:
            raise CommandExecutionError(result)

        wav_files: list[Path] = []
        for idx in range(1, len(resolved_prompts) + 1):
            wav_path = epoch_out_dir / f"prompt_{idx:02d}.wav"
            if not wav_path.is_file():
                raise CudaPipelineError(
                    f"Evaluation worker exited 0 for epoch {epoch} but expected WAV is missing: "
                    f"{wav_path}"
                )
            if wav_path.stat().st_size == 0:
                raise CudaPipelineError(
                    f"Evaluation worker produced an empty WAV file for epoch {epoch}: {wav_path}"
                )
            wav_files.append(wav_path)

        epoch_entries.append(
            EpochEvalEntry(
                epoch=epoch,
                checkpoint_dir=ckpt_dir,
                output_dir=epoch_out_dir,
                wav_files=tuple(wav_files),
                command=cmd,
            )
        )

    report = {
        "speaker_name": resolved_speaker,
        "checkpoints_dir": str(ckpt_root),
        "eval_output_dir": str(out_root),
        "language": resolved_language,
        "device": resolved_device,
        "dtype": resolved_dtype,
        "generated_at": datetime.now(UTC).isoformat(),
        "prompts": list(resolved_prompts),
        "epochs": [
            {
                "epoch": entry.epoch,
                "checkpoint_dir": str(entry.checkpoint_dir),
                "output_dir": str(entry.output_dir),
                "command": list(entry.command),
                "wav_files": [str(path) for path in entry.wav_files],
            }
            for entry in epoch_entries
        ],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return EvalEpochsResult(
        checkpoints_dir=ckpt_root,
        eval_output_dir=out_root,
        report_path=report_path,
        speaker_name=resolved_speaker,
        prompts=resolved_prompts,
        epochs=tuple(epoch_entries),
    )
