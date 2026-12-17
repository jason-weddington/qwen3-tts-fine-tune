"""Standalone training launcher executed inside the CUDA venv for sft_12hz.py."""

from __future__ import annotations

import argparse
import importlib
import os
import runpy
import sys
from collections.abc import Callable, Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone sft_12hz.py training launch."""
    parser = argparse.ArgumentParser(
        prog="qwen3-tts-train-worker",
        description=(
            "Resolve Hugging Face snapshots and SDPA fallback before launching "
            "QwenLM/Qwen3-TTS sft_12hz.py."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--train-script",
        type=Path,
        required=True,
        help="Path to the upstream Qwen3-TTS sft_12hz.py training script.",
    )
    return parser


def _parse_worker_args(argv: Sequence[str] | None) -> tuple[Path, list[str]]:
    """Split worker arguments from forwarded sft_12hz.py arguments."""
    parser = build_parser()
    raw = list(argv) if argv is not None else list(sys.argv[1:])
    if "--" in raw:
        sep_idx = raw.index("--")
        worker_tokens = raw[:sep_idx]
        forwarded = raw[sep_idx + 1 :]
        args = parser.parse_args(worker_tokens)
        return args.train_script, forwarded

    args, forwarded = parser.parse_known_args(raw)
    return args.train_script, forwarded


def _resolve_init_model_path_args(forwarded_args: Sequence[str]) -> list[str]:
    """Resolve non-directory --init_model_path values via huggingface_hub.snapshot_download."""
    args_list = list(forwarded_args)
    last_match: tuple[str, int, str] | None = None

    index = 0
    while index < len(args_list):
        token = args_list[index]
        if token == "--":
            break
        if token == "--init_model_path":
            if index + 1 >= len(args_list):
                raise ValueError("--init_model_path requires a value")
            last_match = ("separate", index, args_list[index + 1])
            index += 2
            continue
        if token.startswith("--init_model_path="):
            last_match = ("equals", index, token.split("=", 1)[1])
        index += 1

    if last_match is None:
        return args_list

    kind, match_idx, raw_value = last_match
    if not raw_value.strip():
        raise ValueError("--init_model_path must not be empty")

    candidate = Path(raw_value)
    if candidate.is_dir():
        return args_list
    if candidate.exists():
        raise ValueError(f"--init_model_path exists but is not a directory: {raw_value}")

    from huggingface_hub import snapshot_download

    snapshot_path = snapshot_download(raw_value)
    if not isinstance(snapshot_path, (str, os.PathLike)) or not os.fspath(snapshot_path).strip():
        raise RuntimeError(f"snapshot_download returned invalid path for {raw_value!r}")

    resolved_dir = Path(snapshot_path)
    if not resolved_dir.is_dir():
        raise RuntimeError(
            f"Resolved --init_model_path is not an existing directory: {resolved_dir}"
        )

    if kind == "separate":
        args_list[match_idx + 1] = str(resolved_dir)
    else:
        args_list[match_idx] = f"--init_model_path={resolved_dir}"
    return args_list


def _extract_output_model_path(forwarded_args: Sequence[str]) -> str | None:
    """Resolve the last --output_model_path value before any -- token."""
    args_list = list(forwarded_args)
    last_value: str | None = None

    index = 0
    while index < len(args_list):
        token = args_list[index]
        if token == "--":
            break
        if token == "--output_model_path":
            if index + 1 >= len(args_list):
                last_value = None
                break
            last_value = args_list[index + 1]
            index += 2
            continue
        if token.startswith("--output_model_path="):
            last_value = token.split("=", 1)[1]
        index += 1

    if last_value is None or not last_value.strip():
        return None
    return last_value


def _is_flash_attn_available() -> bool:
    """Return True when flash_attn can be imported without error."""
    try:
        importlib.import_module("flash_attn")
    except ImportError:
        return False
    return True


def _install_sdpa_fallback() -> Callable[[], None] | None:
    """Wrap Qwen3TTSModel.from_pretrained to use sdpa when flash_attn is unavailable."""
    if _is_flash_attn_available():
        return None

    try:
        from qwen_tts import Qwen3TTSModel
    except ModuleNotFoundError as exc:
        if exc.name == "qwen_tts":
            return None
        raise

    had_own = "from_pretrained" in Qwen3TTSModel.__dict__
    original_raw = Qwen3TTSModel.__dict__.get("from_pretrained")
    original_resolved = Qwen3TTSModel.from_pretrained

    mro_desc = original_raw
    if mro_desc is None:
        for base in Qwen3TTSModel.__mro__[1:]:
            if "from_pretrained" in base.__dict__:
                mro_desc = base.__dict__["from_pretrained"]
                break

    @classmethod
    def _sdpa_from_pretrained(cls: type[object], *args: object, **kwargs: object) -> object:
        if kwargs.get("attn_implementation") == "flash_attention_2":
            kwargs = dict(kwargs)
            kwargs["attn_implementation"] = "sdpa"
        if mro_desc is not None and hasattr(mro_desc, "__get__"):
            bound = mro_desc.__get__(None, cls)
            return bound(*args, **kwargs)
        return original_resolved(*args, **kwargs)

    Qwen3TTSModel.from_pretrained = _sdpa_from_pretrained  # type: ignore[method-assign]

    def _restore() -> None:
        if had_own:
            Qwen3TTSModel.from_pretrained = original_raw  # type: ignore[method-assign]
        elif "from_pretrained" in Qwen3TTSModel.__dict__:
            delattr(Qwen3TTSModel, "from_pretrained")

    return _restore


def _install_accelerator_project_dir_fallback(
    forwarded_args: Sequence[str],
) -> Callable[[], None] | None:
    """Wrap Accelerator.__init__ to supply project_dir when tensorboard logging lacks it."""
    output_model_path = _extract_output_model_path(forwarded_args)
    if output_model_path is None:
        return None

    try:
        from accelerate import Accelerator
    except ModuleNotFoundError as exc:
        if exc.name == "accelerate":
            return None
        raise

    default_project_dir = str(Path(output_model_path) / "logs")
    had_own = "__init__" in Accelerator.__dict__
    original_raw = Accelerator.__dict__.get("__init__")
    original_init = Accelerator.__init__

    mro_desc = original_raw
    if mro_desc is None:
        for base in Accelerator.__mro__[1:]:
            if "__init__" in base.__dict__:
                mro_desc = base.__dict__["__init__"]
                break

    def _project_dir_init(self: object, *args: object, **kwargs: object) -> None:
        if (
            kwargs.get("log_with")
            and kwargs.get("project_dir") is None
            and kwargs.get("project_config") is None
        ):
            kwargs = dict(kwargs)
            kwargs["project_dir"] = default_project_dir
        if mro_desc is not None and hasattr(mro_desc, "__get__"):
            bound = mro_desc.__get__(self, type(self))
            bound(*args, **kwargs)
            return
        original_init(self, *args, **kwargs)

    Accelerator.__init__ = _project_dir_init  # type: ignore[method-assign]

    def _restore() -> None:
        if had_own:
            Accelerator.__init__ = original_raw  # type: ignore[method-assign]
        elif "__init__" in Accelerator.__dict__:
            delattr(Accelerator, "__init__")

    return _restore


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching sft_12hz.py with HF snapshot, SDPA, and log dir guards."""
    train_script, forwarded_args = _parse_worker_args(argv)

    if not train_script.is_file():
        print(f"Error: Training script does not exist: {train_script}", file=sys.stderr)
        return 1

    try:
        resolved_args = _resolve_init_model_path_args(forwarded_args)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    resolved_script = train_script.resolve()
    script_dir = str(resolved_script.parent)
    original_argv = list(sys.argv)
    original_path = list(sys.path)
    restore_from_pretrained: Callable[[], None] | None = None
    restore_accelerator_init: Callable[[], None] | None = None

    if sys.platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    try:
        sys.path.insert(0, script_dir)
        sys.argv = [str(resolved_script), *resolved_args]
        restore_from_pretrained = _install_sdpa_fallback()
        restore_accelerator_init = _install_accelerator_project_dir_fallback(resolved_args)
        runpy.run_path(str(resolved_script), run_name="__main__")
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return int(exc.code)
        print(exc.code, file=sys.stderr)
        return 1
    finally:
        try:
            if restore_accelerator_init is not None:
                restore_accelerator_init()
        finally:
            try:
                if restore_from_pretrained is not None:
                    restore_from_pretrained()
            finally:
                sys.argv[:] = original_argv
                sys.path[:] = original_path

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
