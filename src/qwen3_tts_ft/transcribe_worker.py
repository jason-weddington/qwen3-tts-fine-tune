"""Standalone Apple Silicon MLX ASR worker executed in a single model load."""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_WHISPER_PROCESSOR_REPO = "openai/whisper-large-v3-turbo"
_WHISPER_REPO_SUFFIXES: tuple[str, ...] = ("-mlx", "-4bit", "-8bit", "-fp16", "-bf16", "-q4", "-q8")
DEFAULT_LANGUAGE = "en"
DEFAULT_ENGINE = "auto"
SUPPORTED_ENGINES: tuple[str, ...] = ("auto", "mlx-audio", "mlx-whisper")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Apple Silicon MLX transcription."""
    parser = argparse.ArgumentParser(
        prog="qwen3-tts-transcribe-worker",
        description="Transcribe one or more audio files in a single MLX ASR model load.",
    )
    parser.add_argument(
        "--files-json",
        type=Path,
        default=None,
        help="Path to JSON file containing a list of audio paths or {'files': [...]}.",
    )
    parser.add_argument(
        "--audio",
        action="append",
        dest="audio_files",
        default=None,
        help="Audio file path to transcribe (repeatable).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"MLX ASR model ID or local path (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--engine",
        choices=SUPPORTED_ENGINES,
        default=DEFAULT_ENGINE,
        help=f"ASR backend engine (default: {DEFAULT_ENGINE}).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=DEFAULT_LANGUAGE,
        help=f"Spoken language code (default: {DEFAULT_LANGUAGE}).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional initial prompt hint passed when supported by the backend.",
    )
    return parser


def _filter_kwargs_for_callable(
    fn: Any,
    *,
    language: str | None,
    prompt: str | None,
    include_verbose: bool = True,
    allow_var_kw_fallback: bool = False,
) -> dict[str, Any]:
    sig = inspect.signature(fn)
    accepted: set[str] = set()
    has_var_kw = False
    for name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            accepted.add(name)
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True

    kwargs: dict[str, Any] = {}
    if language is not None and ("language" in accepted or (allow_var_kw_fallback and has_var_kw)):
        kwargs["language"] = language

    if prompt is not None:
        if "initial_prompt" in accepted or (allow_var_kw_fallback and has_var_kw):
            kwargs["initial_prompt"] = prompt
        elif "prompt" in accepted:
            kwargs["prompt"] = prompt

    if include_verbose and ("verbose" in accepted or (allow_var_kw_fallback and has_var_kw)):
        kwargs["verbose"] = False

    return kwargs


def _infer_whisper_processor_repo(model_name: str) -> str:
    cleaned = model_name.strip().replace("\\", "/").rstrip("/")
    leaf = cleaned.rsplit("/", 1)[-1]
    stripped = leaf.lower()
    while True:
        matched = next(
            (suffix for suffix in _WHISPER_REPO_SUFFIXES if stripped.endswith(suffix)),
            None,
        )
        if matched is None:
            break
        stripped = stripped[: -len(matched)]
    if stripped.startswith("whisper-") and stripped[len("whisper-") :].strip():
        return f"openai/{stripped}"
    return DEFAULT_WHISPER_PROCESSOR_REPO


def _ensure_whisper_processor(asr_model: Any, model_name: str) -> None:
    if not hasattr(asr_model, "_processor") or getattr(asr_model, "_processor", None) is not None:
        return
    processor_repo = _infer_whisper_processor_repo(model_name)
    from transformers import WhisperProcessor

    asr_model._processor = WhisperProcessor.from_pretrained(processor_repo)


def _extract_transcript_text(result: Any) -> str:
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        text_val = result.get("text")
        if isinstance(text_val, str):
            return text_val.strip()
        segments = result.get("segments")
        if isinstance(segments, list):
            parts = [
                seg.get("text", "").strip()
                for seg in segments
                if isinstance(seg, dict) and isinstance(seg.get("text"), str)
            ]
            return " ".join(part for part in parts if part).strip()
        raise ValueError("ASR result dict missing string 'text' or 'segments' field")
    text_attr = getattr(result, "text", None)
    if isinstance(text_attr, str):
        return text_attr.strip()
    segments_attr = getattr(result, "segments", None)
    if isinstance(segments_attr, list):
        parts = []
        for seg in segments_attr:
            if isinstance(seg, dict) and isinstance(seg.get("text"), str):
                stripped = seg["text"].strip()
            elif isinstance(getattr(seg, "text", None), str):
                stripped = seg.text.strip()
            else:
                stripped = ""
            if stripped:
                parts.append(stripped)
        return " ".join(parts).strip()
    raise ValueError(f"Unsupported ASR output type: {type(result).__name__}")


def transcribe_files(
    audio_files: Sequence[str | Path],
    *,
    model: str = DEFAULT_MODEL,
    engine: str = DEFAULT_ENGINE,
    language: str = DEFAULT_LANGUAGE,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Load an Apple Silicon MLX ASR model once and transcribe all audio_files."""
    if isinstance(audio_files, (str, bytes, bytearray)) or not isinstance(audio_files, Sequence):
        raise ValueError("audio_files must be a non-empty sequence of paths")
    if not audio_files:
        raise ValueError("At least one audio file is required")
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported engine {engine!r}; expected one of {SUPPORTED_ENGINES}")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string")

    cleaned_model = model.strip()
    cleaned_language = language.strip()
    cleaned_prompt = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None

    resolved_items: list[tuple[str, Path]] = []
    for raw_item in audio_files:
        raw_str = str(raw_item)
        if not raw_str.strip():
            raise ValueError("audio_files must not contain empty paths")
        path_obj = Path(raw_item)
        if not path_obj.is_file():
            raise ValueError(f"Audio file does not exist: {path_obj}")
        resolved_items.append((raw_str, path_obj))

    transcripts: dict[str, str] = {}
    resolved_engine: str

    with contextlib.redirect_stdout(sys.stderr):
        load_model_fn = None
        if engine in {"auto", "mlx-audio"}:
            try:
                from mlx_audio.stt.utils import load_model as _load_model

                load_model_fn = _load_model
            except ImportError:
                if engine == "mlx-audio":
                    raise

        if load_model_fn is not None:
            resolved_engine = "mlx-audio"
            asr_model = load_model_fn(cleaned_model)
            _ensure_whisper_processor(asr_model, cleaned_model)
            gen_kwargs = _filter_kwargs_for_callable(
                asr_model.generate,
                language=cleaned_language,
                prompt=cleaned_prompt,
                include_verbose=True,
                allow_var_kw_fallback=False,
            )
            for raw_str, path_obj in resolved_items:
                out = asr_model.generate(str(path_obj), **gen_kwargs)
                transcripts[raw_str] = _extract_transcript_text(out)
        else:
            resolved_engine = "mlx-whisper"
            import mlx_whisper

            whisper_kwargs = _filter_kwargs_for_callable(
                mlx_whisper.transcribe,
                language=cleaned_language,
                prompt=cleaned_prompt,
                include_verbose=True,
                allow_var_kw_fallback=True,
            )
            for raw_str, path_obj in resolved_items:
                out = mlx_whisper.transcribe(
                    str(path_obj),
                    path_or_hf_repo=cleaned_model,
                    **whisper_kwargs,
                )
                transcripts[raw_str] = _extract_transcript_text(out)

    return {
        "engine": resolved_engine,
        "model": cleaned_model,
        "language": cleaned_language,
        "transcripts": transcripts,
    }


def _collect_input_paths(files_json: Path | None, audio_files: Sequence[str] | None) -> list[str]:
    collected: list[str] = []
    if files_json is not None:
        if not files_json.is_file():
            raise ValueError(f"Files JSON does not exist: {files_json}")
        parsed = json.loads(files_json.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            if "files" not in parsed:
                raise ValueError("Files JSON object must contain a 'files' key")
            raw_list = parsed["files"]
        elif isinstance(parsed, list):
            raw_list = parsed
        else:
            raise ValueError(f"Files JSON must be a list or object, got {type(parsed).__name__}")
        if not isinstance(raw_list, list):
            raise ValueError(f"'files' must be a JSON array, got {type(raw_list).__name__}")
        for idx, item in enumerate(raw_list):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"files[{idx}] must be a non-empty path string")
            collected.append(item)

    if audio_files is not None:
        for idx, item in enumerate(audio_files):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"--audio[{idx}] must be a non-empty path string")
            collected.append(item)

    if not collected:
        raise ValueError("At least one audio path via --files-json or --audio is required")
    return collected


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Apple Silicon MLX transcription."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        paths = _collect_input_paths(args.files_json, args.audio_files)
        payload = transcribe_files(
            paths,
            model=args.model,
            engine=args.engine,
            language=args.language,
            prompt=args.prompt,
        )
    except (ValueError, OSError, RuntimeError, ImportError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
