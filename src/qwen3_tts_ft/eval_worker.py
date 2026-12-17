"""Standalone synthesis helper executed inside the CUDA venv for per-epoch evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_SUPPORTED_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone checkpoint synthesis."""
    parser = argparse.ArgumentParser(
        prog="qwen3-tts-eval-worker",
        description="Synthesize evaluation WAVs from a Qwen3-TTS checkpoint directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a saved checkpoint-epoch-<N> directory.",
    )
    parser.add_argument(
        "--speaker",
        type=str,
        required=True,
        help="Speaker name registered during fine-tuning.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where prompt_NN.wav files will be written.",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        default=None,
        help="Evaluation prompt text (repeatable).",
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=None,
        help="Optional UTF-8 text file containing one evaluation prompt per line.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="English",
        help="Target spoken language passed to generate_custom_voice (default: English).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device map passed to from_pretrained (default: cuda:0).",
    )
    parser.add_argument(
        "--dtype",
        choices=_SUPPORTED_DTYPES,
        default="bfloat16",
        help="Model torch dtype name (default: bfloat16).",
    )
    return parser


def _load_prompts(
    prompts: Sequence[str] | None,
    prompts_file: Path | None,
) -> list[str]:
    collected: list[str] = []
    if prompts_file is not None:
        if not prompts_file.is_file():
            raise ValueError(f"Prompts file does not exist: {prompts_file}")
        for line in prompts_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                collected.append(stripped)
    if prompts is not None:
        for item in prompts:
            stripped = item.strip()
            if not stripped:
                raise ValueError("Prompts must not contain empty strings")
            collected.append(stripped)
    if not collected:
        raise ValueError("At least one non-empty --prompt or --prompts-file entry is required")
    return collected


def synthesize_checkpoint(
    checkpoint_dir: Path,
    speaker: str,
    output_dir: Path,
    prompts: Sequence[str],
    *,
    language: str = "English",
    device: str = "cuda:0",
    dtype: str = "bfloat16",
) -> list[Path]:
    """Load a checkpoint and synthesize prompt_NN.wav files using lazy GPU imports."""
    if not checkpoint_dir.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {checkpoint_dir}")
    if not speaker.strip():
        raise ValueError("Speaker name must be non-empty")
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {_SUPPORTED_DTYPES}")
    cleaned_prompts = [p.strip() for p in prompts]
    if not cleaned_prompts or any(not p for p in cleaned_prompts):
        raise ValueError("Prompts must be a non-empty sequence of non-empty strings")

    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    torch_dtype = getattr(torch, dtype, None)
    if torch_dtype is None:
        raise RuntimeError(f"torch.{dtype} is not available in the active PyTorch installation")

    model = Qwen3TTSModel.from_pretrained(
        str(checkpoint_dir),
        device_map=device,
        dtype=torch_dtype,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []
    for index, prompt in enumerate(cleaned_prompts, start=1):
        wavs, sample_rate = model.generate_custom_voice(
            text=prompt,
            language=language,
            speaker=speaker,
        )
        waveform = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        out_path = output_dir / f"prompt_{index:02d}.wav"
        sf.write(str(out_path), waveform, sample_rate)
        written_files.append(out_path)
    return written_files


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone checkpoint evaluation synthesis."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if not args.checkpoint.is_dir():
            raise ValueError(f"Checkpoint directory does not exist: {args.checkpoint}")
        if not args.speaker.strip():
            raise ValueError("Speaker name must be non-empty")
        if not args.language.strip():
            raise ValueError("Language must be non-empty")
        prompts = _load_prompts(args.prompts, args.prompts_file)
        written = synthesize_checkpoint(
            checkpoint_dir=args.checkpoint,
            speaker=args.speaker.strip(),
            output_dir=args.output_dir,
            prompts=prompts,
            language=args.language.strip(),
            device=args.device,
            dtype=args.dtype,
        )
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = {
        "checkpoint": str(args.checkpoint),
        "output_dir": str(args.output_dir),
        "files": [str(path) for path in written],
    }
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
