"""Command-line interface for qwen3-tts-fine-tune."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from qwen3_tts_ft import ConfigError, VoiceRunConfig, __version__, save_config

WAVE2_SUBCOMMANDS: tuple[str, ...] = (
    "curate",
    "record",
    "prepare",
    "train",
    "eval-epochs",
    "export-mlx",
    "verify-env",
)


def _handle_init(args: argparse.Namespace) -> int:
    try:
        config = VoiceRunConfig(speaker_name=args.speaker)
    except ConfigError as exc:
        print(f"Error: invalid configuration: {exc}", file=sys.stderr)
        return 1

    try:
        written = save_config(config, args.output, overwrite=args.force)
    except FileExistsError:
        print(
            f"Error: config file already exists at {args.output}; pass --force to overwrite.",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(f"Error: failed to write config file {args.output}: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote starter voice config to {written}")
    return 0


def _handle_unimplemented(args: argparse.Namespace) -> int:
    print(f"Subcommand '{args.command}' is not yet implemented.", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser for qwen3-tts-ft."""
    parser = argparse.ArgumentParser(
        prog="qwen3-tts-ft",
        description="Reusable voice-agnostic fine-tuning harness for Qwen3-TTS.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init",
        help="Write a starter voice.toml configuration file.",
    )
    init_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("voice.toml"),
        help="Destination path for the generated voice.toml (default: voice.toml).",
    )
    init_parser.add_argument(
        "--speaker",
        type=str,
        default="custom_speaker",
        help="Speaker identifier written to speaker_name (default: custom_speaker).",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite the output file if it already exists.",
    )
    init_parser.set_defaults(handler=_handle_init)

    stub_help = {
        "curate": "Curate and score audio clips into a training manifest (not yet implemented).",
        "record": "Run guided 24/48 kHz prompt recording (not yet implemented).",
        "prepare": "Prepare 12Hz audio codes via Qwen3-TTS tokenizer (not yet implemented).",
        "train": "Launch CUDA SFT fine-tuning (not yet implemented).",
        "eval-epochs": "Synthesize validation prompts across saved epochs (not yet implemented).",
        "export-mlx": (
            "Convert and quantize a checkpoint for Apple Silicon MLX (not yet implemented)."
        ),
        "verify-env": "Verify local CUDA or MLX runtime environment (not yet implemented).",
    }
    for name in WAVE2_SUBCOMMANDS:
        sub = subparsers.add_parser(name, help=stub_help[name])
        sub.set_defaults(handler=_handle_unimplemented)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning an integer exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
