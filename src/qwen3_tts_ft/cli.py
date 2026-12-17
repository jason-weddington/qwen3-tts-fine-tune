"""Command-line interface for qwen3-tts-fine-tune."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from qwen3_tts_ft import (
    CommandExecutionError,
    CommandRunner,
    ConfigError,
    SubprocessRunner,
    VoiceRunConfig,
    __version__,
    load_config,
    save_config,
)
from qwen3_tts_ft.mlx_export import (
    DEFAULT_SMOKE_PREFIX,
    DEFAULT_SMOKE_TEXT,
    ExportBits,
    MlxExportError,
    export_mlx,
    parse_export_bits,
)

WAVE2_SUBCOMMANDS: tuple[str, ...] = (
    "curate",
    "record",
    "prepare",
    "train",
    "eval-epochs",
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


def _handle_export_mlx(args: argparse.Namespace) -> int:
    try:
        config: VoiceRunConfig | None = None
        if args.config is not None:
            config = load_config(args.config)

        speaker_name: str | None = (
            args.speaker_name
            if args.speaker_name is not None
            else (config.speaker_name if config is not None else None)
        )
        if speaker_name is None:
            print(
                "Error: --speaker-name is required unless --config provides speaker_name.",
                file=sys.stderr,
            )
            return 1

        bits: ExportBits
        if args.bits is not None:
            bits = parse_export_bits(args.bits)
        elif config is not None:
            bits = config.mlx_bits  # type: ignore[assignment]
        else:
            bits = 8

        runner: CommandRunner = (
            args.runner if getattr(args, "runner", None) is not None else SubprocessRunner()
        )
        report = export_mlx(
            args.checkpoint,
            args.output_dir,
            speaker_name,
            bits=bits,
            skip_smoke=args.skip_smoke,
            smoke_text=args.smoke_text,
            smoke_prefix=args.smoke_prefix,
            python_executable=args.python,
            runner=runner,
        )
    except (ConfigError, MlxExportError, CommandExecutionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Exported MLX model to {report.output_dir} (report: {report.report_path})")
    print(report.voice_cli_command)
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

    export_parser = subparsers.add_parser(
        "export-mlx",
        help="Convert and verify a fine-tuned checkpoint for Apple Silicon MLX.",
    )
    export_parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the fine-tuned Hugging Face checkpoint directory.",
    )
    export_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the converted MLX model.",
    )
    export_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional voice.toml configuration file supplying default speaker_name and mlx_bits.",
    )
    export_parser.add_argument(
        "--bits",
        type=str,
        default=None,
        help="Quantization/dtype mode: 4, 6, 8, bf16, or none (defaults to config mlx_bits or 8).",
    )
    export_parser.add_argument(
        "--speaker-name",
        type=str,
        default=None,
        help="Speaker ID to verify and pass to voice-cli (overrides --config speaker_name).",
    )
    export_parser.add_argument(
        "--skip-smoke",
        action="store_true",
        default=False,
        help="Skip mlx_audio.tts.generate verification WAV synthesis.",
    )
    export_parser.add_argument(
        "--smoke-text",
        type=str,
        default=DEFAULT_SMOKE_TEXT,
        help="Prompt text for mlx_audio.tts.generate verification.",
    )
    export_parser.add_argument(
        "--smoke-prefix",
        type=str,
        default=DEFAULT_SMOKE_PREFIX,
        help="Filename prefix for the smoke verification WAV.",
    )
    export_parser.add_argument(
        "--python",
        type=str,
        default=None,
        help="Python executable used to run mlx_audio modules (default: current interpreter).",
    )
    export_parser.set_defaults(handler=_handle_export_mlx)

    stub_help = {
        "curate": "Curate and score audio clips into a training manifest (not yet implemented).",
        "record": "Run guided 24/48 kHz prompt recording (not yet implemented).",
        "prepare": "Prepare 12Hz audio codes via Qwen3-TTS tokenizer (not yet implemented).",
        "train": "Launch CUDA SFT fine-tuning (not yet implemented).",
        "eval-epochs": "Synthesize validation prompts across saved epochs (not yet implemented).",
        "verify-env": "Verify local CUDA or MLX runtime environment (not yet implemented).",
    }
    for name in WAVE2_SUBCOMMANDS:
        sub = subparsers.add_parser(name, help=stub_help[name])
        sub.set_defaults(handler=_handle_unimplemented)

    return parser


def main(argv: Sequence[str] | None = None, *, runner: CommandRunner | None = None) -> int:
    """CLI entrypoint returning an integer exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    args.runner = runner
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
