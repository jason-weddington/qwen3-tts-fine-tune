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
    cuda,
    load_config,
    save_config,
)
from qwen3_tts_ft.audio import AudioError
from qwen3_tts_ft.config import DEFAULT_SAMPLE_RATE
from qwen3_tts_ft.curate import CurateConfig, CurationError, curate_dataset
from qwen3_tts_ft.extract import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_HOP_SEC,
    DEFAULT_MAX_DURATION_SEC,
    DEFAULT_MIN_DURATION_SEC,
    DEFAULT_MIN_MARGIN,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TRIM_EDGE_SEC,
    DEFAULT_WINDOW_SEC,
    SUPPORTED_BACKENDS,
    SUPPORTED_EMBED_DTYPES,
    ExtractConfig,
    ExtractionError,
    extract_speaker,
)
from qwen3_tts_ft.mlx_export import (
    DEFAULT_SMOKE_PREFIX,
    DEFAULT_SMOKE_TEXT,
    ExportBits,
    MlxExportError,
    export_mlx,
    parse_export_bits,
)
from qwen3_tts_ft.record import RecordConfig, RecordError, run_recording_session
from qwen3_tts_ft.transcribe import (
    DEFAULT_TRANSCRIBE_ENGINE,
    DEFAULT_TRANSCRIBE_LANGUAGE,
    DEFAULT_TRANSCRIBE_MODEL,
    SUPPORTED_TRANSCRIBE_ENGINES,
    TranscribeError,
    transcribe_directory,
    transcribe_file,
)

WAVE2_SUBCOMMANDS: tuple[str, ...] = ()


def _load_optional_config(path: Path | None) -> VoiceRunConfig | None:
    if path is None:
        return None
    return load_config(path)


def _resolve_voice_defaults(
    config_path: Path | None,
    speaker_override: str | None,
    sample_rate_override: int | None,
) -> tuple[str, int]:
    if config_path is not None:
        if not config_path.is_file():
            raise ConfigError(f"Config file not found: {config_path}")
        cfg = load_config(config_path)
        speaker = speaker_override if speaker_override is not None else cfg.speaker_name
        sample_rate = sample_rate_override if sample_rate_override is not None else cfg.sample_rate
    else:
        speaker = speaker_override if speaker_override is not None else "custom_speaker"
        sample_rate = (
            sample_rate_override if sample_rate_override is not None else DEFAULT_SAMPLE_RATE
        )

    validated = VoiceRunConfig(speaker_name=speaker, sample_rate=sample_rate)
    return validated.speaker_name, validated.sample_rate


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


def _handle_curate(args: argparse.Namespace) -> int:
    try:
        speaker_name, sample_rate = _resolve_voice_defaults(
            args.config,
            args.speaker,
            args.sample_rate,
        )
        curate_cfg = CurateConfig(
            source_dir=args.source,
            output_dir=args.output,
            speaker_name=speaker_name,
            sample_rate=sample_rate,
            target_minutes=args.target_minutes,
            min_duration_sec=args.min_duration_sec,
            max_duration_sec=args.max_duration_sec,
            min_snr_db=args.min_snr_db,
            max_clipping_ratio=args.max_clipping_ratio,
            allow_lossy=args.allow_lossy,
            split_long=args.split_long,
            edge_pad_sec=args.edge_pad_sec,
            ref_audio=args.ref_audio,
            transcribe_cmd=args.transcribe_cmd,
        )
        result = curate_dataset(curate_cfg)
    except (ConfigError, CurationError, AudioError, OSError) as exc:
        print(f"Error: curation failed: {exc}", file=sys.stderr)
        return 1

    if result.selected_count == 0:
        print(
            f"Error: 0 clips survived curation (see {result.report_path}).",
            file=sys.stderr,
        )
        return 1

    print(
        f"Curated {result.selected_count} clip(s) "
        f"({result.total_duration_sec / 60.0:.2f} min) into {result.manifest_path}"
    )
    return 0


def _handle_record(args: argparse.Namespace) -> int:
    try:
        speaker_name, sample_rate = _resolve_voice_defaults(
            args.config,
            args.speaker,
            args.sample_rate,
        )
        record_cfg = RecordConfig(
            output_dir=args.output,
            speaker_name=speaker_name,
            sample_rate=sample_rate,
            prompts_path=args.prompts,
            duration_sec=args.duration_sec,
            min_snr_db=args.min_snr_db,
            max_clipping_ratio=args.max_clipping_ratio,
        )
        result = run_recording_session(record_cfg)
    except (ConfigError, RecordError, AudioError, OSError) as exc:
        print(f"Error: recording failed: {exc}", file=sys.stderr)
        return 1

    if result.accepted_count == 0:
        print("Error: no takes were accepted.", file=sys.stderr)
        return 1

    print(
        f"Saved {result.accepted_count} take(s) "
        f"({result.total_duration_sec / 60.0:.2f} min) to {result.manifest_path}"
    )
    return 0


def _handle_verify_env(args: argparse.Namespace) -> int:
    try:
        _load_optional_config(args.config)
        result = cuda.verify_env(
            backend=args.backend,
            python_executable=args.python,
            cuda_venv=args.cuda_venv,
            mps_venv=args.mps_venv,
            qwen3_tts_repo=args.qwen3_tts_repo,
        )
    except (ConfigError, cuda.CudaPipelineError, CommandExecutionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if result.backend == "mps":
        print(
            f"Verified MPS env: python={result.python_version} torch={result.torch_version} "
            f"qwen_tts={result.qwen_tts_version} "
            f"device={result.gpu_name} ({result.vram_gb:.2f} GiB unified)"
        )
    else:
        print(
            f"Verified CUDA env: python={result.python_version} torch={result.torch_version} "
            f"cuda={result.cuda_version or 'unknown'} qwen_tts={result.qwen_tts_version} "
            f"gpu={result.gpu_name} ({result.vram_gb:.2f} GiB)"
        )
    return 0


def _handle_prepare(args: argparse.Namespace) -> int:
    try:
        config = _load_optional_config(args.config)
        result = cuda.prepare_dataset(
            args.input_jsonl,
            args.output_jsonl,
            config=config,
            tokenizer_model=args.tokenizer_model,
            device=args.device,
            backend=args.backend,
            python_executable=args.python,
            cuda_venv=args.cuda_venv,
            mps_venv=args.mps_venv,
            qwen3_tts_repo=args.qwen3_tts_repo,
        )
    except (ConfigError, cuda.CudaPipelineError, CommandExecutionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Prepared {result.record_count} record(s) into {result.output_jsonl}")
    return 0


def _handle_train(args: argparse.Namespace) -> int:
    try:
        config = _load_optional_config(args.config)
        result = cuda.train_model(
            args.train_jsonl,
            args.output_model_path,
            config=config,
            speaker_name=args.speaker,
            init_model_path=args.init_model_path,
            batch_size=args.batch_size,
            lr=args.lr,
            num_epochs=args.num_epochs,
            extra_args=tuple(args.extra_arg or ()),
            backend=args.backend,
            python_executable=args.python,
            cuda_venv=args.cuda_venv,
            mps_venv=args.mps_venv,
            qwen3_tts_repo=args.qwen3_tts_repo,
        )
    except (ConfigError, cuda.CudaPipelineError, CommandExecutionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Training finished for speaker '{result.speaker_name}'; "
        f"metadata saved to {result.metadata_path}"
    )
    return 0


def _handle_eval_epochs(args: argparse.Namespace) -> int:
    try:
        config = _load_optional_config(args.config)
        prompts = tuple(args.prompt) if args.prompt is not None else None
        result = cuda.eval_epochs(
            args.checkpoints_dir,
            args.output_dir,
            config=config,
            speaker_name=args.speaker,
            prompts=prompts,
            language=args.language,
            device=args.device,
            dtype=args.dtype,
            backend=args.backend,
            python_executable=args.python,
            cuda_venv=args.cuda_venv,
            mps_venv=args.mps_venv,
        )
    except (ConfigError, cuda.CudaPipelineError, CommandExecutionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Evaluated {len(result.epochs)} epoch checkpoint(s) for '{result.speaker_name}'; "
        f"report written to {result.report_path}"
    )
    return 0


def _handle_export_mlx(args: argparse.Namespace) -> int:
    try:
        config = _load_optional_config(args.config)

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


def _handle_extract_speaker(args: argparse.Namespace) -> int:
    try:
        _, sample_rate = _resolve_voice_defaults(args.config, None, args.sample_rate)
        runner: CommandRunner = (
            args.runner if getattr(args, "runner", None) is not None else SubprocessRunner()
        )
        extract_cfg = ExtractConfig(
            input_path=args.input_path,
            output_dir=args.output_dir,
            channel=args.channel,
            stream_index=args.stream_index,
            ref_voice=args.ref_voice,
            sample_rate=sample_rate,
            min_duration_sec=args.min_duration_sec,
            max_duration_sec=args.max_duration_sec,
            min_similarity=args.min_similarity,
            min_margin=args.min_margin,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            trim_edge_sec=args.trim_edge_sec,
            edge_pad_sec=args.edge_pad_sec,
            model=args.model,
            backend=args.backend,
            device=args.device,
            dtype=args.dtype,
            python_executable=args.python,
            mps_venv=args.mps_venv,
            cuda_venv=args.cuda_venv,
            clip_prefix=args.clip_prefix,
        )
        result = extract_speaker(extract_cfg, runner=runner)
    except (ConfigError, ExtractionError, AudioError, CommandExecutionError, OSError) as exc:
        print(f"Error: extraction failed: {exc}", file=sys.stderr)
        return 1

    if result.clip_count == 0:
        print(
            f"Error: 0 clips survived extraction (see {result.report_path}).",
            file=sys.stderr,
        )
        return 1

    print(
        f"Extracted {result.clip_count} clip(s) "
        f"({result.total_duration_sec / 60.0:.2f} min) into {result.clips_dir} "
        f"(report: {result.report_path})"
    )
    return 0


def _handle_transcribe_mlx(args: argparse.Namespace) -> int:
    if (args.input_dir is None) == (args.audio is None):
        print(
            "Error: specify exactly one of --input-dir or --audio.",
            file=sys.stderr,
        )
        return 1

    runner: CommandRunner = (
        args.runner if getattr(args, "runner", None) is not None else SubprocessRunner()
    )
    try:
        if args.audio is not None:
            transcript = transcribe_file(
                args.audio,
                model=args.model,
                engine=args.engine,
                language=args.language,
                prompt=args.prompt,
                python_executable=args.python,
                mlx_venv=args.mlx_venv,
                runner=runner,
            )
            if transcript:
                print(transcript)
            return 0

        result = transcribe_directory(
            args.input_dir,
            model=args.model,
            engine=args.engine,
            language=args.language,
            prompt=args.prompt,
            overwrite=args.overwrite,
            python_executable=args.python,
            mlx_venv=args.mlx_venv,
            runner=runner,
        )
    except (TranscribeError, CommandExecutionError, OSError) as exc:
        print(f"Error: transcription failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Transcribed {result.transcribed_count} file(s), "
        f"skipped {result.skipped_count} existing, "
        f"empty {result.empty_count} in {args.input_dir}"
    )
    return 0


def _handle_unimplemented(args: argparse.Namespace) -> int:
    print(f"Subcommand '{args.command}' is not yet implemented.", file=sys.stderr)
    return 1


def _add_cuda_env_flags(parser: argparse.ArgumentParser, *, include_repo: bool = True) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to voice.toml configuration file.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "mps"),
        default="auto",
        help="Training backend: auto, cuda, or mps (default: auto).",
    )
    parser.add_argument(
        "--cuda-venv",
        type=Path,
        default=None,
        help="Path to the isolated CUDA virtual environment (default: CUDA_VENV or .venv-cuda).",
    )
    parser.add_argument(
        "--mps-venv",
        type=Path,
        default=None,
        help="Path to the isolated MPS virtual environment (default: MPS_VENV or .venv-mps).",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=None,
        help="Explicit Python executable path inside the training environment.",
    )
    if include_repo:
        parser.add_argument(
            "--qwen3-tts-repo",
            type=Path,
            default=cuda.DEFAULT_QWEN3_TTS_REPO_DIR,
            help="Path to local QwenLM/Qwen3-TTS checkout (default: vendor/Qwen3-TTS).",
        )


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

    curate_parser = subparsers.add_parser(
        "curate",
        help="Curate Scriber or WAV/FLAC archives into train_raw.jsonl and ref.wav.",
    )
    curate_parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Optional voice.toml supplying default speaker_name and sample_rate.",
    )
    curate_parser.add_argument(
        "-s",
        "--source",
        type=Path,
        required=True,
        help="Source Scriber root/library directory or generic WAV/FLAC directory.",
    )
    curate_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Destination directory for curated clips, ref.wav, manifest, and report.",
    )
    curate_parser.add_argument(
        "--speaker",
        type=str,
        default=None,
        help="Override speaker_name from voice.toml.",
    )
    curate_parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Override target sample_rate (24000 or 48000 Hz).",
    )
    curate_parser.add_argument(
        "--target-minutes",
        type=float,
        default=20.0,
        help="Maximum curated speech duration in minutes (default: 20.0).",
    )
    curate_parser.add_argument(
        "--min-duration-sec",
        type=float,
        default=2.0,
        help="Minimum accepted clip duration in seconds (default: 2.0).",
    )
    curate_parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=12.0,
        help="Maximum accepted clip duration in seconds (default: 12.0).",
    )
    curate_parser.add_argument(
        "--min-snr-db",
        type=float,
        default=18.0,
        help="Minimum estimated SNR in dB (default: 18.0).",
    )
    curate_parser.add_argument(
        "--max-clipping-ratio",
        type=float,
        default=0.001,
        help="Maximum allowed clipped sample ratio (default: 0.001).",
    )
    curate_parser.add_argument(
        "--allow-lossy",
        action="store_true",
        default=False,
        help="Allow decoding lossy .m4a audio via ffmpeg/afconvert.",
    )
    curate_parser.add_argument(
        "--split-long",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Split clips exceeding max_duration_sec at quiet silence valleys (default: enabled).",
    )
    curate_parser.add_argument(
        "--edge-pad-sec",
        type=float,
        default=0.08,
        help="Padding kept around speech boundaries when splitting long clips (default: 0.08).",
    )
    curate_parser.add_argument(
        "--transcribe-cmd",
        type=str,
        default=None,
        help="External command template for transcribing multi-segment or split sub-clips.",
    )
    curate_parser.add_argument(
        "--ref-audio",
        type=Path,
        default=None,
        help="Optional explicit reference audio path to resample into ref.wav.",
    )
    curate_parser.set_defaults(handler=_handle_curate)

    record_parser = subparsers.add_parser(
        "record",
        help="Run guided native 24/48 kHz prompt recording into train_raw.jsonl and ref.wav.",
    )
    record_parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Optional voice.toml supplying default speaker_name and sample_rate.",
    )
    record_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Destination directory for recorded takes, ref.wav, and train_raw.jsonl.",
    )
    record_parser.add_argument(
        "--speaker",
        type=str,
        default=None,
        help="Override speaker_name from voice.toml.",
    )
    record_parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Override capture sample rate (24000 or 48000 Hz).",
    )
    record_parser.add_argument(
        "--prompts",
        type=Path,
        default=None,
        help="Optional custom prompts file (.txt or .jsonl).",
    )
    record_parser.add_argument(
        "--duration-sec",
        type=float,
        default=8.0,
        help="Capture duration per take in seconds (default: 8.0).",
    )
    record_parser.add_argument(
        "--min-snr-db",
        type=float,
        default=18.0,
        help="Minimum estimated SNR threshold for quality warnings (default: 18.0).",
    )
    record_parser.add_argument(
        "--max-clipping-ratio",
        type=float,
        default=0.001,
        help="Maximum clipping ratio threshold for quality warnings (default: 0.001).",
    )
    record_parser.set_defaults(handler=_handle_record)

    verify_parser = subparsers.add_parser(
        "verify-env",
        help=(
            "Verify CUDA or Apple Silicon MPS virtual environment, "
            "PyTorch, qwen-tts, and Qwen3-TTS scripts."
        ),
    )
    _add_cuda_env_flags(verify_parser, include_repo=True)
    verify_parser.set_defaults(handler=_handle_verify_env)

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Validate raw JSONL manifest and run QwenLM/Qwen3-TTS prepare_data.py.",
    )
    prepare_parser.add_argument(
        "--input-jsonl",
        type=Path,
        required=True,
        help="Input raw training JSONL manifest.",
    )
    prepare_parser.add_argument(
        "--output-jsonl",
        type=Path,
        required=True,
        help="Destination JSONL path with 12Hz audio codes.",
    )
    prepare_parser.add_argument(
        "--tokenizer-model",
        type=str,
        default=None,
        help="Override tokenizer model ID or path.",
    )
    prepare_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=(
            "Target PyTorch device for tokenizer encoding "
            f"(default: {cuda.DEFAULT_MPS_DEVICE} for mps, {cuda.DEFAULT_DEVICE} for cuda)."
        ),
    )
    _add_cuda_env_flags(prepare_parser, include_repo=True)
    prepare_parser.set_defaults(handler=_handle_prepare)

    train_parser = subparsers.add_parser(
        "train",
        help="Launch QwenLM/Qwen3-TTS sft_12hz.py fine-tuning in the CUDA or MPS environment.",
    )
    train_parser.add_argument(
        "--train-jsonl",
        type=Path,
        required=True,
        help="Prepared training JSONL file produced by prepare_data.py.",
    )
    train_parser.add_argument(
        "--output-model-path",
        type=Path,
        required=True,
        help="Directory where epoch checkpoints and run_metadata.json will be written.",
    )
    train_parser.add_argument(
        "--speaker",
        type=str,
        default=None,
        help="Speaker identifier (overrides voice.toml speaker_name).",
    )
    train_parser.add_argument(
        "--init-model-path",
        type=str,
        default=None,
        help="Initial base model ID or path (overrides voice.toml base_model).",
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size (overrides voice.toml batch_size).",
    )
    train_parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides voice.toml learning_rate).",
    )
    train_parser.add_argument(
        "--num-epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides voice.toml num_epochs).",
    )
    train_parser.add_argument(
        "--extra-arg",
        action="append",
        default=None,
        help=(
            "Extra CLI token passed verbatim to sft_12hz.py "
            "(repeatable; use --extra-arg=--flag for dash-prefixed values)."
        ),
    )
    _add_cuda_env_flags(train_parser, include_repo=True)
    train_parser.set_defaults(handler=_handle_train)

    eval_parser = subparsers.add_parser(
        "eval-epochs",
        help="Synthesize evaluation WAVs across all checkpoint-epoch-<N> directories.",
    )
    eval_parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        required=True,
        help="Directory containing checkpoint-epoch-<N> subdirectories.",
    )
    eval_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where epoch-<N> WAV folders and eval_report.json will be written.",
    )
    eval_parser.add_argument(
        "--speaker",
        type=str,
        default=None,
        help="Speaker identifier (overrides voice.toml speaker_name).",
    )
    eval_parser.add_argument(
        "--prompt",
        action="append",
        default=None,
        help="Evaluation prompt text (repeatable; defaults to built-in prompt suite).",
    )
    eval_parser.add_argument(
        "--language",
        type=str,
        default=cuda.DEFAULT_LANGUAGE,
        help=f"Synthesis language (default: {cuda.DEFAULT_LANGUAGE}).",
    )
    eval_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=(
            "Torch device map "
            f"(default: {cuda.DEFAULT_MPS_DEVICE} for mps, {cuda.DEFAULT_DEVICE} for cuda)."
        ),
    )
    eval_parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default=cuda.DEFAULT_DTYPE,
        help=f"Model dtype (default: {cuda.DEFAULT_DTYPE}).",
    )
    _add_cuda_env_flags(eval_parser, include_repo=False)
    eval_parser.set_defaults(handler=_handle_eval_epochs)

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

    extract_parser = subparsers.add_parser(
        "extract-speaker",
        help="Extract clean single-speaker WAV clips from a 1-on-1 meeting recording.",
    )
    extract_parser.add_argument(
        "-i",
        "--input",
        dest="input_path",
        type=Path,
        required=True,
        help="Path to the 1-on-1 meeting audio/video recording.",
    )
    extract_parser.add_argument(
        "-o",
        "--output-dir",
        "--output",
        dest="output_dir",
        type=Path,
        required=True,
        help="Destination directory for extracted WAV clips and extraction_report.json.",
    )
    extract_parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Optional voice.toml supplying default sample_rate.",
    )
    extract_parser.add_argument(
        "--channel",
        type=str,
        default=None,
        help="Extract a dedicated channel ('left', 'right', or 0-based channel index).",
    )
    extract_parser.add_argument(
        "--stream-index",
        type=int,
        default=None,
        help="Optional 0-based audio stream index extracted via ffmpeg -map 0:a:<N>.",
    )
    extract_parser.add_argument(
        "--ref-voice",
        type=Path,
        default=None,
        help="Reference target-speaker WAV/FLAC for mixed single-track 1-on-1 isolation.",
    )
    extract_parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Target output WAV sample rate (24000 or 48000 Hz).",
    )
    extract_parser.add_argument(
        "--min-duration-sec",
        type=float,
        default=DEFAULT_MIN_DURATION_SEC,
        help=f"Minimum extracted clip duration in seconds (default: {DEFAULT_MIN_DURATION_SEC}).",
    )
    extract_parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=DEFAULT_MAX_DURATION_SEC,
        help=f"Maximum extracted clip duration in seconds (default: {DEFAULT_MAX_DURATION_SEC}).",
    )
    extract_parser.add_argument(
        "--min-similarity",
        type=float,
        default=DEFAULT_MIN_SIMILARITY,
        help=f"Minimum cosine similarity to --ref-voice (default: {DEFAULT_MIN_SIMILARITY}).",
    )
    extract_parser.add_argument(
        "--min-margin",
        type=float,
        default=DEFAULT_MIN_MARGIN,
        help=f"Minimum target minus other-speaker cosine margin (default: {DEFAULT_MIN_MARGIN}).",
    )
    extract_parser.add_argument(
        "--window-sec",
        type=float,
        default=DEFAULT_WINDOW_SEC,
        help=f"Sliding embedding window length in seconds (default: {DEFAULT_WINDOW_SEC}).",
    )
    extract_parser.add_argument(
        "--hop-sec",
        type=float,
        default=DEFAULT_HOP_SEC,
        help=f"Sliding embedding window hop in seconds (default: {DEFAULT_HOP_SEC}).",
    )
    extract_parser.add_argument(
        "--trim-edge-sec",
        type=float,
        default=DEFAULT_TRIM_EDGE_SEC,
        help=(
            "Seconds trimmed from target boundaries adjacent to rejected/other speech "
            f"(default: {DEFAULT_TRIM_EDGE_SEC})."
        ),
    )
    extract_parser.add_argument(
        "--edge-pad-sec",
        type=float,
        default=0.08,
        help="Padding kept around silence valleys when splitting long segments (default: 0.08).",
    )
    extract_parser.add_argument(
        "--clip-prefix",
        type=str,
        default="clip",
        help="Filename prefix for extracted WAV clips (default: clip).",
    )
    extract_parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help=f"Qwen3-TTS speaker encoder model ID or path (default: {DEFAULT_EMBED_MODEL}).",
    )
    extract_parser.add_argument(
        "--backend",
        choices=sorted(SUPPORTED_BACKENDS),
        default="auto",
        help="Embedding worker backend: auto, mps, or cuda (default: auto).",
    )
    extract_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Explicit PyTorch device passed to speaker_embed_worker.py.",
    )
    extract_parser.add_argument(
        "--dtype",
        choices=sorted(SUPPORTED_EMBED_DTYPES),
        default="float32",
        help="Torch dtype passed to speaker_embed_worker.py (default: float32).",
    )
    extract_parser.add_argument(
        "--python",
        type=str,
        default=None,
        help="Explicit Python executable for speaker_embed_worker.py.",
    )
    extract_parser.add_argument(
        "--mps-venv",
        type=Path,
        default=None,
        help="Path to Apple Silicon MPS virtual environment (default: MPS_VENV or .venv-mps).",
    )
    extract_parser.add_argument(
        "--cuda-venv",
        type=Path,
        default=None,
        help="Path to CUDA virtual environment (default: CUDA_VENV or .venv-cuda).",
    )
    extract_parser.set_defaults(handler=_handle_extract_speaker)

    transcribe_parser = subparsers.add_parser(
        "transcribe-mlx",
        help="Offline Apple Silicon MLX transcription for clip folders or single WAV files.",
    )
    transcribe_parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory of .wav/.flac files to batch-transcribe into sibling .txt sidecars.",
    )
    transcribe_parser.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Single .wav/.flac file to transcribe to stdout (for --transcribe-cmd).",
    )
    transcribe_parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_TRANSCRIBE_MODEL,
        help=f"MLX ASR model ID or local path (default: {DEFAULT_TRANSCRIBE_MODEL}).",
    )
    transcribe_parser.add_argument(
        "--engine",
        choices=sorted(SUPPORTED_TRANSCRIBE_ENGINES),
        default=DEFAULT_TRANSCRIBE_ENGINE,
        help=f"MLX ASR backend engine (default: {DEFAULT_TRANSCRIBE_ENGINE}).",
    )
    transcribe_parser.add_argument(
        "--language",
        type=str,
        default=DEFAULT_TRANSCRIBE_LANGUAGE,
        help=f"Spoken language code (default: {DEFAULT_TRANSCRIBE_LANGUAGE}).",
    )
    transcribe_parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional initial prompt hint passed when supported by the backend.",
    )
    transcribe_parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Re-transcribe files even when a non-empty sibling .txt sidecar already exists.",
    )
    transcribe_parser.add_argument(
        "--python",
        type=str,
        default=None,
        help="Explicit Python executable inside the MLX environment.",
    )
    transcribe_parser.add_argument(
        "--mlx-venv",
        type=Path,
        default=None,
        help="Path to the MLX virtual environment (default: MLX_VENV or current Python).",
    )
    transcribe_parser.set_defaults(handler=_handle_transcribe_mlx)

    stub_help: dict[str, str] = {}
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
