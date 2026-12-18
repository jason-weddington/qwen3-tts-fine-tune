"""qwen3-tts-fine-tune core package."""

from __future__ import annotations

from qwen3_tts_ft.config import (
    ConfigError,
    VoiceRunConfig,
    dump_config,
    load_config,
    save_config,
)
from qwen3_tts_ft.extract import (
    ExtractConfig,
    ExtractionError,
    ExtractionResult,
    SegmentAuditRecord,
    SpeakerEmbedder,
    SubprocessSpeakerEmbedder,
    extract_speaker,
)
from qwen3_tts_ft.runner import (
    CommandExecutionError,
    CommandResult,
    CommandRunner,
    SubprocessRunner,
)
from qwen3_tts_ft.transcribe import (
    TranscribeConfig,
    TranscribeError,
    TranscribeFileRecord,
    TranscribeResult,
    transcribe_audio,
    transcribe_directory,
    transcribe_file,
)

__version__ = "0.1.0"

__all__ = [
    "CommandExecutionError",
    "CommandResult",
    "CommandRunner",
    "ConfigError",
    "ExtractConfig",
    "ExtractionError",
    "ExtractionResult",
    "SegmentAuditRecord",
    "SpeakerEmbedder",
    "SubprocessRunner",
    "SubprocessSpeakerEmbedder",
    "TranscribeConfig",
    "TranscribeError",
    "TranscribeFileRecord",
    "TranscribeResult",
    "VoiceRunConfig",
    "__version__",
    "dump_config",
    "extract_speaker",
    "load_config",
    "save_config",
    "transcribe_audio",
    "transcribe_directory",
    "transcribe_file",
]
