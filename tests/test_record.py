"""Offline unit tests for qwen3_tts_ft.record."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from qwen3_tts_ft.audio import write_pcm16_wav
from qwen3_tts_ft.record import (
    DEFAULT_PROMPTS,
    CaptureBackendUnavailableError,
    DefaultCaptureBackend,
    RecordConfig,
    RecordError,
    load_prompts,
    run_recording_session,
)
from qwen3_tts_ft.runner import CommandResult


def _clean_take(duration_sec: float, sample_rate: int, *, amplitude: float = 0.25) -> np.ndarray:
    pause = min(0.6, duration_sec * 0.2)
    half_pause = round((pause / 2.0) * sample_rate)
    n_speech = max(1, round((duration_sec - pause) * sample_rate))
    t = np.arange(n_speech, dtype=np.float64) / float(sample_rate)
    return np.concatenate(
        [
            np.zeros(half_pause, dtype=np.float64),
            amplitude * np.sin(2.0 * np.pi * 230.0 * t),
            np.zeros(half_pause, dtype=np.float64),
        ]
    )


def _clipped_take(duration_sec: float, sample_rate: int) -> np.ndarray:
    n = round(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return np.clip(1.8 * np.sin(2.0 * np.pi * 230.0 * t), -1.0, 1.0)


def _noisy_take(duration_sec: float, sample_rate: int) -> np.ndarray:
    rng = np.random.default_rng(11)
    clean = _clean_take(duration_sec, sample_rate, amplitude=0.2)
    return np.clip(clean + rng.normal(0.0, 0.08, size=clean.shape), -1.0, 1.0)


class _ScriptedCaptureBackend:
    def __init__(self, takes: Sequence[np.ndarray]) -> None:
        self._takes = list(takes)
        self.calls: list[tuple[Path, int, float | None]] = []

    def capture(
        self,
        output_path: Path,
        *,
        sample_rate: int,
        duration_sec: float | None = None,
    ) -> Path:
        self.calls.append((output_path, sample_rate, duration_sec))
        idx = min(len(self.calls) - 1, len(self._takes) - 1)
        write_pcm16_wav(output_path, self._takes[idx], sample_rate)
        return output_path


def test_load_prompts_builtin_txt_jsonl_and_errors(tmp_path: Path) -> None:
    builtin = load_prompts()
    assert len(builtin) == len(DEFAULT_PROMPTS)
    assert all(isinstance(p, str) and p.strip() for p in builtin)

    txt_file = tmp_path / "prompts.txt"
    txt_file.write_text("# comment\nFirst prompt.\n\nSecond prompt.\n", encoding="utf-8")
    assert load_prompts(txt_file) == ["First prompt.", "Second prompt."]

    jsonl_file = tmp_path / "prompts.jsonl"
    jsonl_file.write_text(
        json.dumps({"text": "JSONL one."}) + "\n" + json.dumps({"prompt": "JSONL two."}) + "\n",
        encoding="utf-8",
    )
    assert load_prompts(jsonl_file) == ["JSONL one.", "JSONL two."]

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("# only comments\n\n", encoding="utf-8")
    with pytest.raises(RecordError):
        load_prompts(empty_file)


def test_recording_session_feedback_retake_skip_quit_and_resume(tmp_path: Path) -> None:
    prompts = ["Prompt one.", "Prompt two.", "Prompt three."]
    # Take 1: clipped (will retake), Take 2: noisy/clean? Make Take 2 clean 6.0s (accept),
    # Take 3: noisy (will skip), Take 4: clean 5.5s (accept at 48kHz on resume)
    backend = _ScriptedCaptureBackend(
        [
            _clipped_take(5.0, 48000),
            _clean_take(6.0, 48000),
            _noisy_take(5.0, 48000),
        ]
    )
    responses = iter(["invalid", "r", "a", "s", "q"])
    printed: list[str] = []

    out_dir = tmp_path / "session"
    res1 = run_recording_session(
        RecordConfig(output_dir=out_dir, sample_rate=48000, duration_sec=6.0),
        backend=backend,
        prompts=prompts,
        input_fn=lambda _prompt: next(responses),
        output_fn=printed.append,
    )

    assert res1.accepted_count == 1
    assert res1.skipped_count == 1
    assert res1.quit_early is False or res1.accepted_count == 1
    assert any("WARNING: clipping risk" in line for line in printed)
    assert any("WARNING: low estimated SNR" in line for line in printed)
    assert any("Unrecognized choice" in line for line in printed)
    assert res1.ref_audio_path is not None and res1.ref_audio_path.is_file()
    assert sf.info(str(res1.ref_audio_path)).samplerate == 48000

    # Resume same session: Prompt one is already completed, Prompt two and three remain
    backend2 = _ScriptedCaptureBackend([_clean_take(5.5, 48000), _clean_take(5.5, 48000)])
    responses2 = iter(["a", "q"])
    printed2: list[str] = []
    res2 = run_recording_session(
        RecordConfig(output_dir=out_dir, sample_rate=48000, duration_sec=5.5),
        backend=backend2,
        prompts=prompts,
        input_fn=lambda _prompt: next(responses2),
        output_fn=printed2.append,
    )
    assert res2.resumed_count == 1
    assert res2.accepted_count == 2
    assert res2.quit_early is True
    assert any("Resuming existing session" in line for line in printed2)

    rows = [
        json.loads(line)
        for line in res2.manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["text"] for row in rows] == ["Prompt one.", "Prompt two."]
    assert len({row["audio"] for row in rows}) == 2


def test_default_capture_backend_lazy_sounddevice_and_cli_fallbacks(tmp_path: Path) -> None:
    assert "sounddevice" not in sys.modules

    class _RecordingRunner:
        def __init__(self, *, returncode: int = 0) -> None:
            self.invocations: list[tuple[str, ...]] = []
            self.returncode = returncode

        def run(
            self,
            args: Sequence[str],
            *,
            cwd: str | Path | None = None,
            env: Mapping[str, str] | None = None,
            check: bool = True,
            timeout: float | None = None,
        ) -> CommandResult:
            del cwd, env, check, timeout
            argv = tuple(args)
            self.invocations.append(argv)
            if self.returncode != 0:
                from qwen3_tts_ft.runner import CommandExecutionError

                raise CommandExecutionError(
                    CommandResult(args=argv, returncode=self.returncode, stdout="", stderr="err")
                )
            out_path = Path(argv[argv.index("-ar") + 4] if argv[0] == "ffmpeg" else argv[-4])
            write_pcm16_wav(out_path, _clean_take(2.0, 24000), 24000)
            return CommandResult(args=argv, returncode=0, stdout="", stderr="")

    # 1. Fail closed when neither sounddevice nor CLI tools exist
    unavailable = DefaultCaptureBackend(
        which_fn=lambda _name: None,
        import_sounddevice_fn=lambda: (_ for _ in ()).throw(ImportError("no sounddevice")),
    )
    with pytest.raises(CaptureBackendUnavailableError):
        unavailable.capture(tmp_path / "fail.wav", sample_rate=24000, duration_sec=2.0)

    # 2. Lazy sounddevice path
    waited = {"called": False}
    fake_sd = SimpleNamespace(
        rec=lambda frames, samplerate, channels, dtype: np.zeros(
            (frames, channels), dtype=np.float32
        ),
        wait=lambda: waited.__setitem__("called", True),
    )
    sd_backend = DefaultCaptureBackend(import_sounddevice_fn=lambda: fake_sd)
    sd_out = sd_backend.capture(tmp_path / "sd.wav", sample_rate=24000, duration_sec=1.0)
    assert waited["called"] is True
    assert sf.info(str(sd_out)).samplerate == 24000

    # 3. Fallback to rec and ffmpeg on linux/darwin
    rec_runner = _RecordingRunner()
    rec_backend = DefaultCaptureBackend(
        runner=rec_runner,
        which_fn=lambda tool: "/usr/bin/rec" if tool == "rec" else None,
        import_sounddevice_fn=lambda: (_ for _ in ()).throw(ImportError("no sounddevice")),
    )
    rec_out = rec_backend.capture(tmp_path / "rec.wav", sample_rate=24000, duration_sec=2.0)
    assert rec_runner.invocations[0][0] == "rec"
    assert rec_out.is_file()

    ffmpeg_runner = _RecordingRunner()
    ffmpeg_backend = DefaultCaptureBackend(
        runner=ffmpeg_runner,
        which_fn=lambda tool: "/usr/bin/ffmpeg" if tool == "ffmpeg" else None,
        import_sounddevice_fn=lambda: (_ for _ in ()).throw(ImportError("no sounddevice")),
        platform="darwin",
    )
    ff_out = ffmpeg_backend.capture(tmp_path / "ff.wav", sample_rate=48000, duration_sec=2.0)
    assert ffmpeg_runner.invocations[0][:4] == ("ffmpeg", "-y", "-f", "avfoundation")
    assert ff_out.is_file()

    assert "sounddevice" not in sys.modules
