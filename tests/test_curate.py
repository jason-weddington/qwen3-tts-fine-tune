"""Offline unit tests for qwen3_tts_ft.curate."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from qwen3_tts_ft.audio import write_pcm16_wav
from qwen3_tts_ft.curate import (
    CommandTranscriber,
    CurateConfig,
    CurationError,
    curate_dataset,
)
from qwen3_tts_ft.runner import CommandResult


def _make_clean_clip(
    duration_sec: float,
    sample_rate: int = 24000,
    *,
    amplitude: float = 0.25,
    pause_sec: float = 0.6,
) -> np.ndarray:
    speech_sec = max(0.2, duration_sec - pause_sec)
    half_pause = round((pause_sec / 2.0) * sample_rate)
    n_speech = round(speech_sec * sample_rate)
    t = np.arange(n_speech, dtype=np.float64) / float(sample_rate)
    speech = amplitude * np.sin(2.0 * np.pi * 240.0 * t)
    return np.concatenate(
        [
            np.zeros(half_pause, dtype=np.float64),
            speech,
            np.zeros(half_pause, dtype=np.float64),
        ]
    )


def _make_noisy_clip(duration_sec: float, sample_rate: int = 24000) -> np.ndarray:
    rng = np.random.default_rng(7)
    clean = _make_clean_clip(duration_sec, sample_rate, amplitude=0.2)
    return np.clip(clean + rng.normal(0.0, 0.08, size=clean.shape), -1.0, 1.0)


def _make_clipped_clip(duration_sec: float, sample_rate: int = 24000) -> np.ndarray:
    n = round(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return np.clip(1.8 * np.sin(2.0 * np.pi * 240.0 * t), -1.0, 1.0)


class _FakeTranscriber:
    def __init__(self, prefix: str = "transcribed") -> None:
        self.calls: list[Path] = []
        self.prefix = prefix

    def transcribe(self, audio_path: Path) -> str:
        self.calls.append(audio_path)
        return f"{self.prefix} clip {len(self.calls)}"


class _FakeDecodeRunner:
    def __init__(self, *, mode: str = "ffmpeg_ok") -> None:
        self.mode = mode
        self.invocations: list[tuple[str, ...]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> CommandResult:
        del cwd, env, timeout
        argv = tuple(args)
        self.invocations.append(argv)
        exe = argv[0]

        if exe == "ffmpeg":
            if self.mode == "ffmpeg_missing":
                raise FileNotFoundError("ffmpeg not found")
            if self.mode in ("ffmpeg_fail", "both_fail"):
                return CommandResult(args=argv, returncode=1, stdout="", stderr="ffmpeg error")
            out_path = Path(argv[-1])
            write_pcm16_wav(out_path, _make_clean_clip(5.5, 24000), 24000)
            return CommandResult(args=argv, returncode=0, stdout="", stderr="")

        if exe == "afconvert":
            if self.mode in ("both_fail", "afconvert_missing"):
                return CommandResult(args=argv, returncode=1, stdout="", stderr="afconvert error")
            out_path = Path(argv[-1])
            write_pcm16_wav(out_path, _make_clean_clip(5.5, 24000), 24000)
            return CommandResult(args=argv, returncode=0, stdout="", stderr="")

        if exe == "fake-asr":
            audio_arg = argv[-1]
            return CommandResult(
                args=argv,
                returncode=0,
                stdout=f"subclip transcript for {Path(audio_arg).stem}\n",
                stderr="",
            )

        return CommandResult(args=argv, returncode=1, stdout="", stderr="unknown command")


def test_curate_scriber_single_segment_raw_transcript_and_mic_log(tmp_path: Path) -> None:
    scriber_root = tmp_path / "scriber"
    entry1 = scriber_root / "library" / "rec_001"
    entry2 = scriber_root / "library" / "rec_002"
    (entry1 / "segments").mkdir(parents=True)
    (entry2 / "segments").mkdir(parents=True)

    # Entry 1: prefers segments/segment-001.wav and transcript.raw.txt over audio.m4a/transcript.txt
    write_pcm16_wav(entry1 / "segments" / "segment-001.wav", _make_clean_clip(6.0), 24000)
    (entry1 / "audio.m4a").write_bytes(b"lossy-placeholder")
    (entry1 / "transcript.raw.txt").write_text("uh hello raw spoken world", encoding="utf-8")
    (entry1 / "transcript.txt").write_text("Hello edited world.", encoding="utf-8")
    (entry1 / "entry.json").write_text(
        json.dumps({"id": "rec_001", "timestamp": "2026-01-01T10:00:00Z"}),
        encoding="utf-8",
    )

    # Entry 2: unmatched in microphone-log.jsonl, clean 4s clip
    write_pcm16_wav(entry2 / "segments" / "segment-001.wav", _make_clean_clip(4.0), 24000)
    (entry2 / "transcript.txt").write_text("Second entry transcript.", encoding="utf-8")

    (scriber_root / "microphone-log.jsonl").write_text(
        json.dumps({"entry_id": "rec_001", "device": "Studio Mic", "quietest_rms": -62.5}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "curated"
    result = curate_dataset(CurateConfig(source_dir=scriber_root, output_dir=out_dir))

    assert result.selected_count == 2
    assert result.ref_audio_path is not None and result.ref_audio_path.is_file()
    # Clean 6.0s clip falls in 5.0-8.0s ref window
    manifest_rows = [
        json.loads(line)
        for line in result.manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(manifest_rows) == 2
    texts = {row["text"] for row in manifest_rows}
    assert "uh hello raw spoken world" in texts
    assert "Second entry transcript." in texts
    assert all(Path(row["audio"]).is_file() for row in manifest_rows)
    assert all(row["ref_audio"] == str(result.ref_audio_path) for row in manifest_rows)

    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    by_entry = {clip["entry_id"]: clip for clip in report["clips"]}
    assert by_entry["rec_001"]["mic_device"] == "Studio Mic"
    assert by_entry["rec_001"]["mic_quietest_rms"] == -62.5
    assert by_entry["rec_001"]["transcript_source"] == "transcript.raw.txt"
    assert by_entry["rec_002"]["mic_device"] is None
    assert by_entry["rec_002"]["mic_quietest_rms"] is None


def test_curate_multi_segment_and_split_never_copy_whole_entry_transcript(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    multi_entry = lib_dir / "multi_01"
    (multi_entry / "segments").mkdir(parents=True)
    write_pcm16_wav(multi_entry / "segments" / "segment-001.wav", _make_clean_clip(3.5), 24000)
    write_pcm16_wav(multi_entry / "segments" / "segment-002.wav", _make_clean_clip(3.5), 24000)
    (multi_entry / "transcript.raw.txt").write_text("whole entry transcript", encoding="utf-8")

    # Long single clip (15s with central 1s silence valley)
    long_entry = lib_dir / "long_01"
    (long_entry / "segments").mkdir(parents=True)
    t1 = _make_clean_clip(5.5, 24000, pause_sec=0.2)
    silence = np.zeros(24000, dtype=np.float64)
    t2 = _make_clean_clip(5.5, 24000, pause_sec=0.2)
    # 5.5 + 1.0 + 5.5 = 12.0s; make slightly longer (>12.0s) so splitting triggers
    long_audio = np.concatenate([t1, _make_clean_clip(2.0, 24000, pause_sec=0.0), silence, t2])
    write_pcm16_wav(long_entry / "segments" / "segment-001.wav", long_audio, 24000)
    (long_entry / "transcript.raw.txt").write_text("long entry whole text", encoding="utf-8")

    # Without transcriber: multi-segment and split sub-clips fail closed with needs_transcription
    out_none = tmp_path / "out_none"
    res_none = curate_dataset(CurateConfig(source_dir=lib_dir, output_dir=out_none))
    assert res_none.selected_count == 0
    assert res_none.skip_counts["needs_transcription"] >= 4
    assert res_none.manifest_path.read_text(encoding="utf-8") == ""

    # With fake Transcriber: every sub-clip is transcribed individually
    fake_tx = _FakeTranscriber()
    out_tx = tmp_path / "out_tx"
    res_tx = curate_dataset(
        CurateConfig(source_dir=lib_dir, output_dir=out_tx),
        transcriber=fake_tx,
    )
    assert res_tx.selected_count >= 4
    assert len(fake_tx.calls) == res_tx.selected_count
    manifest_rows = [
        json.loads(line)
        for line in res_tx.manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in manifest_rows:
        assert row["text"].startswith("transcribed clip ")
        assert row["text"] != "whole entry transcript"
        assert row["text"] != "long entry whole text"

    # With CommandTranscriber + fake CommandRunner via transcribe_cmd
    fake_runner = _FakeDecodeRunner()
    out_cmd = tmp_path / "out_cmd"
    res_cmd = curate_dataset(
        CurateConfig(
            source_dir=lib_dir,
            output_dir=out_cmd,
            transcribe_cmd="fake-asr --audio {audio}",
        ),
        runner=fake_runner,
    )
    assert res_cmd.selected_count >= 4
    assert any(inv[0] == "fake-asr" for inv in fake_runner.invocations)

    cmd_tx = CommandTranscriber(["fake-asr", "--lang=en"])
    assert cmd_tx._template == ("fake-asr", "--lang=en")


def test_curate_lossy_refusal_and_decoding_fallbacks(tmp_path: Path) -> None:
    src = tmp_path / "lossy_dir"
    src.mkdir()
    m4a_path = src / "clip_01.m4a"
    m4a_path.write_bytes(b"fake-m4a-data")
    (src / "clip_01.txt").write_text("Decoded lossy transcript.", encoding="utf-8")

    # Default allow_lossy=False refuses .m4a
    res_refused = curate_dataset(CurateConfig(source_dir=src, output_dir=tmp_path / "out_refused"))
    assert res_refused.selected_count == 0
    assert res_refused.skip_counts == {"lossy_audio_refused": 1}

    # allow_lossy=True with ffmpeg success
    ffmpeg_runner = _FakeDecodeRunner(mode="ffmpeg_ok")
    res_ffmpeg = curate_dataset(
        CurateConfig(source_dir=src, output_dir=tmp_path / "out_ffmpeg", allow_lossy=True),
        runner=ffmpeg_runner,
    )
    assert res_ffmpeg.selected_count == 1
    assert any(inv[0] == "ffmpeg" for inv in ffmpeg_runner.invocations)

    # allow_lossy=True with ffmpeg missing -> afconvert fallback
    afconvert_runner = _FakeDecodeRunner(mode="ffmpeg_missing")
    res_af = curate_dataset(
        CurateConfig(source_dir=src, output_dir=tmp_path / "out_af", allow_lossy=True),
        runner=afconvert_runner,
    )
    assert res_af.selected_count == 1
    assert [inv[0] for inv in afconvert_runner.invocations] == ["ffmpeg", "afconvert"]

    # Both fail -> fail closed with lossy_decode_failed
    fail_runner = _FakeDecodeRunner(mode="both_fail")
    res_fail = curate_dataset(
        CurateConfig(source_dir=src, output_dir=tmp_path / "out_fail", allow_lossy=True),
        runner=fail_runner,
    )
    assert res_fail.selected_count == 0
    assert res_fail.skip_counts == {"lossy_decode_failed": 1}


def test_curate_generic_dir_filtering_ranking_budget_and_explicit_ref(tmp_path: Path) -> None:
    src = tmp_path / "generic"
    src.mkdir()

    # 1. Clean 6s FLAC (paired via JSONL) -> cleanest, should win ranking
    flac_6s = src / "a_clean.flac"
    sf.write(str(flac_6s), _make_clean_clip(6.0), 48000, format="FLAC")

    # 2. Clean 4s WAV (paired .txt)
    write_pcm16_wav(src / "b_clean4.wav", _make_clean_clip(4.0), 24000)
    (src / "b_clean4.txt").write_text("Four second clean clip.", encoding="utf-8")

    # 3. Clean 3.5s WAV (paired .txt) -> pushed out when target_minutes=0.17 (10.2s)
    write_pcm16_wav(src / "c_clean35.wav", _make_clean_clip(3.5), 24000)
    (src / "c_clean35.txt").write_text("Three point five second clip.", encoding="utf-8")

    # 4. Noisy WAV -> low_snr
    write_pcm16_wav(src / "d_noisy.wav", _make_noisy_clip(4.0), 24000)
    (src / "d_noisy.txt").write_text("Noisy clip.", encoding="utf-8")

    # 5. Clipped WAV -> clipping
    write_pcm16_wav(src / "e_clipped.wav", _make_clipped_clip(4.0), 24000)
    (src / "e_clipped.txt").write_text("Clipped clip.", encoding="utf-8")

    # 6. Too short WAV -> too_short
    write_pcm16_wav(src / "f_short.wav", _make_clean_clip(1.0, pause_sec=0.2), 24000)
    (src / "f_short.txt").write_text("Too short.", encoding="utf-8")

    (src / "transcripts.jsonl").write_text(
        json.dumps({"audio": "a_clean.flac", "text": "Six second clean flac clip."}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "curated_out"
    res = curate_dataset(
        CurateConfig(
            source_dir=src,
            output_dir=out_dir,
            sample_rate=24000,
            target_minutes=0.17,  # 10.2 seconds budget -> fits 6.0s + 4.0s, skips 3.5s
            min_snr_db=18.0,
        )
    )
    assert res.selected_count == 2
    assert res.skip_counts["low_snr"] == 1
    assert res.skip_counts["clipping"] == 1
    assert res.skip_counts["too_short"] == 1
    assert res.skip_counts["over_target_budget"] == 1

    # Explicit ref_audio override is resampled to ref.wav
    explicit_ref = tmp_path / "custom_ref.wav"
    write_pcm16_wav(explicit_ref, _make_clean_clip(5.2, 48000), 48000)
    res_explicit = curate_dataset(
        CurateConfig(
            source_dir=src,
            output_dir=tmp_path / "curated_explicit_ref",
            sample_rate=24000,
            ref_audio=explicit_ref,
        )
    )
    assert res_explicit.ref_audio_path is not None
    ref_info = sf.info(str(res_explicit.ref_audio_path))
    assert ref_info.samplerate == 24000
    assert ref_info.channels == 1

    with pytest.raises(CurationError):
        curate_dataset(
            CurateConfig(
                source_dir=src,
                output_dir=tmp_path / "curated_bad_ref",
                ref_audio=tmp_path / "nonexistent_ref.wav",
            )
        )
