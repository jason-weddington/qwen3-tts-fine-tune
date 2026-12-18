"""Offline unit tests for 1-on-1 speaker extraction and speaker_embed_worker."""

from __future__ import annotations

import json
import math
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from qwen3_tts_ft import speaker_embed_worker
from qwen3_tts_ft.cli import build_parser
from qwen3_tts_ft.extract import (
    DEFAULT_MIN_MARGIN,
    DEFAULT_MIN_SIMILARITY,
    EXTRACTION_REPORT_FILENAME,
    EmbeddingBatch,
    ExtractConfig,
    ExtractionError,
    SubprocessSpeakerEmbedder,
    detect_speech_regions,
    extract_speaker,
    parse_channel_spec,
    resolve_embed_runtime,
)
from qwen3_tts_ft.runner import CommandResult

_FORBIDDEN_ML_MODULES = frozenset({"torch", "qwen_tts", "mlx", "mlx_audio", "mlx_whisper"})


def _speech_wave(
    duration_sec: float,
    sample_rate: int = 16000,
    freq_hz: float = 220.0,
    amp: float = 0.25,
) -> np.ndarray:
    t = np.arange(round(duration_sec * sample_rate), dtype=np.float64) / float(sample_rate)
    return amp * np.sin(2.0 * np.pi * freq_hz * t)


def _silence_wave(duration_sec: float, sample_rate: int = 16000) -> np.ndarray:
    return np.zeros(round(duration_sec * sample_rate), dtype=np.float64)


class _RecordingRunner:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[tuple[str, ...], dict[str, str] | None]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: Any = None,
        env: Any = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> CommandResult:
        del cwd, timeout
        argv = tuple(args)
        env_copy = dict(env) if env is not None else None
        self.calls.append((argv, env_copy))
        res = self._handler(argv, env_copy)
        if check and res.returncode != 0:
            from qwen3_tts_ft.runner import CommandExecutionError

            raise CommandExecutionError(res)
        return res


def test_parse_channel_spec_and_config_validation(tmp_path: Path) -> None:
    assert parse_channel_spec("left") == 0
    assert parse_channel_spec("RIGHT") == 1
    assert parse_channel_spec("2") == 2
    assert parse_channel_spec(0) == 0

    for bad in ("center", "-1", "", True, -2):
        with pytest.raises(ExtractionError):
            parse_channel_spec(bad)  # type: ignore[arg-type]

    wav = tmp_path / "meeting.wav"
    ref = tmp_path / "ref.wav"
    out = tmp_path / "out"

    with pytest.raises(ExtractionError, match="mutually exclusive"):
        ExtractConfig(input_path=wav, output_dir=out, channel="left", ref_voice=ref)

    with pytest.raises(ExtractionError, match="One of"):
        ExtractConfig(input_path=wav, output_dir=out)

    with pytest.raises(ExtractionError, match="sample_rate"):
        ExtractConfig(input_path=wav, output_dir=out, channel="left", sample_rate=16000)

    with pytest.raises(ExtractionError, match="hop_sec"):
        ExtractConfig(
            input_path=wav,
            output_dir=out,
            channel="left",
            window_sec=1.0,
            hop_sec=1.5,
        )


def test_channel_extraction_stereo_wav_and_flac_without_ffmpeg(tmp_path: Path) -> None:
    sr = 16000
    left = np.concatenate(
        [
            _silence_wave(0.3, sr),
            _speech_wave(3.0, sr, freq_hz=210.0, amp=0.30),
            _silence_wave(0.6, sr),
            _speech_wave(3.2, sr, freq_hz=260.0, amp=0.28),
            _silence_wave(0.3, sr),
        ]
    )
    right = np.concatenate(
        [
            _silence_wave(0.3, sr),
            _speech_wave(2.5, sr, freq_hz=380.0, amp=0.32),
            _silence_wave(4.6, sr),
        ]
    )
    stereo = np.column_stack([left, right])
    wav_path = tmp_path / "meeting.wav"
    sf.write(wav_path, stereo, sr, subtype="PCM_16")

    runner = _RecordingRunner(lambda argv, _env: pytest.fail(f"Unexpected subprocess call: {argv}"))

    out_left = tmp_path / "out_left"
    res_left = extract_speaker(
        ExtractConfig(
            input_path=wav_path,
            output_dir=out_left,
            channel="left",
            sample_rate=24000,
        ),
        runner=runner,
    )
    assert runner.calls == []
    assert res_left.mode == "channel"
    assert res_left.clip_count == 2
    assert res_left.report_path == out_left / EXTRACTION_REPORT_FILENAME
    for clip_path in res_left.clip_paths:
        info = sf.info(clip_path)
        assert info.channels == 1
        assert info.samplerate == 24000
        assert info.subtype == "PCM_16"

    report = json.loads(res_left.report_path.read_text(encoding="utf-8"))
    assert report["mode"] == "channel"
    assert report["clip_count"] == 2
    assert len(report["segments"]) == 2

    # Multi-channel FLAC right channel via integer index
    flac_path = tmp_path / "meeting.flac"
    sf.write(flac_path, stereo, sr)
    out_right = tmp_path / "out_right"
    res_right = extract_speaker(
        ExtractConfig(
            input_path=flac_path,
            output_dir=out_right,
            channel=1,
            sample_rate=48000,
        ),
        runner=runner,
    )
    assert runner.calls == []
    assert res_right.clip_count == 1
    assert sf.info(res_right.clip_paths[0]).samplerate == 48000

    # Out-of-range channel fails closed
    with pytest.raises(ExtractionError, match="out of range"):
        extract_speaker(
            ExtractConfig(input_path=wav_path, output_dir=tmp_path / "out_bad", channel=2),
            runner=runner,
        )


def test_container_decode_afconvert_ffmpeg_fallback_and_stream_index(tmp_path: Path) -> None:
    sr = 16000
    stereo = np.column_stack(
        [
            np.concatenate([_silence_wave(0.2, sr), _speech_wave(3.0, sr, amp=0.3)]),
            np.concatenate(
                [_silence_wave(0.2, sr), _speech_wave(3.0, sr, freq_hz=440.0, amp=0.25)]
            ),
        ]
    )
    m4a_path = tmp_path / "call.m4a"
    m4a_path.write_bytes(b"fake-m4a")

    def _afconvert_missing_ffmpeg_ok(
        argv: tuple[str, ...], _env: dict[str, str] | None
    ) -> CommandResult:
        if argv[0] == "afconvert":
            raise FileNotFoundError("afconvert not found on linux")
        assert argv[0] == "ffmpeg"
        assert "-ac" not in argv
        dst = Path(argv[-1])
        sf.write(dst, stereo, sr, subtype="PCM_16")
        return CommandResult(args=argv, returncode=0, stdout="", stderr="")

    runner = _RecordingRunner(_afconvert_missing_ffmpeg_ok)
    res = extract_speaker(
        ExtractConfig(input_path=m4a_path, output_dir=tmp_path / "out_m4a", channel="right"),
        runner=runner,
    )
    assert res.clip_count == 1
    assert [call[0][0] for call in runner.calls] == ["afconvert", "ffmpeg"]

    # afconvert succeeds preserving channels without invoking ffmpeg
    def _afconvert_ok(argv: tuple[str, ...], _env: dict[str, str] | None) -> CommandResult:
        assert argv[0] == "afconvert"
        assert "-c" not in argv
        dst = Path(argv[-1])
        sf.write(dst, stereo, sr, subtype="PCM_16")
        return CommandResult(args=argv, returncode=0, stdout="", stderr="")

    af_runner = _RecordingRunner(_afconvert_ok)
    mov_path = tmp_path / "meeting.mov"
    mov_path.write_bytes(b"fake-mov")
    res_af = extract_speaker(
        ExtractConfig(input_path=mov_path, output_dir=tmp_path / "out_mov", channel="left"),
        runner=af_runner,
    )
    assert res_af.clip_count == 1
    assert [call[0][0] for call in af_runner.calls] == ["afconvert"]

    # stream_index invokes ffmpeg -map 0:a:<index>
    def _ffmpeg_stream_ok(argv: tuple[str, ...], _env: dict[str, str] | None) -> CommandResult:
        assert argv[0] == "ffmpeg"
        map_idx = argv.index("-map")
        assert argv[map_idx + 1] == "0:a:1"
        assert "-ac" not in argv
        dst = Path(argv[-1])
        sf.write(dst, stereo[:, 1], sr, subtype="PCM_16")
        return CommandResult(args=argv, returncode=0, stdout="", stderr="")

    stream_runner = _RecordingRunner(_ffmpeg_stream_ok)
    mp4_path = tmp_path / "meeting.mp4"
    mp4_path.write_bytes(b"fake-mp4")
    res_stream = extract_speaker(
        ExtractConfig(input_path=mp4_path, output_dir=tmp_path / "out_stream", stream_index=1),
        runner=stream_runner,
    )
    assert res_stream.clip_count == 1
    assert [call[0][0] for call in stream_runner.calls] == ["ffmpeg"]

    # Neither decoder available fails closed
    failing_runner = _RecordingRunner(
        lambda argv, _env: CommandResult(args=argv, returncode=1, stdout="", stderr="missing")
    )
    with pytest.raises(ExtractionError, match="Failed to decode"):
        extract_speaker(
            ExtractConfig(input_path=m4a_path, output_dir=tmp_path / "out_fail", channel="left"),
            runner=failing_runner,
        )


def test_detect_speech_regions_handles_silence_turns_and_continuous_speech() -> None:
    sr = 16000
    silence = _silence_wave(2.0, sr)
    assert detect_speech_regions(silence, sr) == []

    turns = np.concatenate(
        [
            _silence_wave(0.5, sr),
            _speech_wave(2.5, sr, amp=0.3),
            _silence_wave(0.8, sr),
            _speech_wave(2.5, sr, amp=0.3),
            _silence_wave(0.5, sr),
        ]
    )
    regions = detect_speech_regions(turns, sr)
    assert len(regions) == 2
    assert regions[0][0] < round(0.6 * sr)
    assert regions[1][1] > round(6.2 * sr)

    continuous = _speech_wave(4.0, sr, amp=0.25)
    cont_regions = detect_speech_regions(continuous, sr)
    assert len(cont_regions) == 1
    assert cont_regions[0][0] == 0
    assert cont_regions[0][1] == len(continuous)


def test_mixed_isolation_filters_other_and_overlap_and_trims_edges(tmp_path: Path) -> None:
    sr = 16000
    # 0.0-4.5s: target, 4.5-6.0s: 50/50 overlap, 6.0-10.5s: other speaker,
    # 10.5-12.5s: silence, 12.5-26.5s: long target speech with mid-pause at 19.5s (for split_long)
    mixed = np.concatenate(
        [
            _speech_wave(4.5, sr, freq_hz=200.0, amp=0.30),  # 0.0 .. 4.5
            _speech_wave(1.5, sr, freq_hz=300.0, amp=0.30),  # 4.5 .. 6.0 (overlap)
            _speech_wave(4.5, sr, freq_hz=420.0, amp=0.30),  # 6.0 .. 10.5 (other)
            _silence_wave(2.0, sr),  # 10.5 .. 12.5
            _speech_wave(6.5, sr, freq_hz=200.0, amp=0.30),  # 12.5 .. 19.0 (target)
            _silence_wave(0.25, sr),  # 19.0 .. 19.25 (bridged by VAD, split by split_long)
            _speech_wave(6.5, sr, freq_hz=200.0, amp=0.30),  # 19.25 .. 25.75 (target)
            _silence_wave(0.4, sr),
        ]
    )
    input_wav = tmp_path / "mixed.wav"
    ref_wav = tmp_path / "ref.wav"
    sf.write(input_wav, mixed, sr, subtype="PCM_16")
    sf.write(ref_wav, _speech_wave(3.0, sr, freq_hz=200.0, amp=0.30), sr, subtype="PCM_16")

    # Unit vectors in R^3 where cos(target, other) = 0.93:
    # target = [1, 0, 0]
    # other  = [0.93, sqrt(1 - 0.93^2), 0]
    # 50/50 overlap = normalize(target + other) -> sim_target ~= 0.9823 >= 0.955,
    # BUT sim_target - sim_other = 0.0 < 0.020!
    target_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    other_vec = np.array([0.93, float(np.sqrt(1.0 - 0.93**2)), 0.0], dtype=np.float64)
    overlap_vec = target_vec + other_vec
    overlap_vec /= float(np.linalg.norm(overlap_vec))

    class _FakeEmbedder:
        def __init__(self) -> None:
            self.calls: list[tuple[Path, Path, list[tuple[int, int]]]] = []

        def embed_spans(
            self,
            audio_path: Path,
            ref_audio_path: Path,
            spans: Sequence[tuple[int, int]],
        ) -> EmbeddingBatch:
            self.calls.append((audio_path, ref_audio_path, list(spans)))
            embs: list[np.ndarray] = []
            for start_s, end_s in spans:
                mid_sec = 0.5 * (start_s + end_s) / sr
                if mid_sec < 4.5 or mid_sec >= 12.0:
                    if 3.75 <= start_s / sr < 4.5 and end_s / sr > 4.5:
                        embs.append(overlap_vec)
                    else:
                        embs.append(target_vec)
                elif mid_sec < 6.0:
                    embs.append(overlap_vec)
                else:
                    embs.append(other_vec)
            return EmbeddingBatch(ref_embedding=target_vec, span_embeddings=tuple(embs))

    fake_embedder = _FakeEmbedder()
    out_dir = tmp_path / "out_mixed"
    res = extract_speaker(
        ExtractConfig(
            input_path=input_wav,
            output_dir=out_dir,
            ref_voice=ref_wav,
            sample_rate=24000,
        ),
        embedder=fake_embedder,
    )

    assert len(fake_embedder.calls) == 1
    assert fake_embedder.calls[0][0] == input_wav  # mono WAV reused directly
    assert fake_embedder.calls[0][1] == ref_wav
    assert res.mode == "mixed"
    assert res.other_centroid_estimated is True
    assert res.skip_counts.get("low_similarity", 0) >= 1
    assert res.skip_counts.get("low_margin", 0) >= 1

    # First kept segment had right edge adjacent to overlap and was trimmed by 0.20s
    kept_segs = [seg for seg in res.segments if seg.kept]
    assert len(kept_segs) == 3  # first segment + 2 split segments from long target region
    assert kept_segs[0].trimmed_right_sec == pytest.approx(0.20, abs=1e-4)
    assert kept_segs[0].end_sec <= 3.60  # 3.75 - 0.20 = 3.55
    assert all(seg.end_sec <= 4.5 or seg.start_sec >= 12.0 for seg in kept_segs)
    assert any(seg.is_split for seg in kept_segs)

    for clip_path in res.clip_paths:
        info = sf.info(clip_path)
        assert info.channels == 1
        assert info.samplerate == 24000
        assert 2.0 <= info.duration <= 12.0


def test_mixed_isolation_target_only_skips_other_centroid(tmp_path: Path) -> None:
    sr = 16000
    target_only = np.concatenate([_silence_wave(0.2, sr), _speech_wave(3.0, sr, amp=0.3)])
    input_wav = tmp_path / "target_only.wav"
    ref_wav = tmp_path / "ref.wav"
    sf.write(input_wav, target_only, sr, subtype="PCM_16")
    sf.write(ref_wav, _speech_wave(2.5, sr, amp=0.3), sr, subtype="PCM_16")

    target_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    class _TargetOnlyEmbedder:
        def embed_spans(
            self,
            audio_path: Path,
            ref_audio_path: Path,
            spans: Sequence[tuple[int, int]],
        ) -> EmbeddingBatch:
            del audio_path, ref_audio_path
            return EmbeddingBatch(
                ref_embedding=target_vec,
                span_embeddings=tuple(target_vec for _ in spans),
            )

    res = extract_speaker(
        ExtractConfig(
            input_path=input_wav,
            output_dir=tmp_path / "out_target_only",
            ref_voice=ref_wav,
        ),
        embedder=_TargetOnlyEmbedder(),
    )
    assert res.other_centroid_estimated is False
    assert res.clip_count == 1
    kept = [seg for seg in res.segments if seg.kept]
    assert kept[0].trimmed_left_sec == 0.0
    assert kept[0].trimmed_right_sec == 0.0
    assert kept[0].sim_other is None
    assert kept[0].margin is None


def test_mixed_isolation_default_threshold_accepts_aac_window_range(tmp_path: Path) -> None:
    assert DEFAULT_MIN_SIMILARITY == 0.955
    assert DEFAULT_MIN_MARGIN == 0.020

    sr = 16000
    mixed = np.concatenate(
        [
            _speech_wave(3.5, sr, freq_hz=210.0, amp=0.30),
            _silence_wave(1.0, sr),
            _speech_wave(3.5, sr, freq_hz=390.0, amp=0.30),
            _silence_wave(0.3, sr),
        ]
    )
    input_wav = tmp_path / "aac_like_mixed.wav"
    ref_wav = tmp_path / "ref.wav"
    sf.write(input_wav, mixed, sr, subtype="PCM_16")
    sf.write(ref_wav, _speech_wave(2.5, sr, freq_hz=210.0, amp=0.30), sr, subtype="PCM_16")

    cfg = ExtractConfig(
        input_path=input_wav,
        output_dir=tmp_path / "out_aac_range",
        ref_voice=ref_wav,
    )
    assert cfg.min_similarity == 0.955
    assert cfg.min_margin == 0.020

    args = build_parser().parse_args(
        [
            "extract-speaker",
            "--input",
            str(input_wav),
            "--output-dir",
            str(cfg.output_dir),
            "--ref-voice",
            str(ref_wav),
        ]
    )
    assert args.min_similarity == 0.955
    assert args.min_margin == 0.020

    ref_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    target_sims = (0.960, 0.965, 0.970)
    other_sims = (0.920, 0.925, 0.930)

    class _AacWindowEmbedder:
        def embed_spans(
            self,
            audio_path: Path,
            ref_audio_path: Path,
            spans: Sequence[tuple[int, int]],
        ) -> EmbeddingBatch:
            del audio_path, ref_audio_path
            embs: list[np.ndarray] = []
            t_idx = 0
            o_idx = 0
            for start_s, end_s in spans:
                mid_sec = 0.5 * (start_s + end_s) / sr
                if mid_sec < 4.0:
                    sim = target_sims[t_idx % len(target_sims)]
                    t_idx += 1
                    embs.append(np.array([sim, 0.0, math.sqrt(1.0 - sim**2)], dtype=np.float64))
                else:
                    sim = other_sims[o_idx % len(other_sims)]
                    o_idx += 1
                    embs.append(np.array([sim, math.sqrt(1.0 - sim**2), 0.0], dtype=np.float64))
            return EmbeddingBatch(ref_embedding=ref_vec, span_embeddings=tuple(embs))

    res = extract_speaker(cfg, embedder=_AacWindowEmbedder())
    assert res.other_centroid_estimated is True
    assert res.clip_count == 1

    kept_segs = [seg for seg in res.segments if seg.kept]
    assert len(kept_segs) == 1
    assert kept_segs[0].end_sec <= 3.6
    assert kept_segs[0].sim_target is not None
    assert 0.960 <= kept_segs[0].sim_target <= 0.970
    assert kept_segs[0].margin is not None
    assert kept_segs[0].margin >= 0.020

    rejected_segs = [seg for seg in res.segments if not seg.kept]
    assert rejected_segs
    assert all(seg.skip_reason == "low_similarity" for seg in rejected_segs)
    assert res.skip_counts.get("low_similarity", 0) == len(rejected_segs)
    assert res.skip_counts.get("low_margin", 0) == 0


def test_mixed_isolation_other_centroid_excludes_borderline_upper_half(tmp_path: Path) -> None:
    sr = 16000
    mixed = np.concatenate(
        [
            _speech_wave(3.5, sr, freq_hz=210.0, amp=0.30),
            _silence_wave(1.0, sr),
            _speech_wave(6.0, sr, freq_hz=390.0, amp=0.30),
            _silence_wave(0.3, sr),
        ]
    )
    input_wav = tmp_path / "borderline_mixed.wav"
    ref_wav = tmp_path / "ref.wav"
    sf.write(input_wav, mixed, sr, subtype="PCM_16")
    sf.write(ref_wav, _speech_wave(2.5, sr, freq_hz=210.0, amp=0.30), sr, subtype="PCM_16")

    ref_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    target_vec = np.array([0.965, 0.0, math.sqrt(1.0 - 0.965**2)], dtype=np.float64)
    borderline_vec = np.array([0.952, 0.0, math.sqrt(1.0 - 0.952**2)], dtype=np.float64)
    pure_a = np.array([0.900, math.sqrt(1.0 - 0.900**2), 0.0], dtype=np.float64)
    pure_b = np.array([0.920, math.sqrt(1.0 - 0.920**2), 0.0], dtype=np.float64)

    class _BorderlineEmbedder:
        def __init__(self) -> None:
            self.pure_vecs: list[np.ndarray] = []
            self.all_below_vecs: list[np.ndarray] = []
            self.below_count = 0
            self.half = 0

        def embed_spans(
            self,
            audio_path: Path,
            ref_audio_path: Path,
            spans: Sequence[tuple[int, int]],
        ) -> EmbeddingBatch:
            del audio_path, ref_audio_path
            below_indices = [idx for idx, (s, e) in enumerate(spans) if (0.5 * (s + e) / sr) >= 4.0]
            n = len(below_indices)
            half = max(1, n // 2)
            self.below_count = n
            self.half = half

            assigned: dict[int, np.ndarray] = {}
            pure_a_count = half // 2
            for pos, span_idx in enumerate(below_indices):
                if pos < n - half:
                    vec = borderline_vec
                elif pos < (n - half) + pure_a_count:
                    vec = pure_a
                    self.pure_vecs.append(vec)
                else:
                    vec = pure_b
                    self.pure_vecs.append(vec)
                assigned[span_idx] = vec
                self.all_below_vecs.append(vec)

            embs = [assigned.get(idx, target_vec) for idx in range(len(spans))]
            return EmbeddingBatch(ref_embedding=ref_vec, span_embeddings=tuple(embs))

    embedder = _BorderlineEmbedder()
    cfg = ExtractConfig(
        input_path=input_wav,
        output_dir=tmp_path / "out_borderline",
        ref_voice=ref_wav,
    )
    res = extract_speaker(cfg, embedder=embedder)

    assert embedder.below_count >= 4
    assert embedder.half >= 2

    pure_mean = np.mean(embedder.pure_vecs, axis=0, dtype=np.float64)
    expected_centroid = pure_mean / float(np.linalg.norm(pure_mean))
    expected_sim_other = float(np.dot(target_vec, expected_centroid))
    expected_margin = 0.965 - expected_sim_other

    polluted_mean = np.mean(embedder.all_below_vecs, axis=0, dtype=np.float64)
    polluted_centroid = polluted_mean / float(np.linalg.norm(polluted_mean))
    polluted_margin = 0.965 - float(np.dot(target_vec, polluted_centroid))
    assert polluted_margin < DEFAULT_MIN_MARGIN

    assert res.other_centroid_estimated is True
    assert res.clip_count == 1
    kept = [seg for seg in res.segments if seg.kept]
    assert len(kept) == 1
    assert kept[0].sim_target == pytest.approx(0.965, abs=1e-6)
    assert kept[0].sim_other == pytest.approx(expected_sim_other, abs=1e-6)
    assert kept[0].margin == pytest.approx(expected_margin, abs=1e-6)


def test_mixed_isolation_other_centroid_zero_norm_fallback(tmp_path: Path) -> None:
    sr = 16000
    mixed = np.concatenate(
        [
            _speech_wave(3.0, sr, freq_hz=210.0, amp=0.30),
            _silence_wave(1.0, sr),
            _speech_wave(5.0, sr, freq_hz=390.0, amp=0.30),
            _silence_wave(0.3, sr),
        ]
    )
    input_wav = tmp_path / "zero_norm_mixed.wav"
    ref_wav = tmp_path / "ref.wav"
    sf.write(input_wav, mixed, sr, subtype="PCM_16")
    sf.write(ref_wav, _speech_wave(2.5, sr, freq_hz=210.0, amp=0.30), sr, subtype="PCM_16")

    ref_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    target_vec = np.array([0.98, math.sqrt(1.0 - 0.98**2), 0.0], dtype=np.float64)
    upper_below_vec = np.array([0.5, 0.0, math.sqrt(1.0 - 0.5**2)], dtype=np.float64)

    class _ZeroNormEmbedder:
        def __init__(self) -> None:
            self.half = 0
            self.lowest_half_vecs: list[np.ndarray] = []

        def embed_spans(
            self,
            audio_path: Path,
            ref_audio_path: Path,
            spans: Sequence[tuple[int, int]],
        ) -> EmbeddingBatch:
            del audio_path, ref_audio_path
            below_indices = [idx for idx, (s, e) in enumerate(spans) if (0.5 * (s + e) / sr) >= 3.5]
            n = len(below_indices)
            half = max(1, n // 2)
            self.half = half

            assigned: dict[int, np.ndarray] = {}
            for pos, span_idx in enumerate(below_indices):
                if pos < half:
                    angle = 2.0 * math.pi * pos / half
                    vec = np.array([0.0, math.cos(angle), math.sin(angle)], dtype=np.float64)
                    self.lowest_half_vecs.append(vec)
                else:
                    vec = upper_below_vec
                assigned[span_idx] = vec

            embs = [assigned.get(idx, target_vec) for idx in range(len(spans))]
            return EmbeddingBatch(ref_embedding=ref_vec, span_embeddings=tuple(embs))

    embedder = _ZeroNormEmbedder()
    cfg = ExtractConfig(
        input_path=input_wav,
        output_dir=tmp_path / "out_zero_norm",
        ref_voice=ref_wav,
    )
    res = extract_speaker(cfg, embedder=embedder)

    assert embedder.half >= 2
    lowest_half_mean = np.mean(embedder.lowest_half_vecs, axis=0, dtype=np.float64)
    assert float(np.linalg.norm(lowest_half_mean)) <= 1e-12

    expected_sim_other = math.sqrt(1.0 - 0.98**2)
    expected_margin = 0.98 - expected_sim_other

    assert res.other_centroid_estimated is True
    assert res.clip_count == 1
    kept = [seg for seg in res.segments if seg.kept]
    assert len(kept) == 1
    assert kept[0].sim_other == pytest.approx(expected_sim_other, abs=1e-6)
    assert kept[0].margin == pytest.approx(expected_margin, abs=1e-6)
    for seg in res.segments:
        assert seg.sim_other is not None and math.isfinite(seg.sim_other)
        assert seg.margin is not None and math.isfinite(seg.margin)


def test_resolve_embed_runtime_and_subprocess_embedder(tmp_path: Path) -> None:
    mps_dir = tmp_path / "mps_venv"
    cuda_dir = tmp_path / "cuda_venv"
    (mps_dir / "bin").mkdir(parents=True)
    (cuda_dir / "bin").mkdir(parents=True)
    (mps_dir / "bin" / "python").write_text("", encoding="utf-8")
    (cuda_dir / "bin" / "python").write_text("", encoding="utf-8")

    py_mps, dev_mps, env_mps = resolve_embed_runtime(
        backend="mps",
        mps_venv=mps_dir,
        environ={},
    )
    assert py_mps == str(mps_dir / "bin" / "python")
    assert dev_mps == "mps"
    assert env_mps == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}

    py_cuda, dev_cuda, env_cuda = resolve_embed_runtime(
        backend="cuda",
        environ={"CUDA_VENV": str(cuda_dir)},
    )
    assert py_cuda == str(cuda_dir / "bin" / "python")
    assert dev_cuda == "cuda:0"
    assert env_cuda == {}

    py_auto, dev_auto, env_auto = resolve_embed_runtime(
        backend="auto",
        environ={"MPS_VENV": str(mps_dir)},
    )
    assert py_auto == str(mps_dir / "bin" / "python")
    assert dev_auto == "mps"
    assert env_auto == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}

    py_explicit, dev_explicit, _ = resolve_embed_runtime(
        backend="cuda",
        python_executable="/custom/bin/python",
        device="cuda:1",
    )
    assert py_explicit == "/custom/bin/python"
    assert dev_explicit == "cuda:1"

    audio_wav = tmp_path / "a.wav"
    ref_wav = tmp_path / "r.wav"
    audio_wav.write_bytes(b"RIFF")
    ref_wav.write_bytes(b"RIFF")

    def _worker_ok(argv: tuple[str, ...], env: dict[str, str] | None) -> CommandResult:
        assert env == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}
        spans_path = Path(argv[argv.index("--spans-file") + 1])
        spans_data = json.loads(spans_path.read_text(encoding="utf-8"))
        assert spans_data == {"spans": [[0, 100], [100, 200]]}
        out = {
            "ref_embedding": [3.0, 4.0],
            "spans": [
                {"start_sample": 0, "end_sample": 100, "embedding": [1.0, 0.0]},
                {"start_sample": 100, "end_sample": 200, "embedding": [0.0, 2.0]},
            ],
        }
        return CommandResult(args=argv, returncode=0, stdout=json.dumps(out), stderr="")

    embedder = SubprocessSpeakerEmbedder(
        backend="mps",
        mps_venv=mps_dir,
        runner=_RecordingRunner(_worker_ok),
    )
    batch = embedder.embed_spans(audio_wav, ref_wav, [(0, 100), (100, 200)])
    assert np.allclose(batch.ref_embedding, np.array([0.6, 0.8]))
    assert np.allclose(batch.span_embeddings[1], np.array([0.0, 1.0]))

    # Non-zero exit fails closed
    bad_exit_embedder = SubprocessSpeakerEmbedder(
        python_executable="py",
        runner=_RecordingRunner(
            lambda argv, _e: CommandResult(args=argv, returncode=2, stdout="", stderr="boom")
        ),
    )
    with pytest.raises(ExtractionError, match="worker failed"):
        bad_exit_embedder.embed_spans(audio_wav, ref_wav, [(0, 100)])

    # Malformed JSON fails closed
    bad_json_embedder = SubprocessSpeakerEmbedder(
        python_executable="py",
        runner=_RecordingRunner(
            lambda argv, _e: CommandResult(args=argv, returncode=0, stdout="{bad", stderr="")
        ),
    )
    with pytest.raises(ExtractionError, match="malformed JSON"):
        bad_json_embedder.embed_spans(audio_wav, ref_wav, [(0, 100)])


def test_speaker_embed_worker_float32_stdout_redirect_and_hygiene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 16000
    audio_path = tmp_path / "cand.wav"
    ref_path = tmp_path / "ref.wav"
    sf.write(audio_path, np.column_stack([_speech_wave(2.0, sr), _speech_wave(2.0, sr)]), sr)
    sf.write(ref_path, _speech_wave(1.5, sr), sr)

    spans_file = tmp_path / "spans.json"
    spans_file.write_text(json.dumps({"spans": [[0, 16000], [16000, 32000]]}), encoding="utf-8")

    load_calls: list[tuple[str, str, object]] = []
    recorded_inputs: list[tuple[np.dtype[Any], int, bool, bool, int, int]] = []

    class _FakeModel:
        def extract_speaker_embedding(self, wav: np.ndarray, sample_rate: int) -> np.ndarray:
            recorded_inputs.append(
                (
                    wav.dtype,
                    wav.ndim,
                    bool(wav.flags.c_contiguous),
                    bool(np.all(np.isfinite(wav))),
                    int(wav.shape[0]),
                    sample_rate,
                )
            )
            print("NOISY MODEL STDOUT")
            return np.array([3.0, 4.0], dtype=np.float32)

    class _FakeQwen3TTSModel:
        @classmethod
        def from_pretrained(cls, model_name: str, *, device_map: str, dtype: object) -> _FakeModel:
            del cls
            load_calls.append((model_name, device_map, dtype))
            print("NOISY LOAD STDOUT")
            return _FakeModel()

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "torch.float32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
    fake_torch.float16 = "torch.float16"  # type: ignore[attr-defined]

    fake_qwen_tts = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = _FakeQwen3TTSModel  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)

    exit_code = speaker_embed_worker.main(
        [
            "--audio",
            str(audio_path),
            "--ref-audio",
            str(ref_path),
            "--spans-file",
            str(spans_file),
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "NOISY LOAD STDOUT" in captured.err
    assert "NOISY MODEL STDOUT" in captured.err

    payload = json.loads(captured.out)
    assert len(load_calls) == 1
    assert load_calls[0][0] == speaker_embed_worker.DEFAULT_MODEL
    assert len(recorded_inputs) == 3
    assert all(
        dtype == np.dtype(np.float32) and ndim == 1 and is_contig and is_finite and sr_arg == 24000
        for dtype, ndim, is_contig, is_finite, _, sr_arg in recorded_inputs
    )
    assert [length for _, _, _, _, length, _ in recorded_inputs] == [36000, 24000, 24000]
    assert payload["sample_rate"] == sr
    assert payload["ref_sample_rate"] == sr
    assert [(s["start_sample"], s["end_sample"]) for s in payload["spans"]] == [
        (0, 16000),
        (16000, 32000),
    ]
    assert np.allclose(payload["ref_embedding"], [0.6, 0.8])
    assert len(payload["spans"]) == 2

    # Invalid span fails closed
    bad_spans = tmp_path / "bad_spans.json"
    bad_spans.write_text(json.dumps([[0, 9999999]]), encoding="utf-8")
    bad_exit = speaker_embed_worker.main(
        [
            "--audio",
            str(audio_path),
            "--ref-audio",
            str(ref_path),
            "--spans-file",
            str(bad_spans),
        ]
    )
    assert bad_exit == 1
    assert capsys.readouterr().err != ""


def test_speaker_embed_worker_nested_model_and_missing_extractor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 24000
    audio_path = tmp_path / "cand.wav"
    ref_path = tmp_path / "ref.wav"
    sf.write(audio_path, _speech_wave(1.5, sr), sr)
    sf.write(ref_path, _speech_wave(1.0, sr), sr)
    spans_file = tmp_path / "spans.json"
    spans_file.write_text(json.dumps([[0, 24000]]), encoding="utf-8")

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "torch.float32"  # type: ignore[attr-defined]
    fake_qwen_tts = types.ModuleType("qwen_tts")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)

    nested_calls: list[int] = []

    class _InnerModel:
        def extract_speaker_embedding(self, wav: np.ndarray, sample_rate: int) -> np.ndarray:
            assert wav.dtype == np.float32
            assert wav.ndim == 1
            assert wav.flags.c_contiguous
            assert sample_rate == 24000
            nested_calls.append(int(wav.shape[0]))
            return np.array([1.0, 0.0], dtype=np.float32)

    class _OuterNoAttr:
        def __init__(self) -> None:
            self.model = _InnerModel()

    class _OuterNonCallableAttr:
        extract_speaker_embedding = "not-callable"

        def __init__(self) -> None:
            self.model = _InnerModel()

    class _WrapperFactory:
        next_instance: Any = None

        @classmethod
        def from_pretrained(cls, model_name: str, *, device_map: str, dtype: object) -> Any:
            del model_name, device_map, dtype
            return cls.next_instance

    fake_qwen_tts.Qwen3TTSModel = _WrapperFactory  # type: ignore[attr-defined]

    # Case 1: outer lacks extract_speaker_embedding -> resolves qwen_model.model extractor
    _WrapperFactory.next_instance = _OuterNoAttr()
    res1 = speaker_embed_worker.extract_embeddings(audio_path, ref_path, [(0, 24000)])
    assert res1["embedding_dim"] == 2
    assert nested_calls == [24000, 24000]

    # Case 2: outer has non-callable attr -> falls back to qwen_model.model extractor
    nested_calls.clear()
    _WrapperFactory.next_instance = _OuterNonCallableAttr()
    res2 = speaker_embed_worker.extract_embeddings(audio_path, ref_path, [(0, 24000)])
    assert res2["embedding_dim"] == 2
    assert nested_calls == [24000, 24000]

    # Case 3: neither outer nor inner exposes a callable extractor -> RuntimeError & exit code 1
    _WrapperFactory.next_instance = types.SimpleNamespace(
        extract_speaker_embedding=None,
        model=types.SimpleNamespace(extract_speaker_embedding=None),
    )
    with pytest.raises(RuntimeError, match="extract_speaker_embedding"):
        speaker_embed_worker.extract_embeddings(audio_path, ref_path, [(0, 24000)])

    exit_code = speaker_embed_worker.main(
        [
            "--audio",
            str(audio_path),
            "--ref-audio",
            str(ref_path),
            "--spans-file",
            str(spans_file),
        ]
    )
    assert exit_code == 1
    assert "extract_speaker_embedding" in capsys.readouterr().err


def test_speaker_embed_worker_resampling_numpy_scipy_and_24k_passthrough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qwen3_tts_ft.audio import resample_samples

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "torch.float32"  # type: ignore[attr-defined]

    recorded_wavs: list[tuple[np.ndarray, int]] = []

    class _FakeNestedModel:
        def extract_speaker_embedding(self, wav: np.ndarray, sample_rate: int) -> np.ndarray:
            assert wav.dtype == np.float32
            assert wav.ndim == 1
            assert wav.flags.c_contiguous
            assert bool(np.all(np.isfinite(wav)))
            recorded_wavs.append((wav.copy(), sample_rate))
            return np.array([3.0, 4.0], dtype=np.float32)

    class _FakeQwenWrapper:
        @classmethod
        def from_pretrained(cls, model_name: str, *, device_map: str, dtype: object) -> Any:
            del cls, model_name, device_map, dtype
            return types.SimpleNamespace(model=_FakeNestedModel())

    fake_qwen_tts = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = _FakeQwenWrapper  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)

    wav_16k = _speech_wave(1.0, 16000, freq_hz=220.0)
    wav_48k = _speech_wave(1.0, 48000, freq_hz=330.0)
    wav_24k = _speech_wave(1.0, 24000, freq_hz=260.0)

    cand_16k = tmp_path / "cand_16k.wav"
    ref_48k = tmp_path / "ref_48k.wav"
    cand_48k = tmp_path / "cand_48k.wav"
    ref_16k = tmp_path / "ref_16k.wav"
    cand_24k = tmp_path / "cand_24k.wav"
    ref_24k = tmp_path / "ref_24k.wav"

    sf.write(cand_16k, wav_16k, 16000, subtype="FLOAT")
    sf.write(ref_48k, wav_48k, 48000, subtype="FLOAT")
    sf.write(cand_48k, wav_48k, 48000, subtype="FLOAT")
    sf.write(ref_16k, wav_16k, 16000, subtype="FLOAT")
    sf.write(cand_24k, wav_24k, 24000, subtype="FLOAT")
    sf.write(ref_24k, wav_24k, 24000, subtype="FLOAT")

    # 1. Pure-NumPy fallback when scipy is unavailable
    monkeypatch.setitem(sys.modules, "scipy", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "scipy.signal", None)  # type: ignore[arg-type]

    recorded_wavs.clear()
    np_res = speaker_embed_worker.extract_embeddings(
        cand_16k,
        ref_48k,
        [(1600, 14400)],
    )
    assert np_res["sample_rate"] == 16000
    assert np_res["ref_sample_rate"] == 48000
    assert np_res["spans"][0]["start_sample"] == 1600
    assert np_res["spans"][0]["end_sample"] == 14400
    assert [sr for _, sr in recorded_wavs] == [24000, 24000]

    expected_ref = resample_samples(wav_48k.astype(np.float32), 48000, 24000).astype(np.float32)
    expected_span = resample_samples(wav_16k[1600:14400].astype(np.float32), 16000, 24000).astype(
        np.float32
    )
    assert np.allclose(recorded_wavs[0][0], expected_ref, atol=1e-6)
    assert np.allclose(recorded_wavs[1][0], expected_span, atol=1e-6)

    recorded_wavs.clear()
    np_res_rev = speaker_embed_worker.extract_embeddings(
        cand_48k,
        ref_16k,
        [(4800, 43200)],
    )
    assert np_res_rev["sample_rate"] == 48000
    assert np_res_rev["ref_sample_rate"] == 16000
    assert np_res_rev["spans"][0]["start_sample"] == 4800
    assert np_res_rev["spans"][0]["end_sample"] == 43200
    assert [sr for _, sr in recorded_wavs] == [24000, 24000]
    expected_ref_16 = resample_samples(wav_16k.astype(np.float32), 16000, 24000).astype(np.float32)
    expected_span_48 = resample_samples(
        wav_48k[4800:43200].astype(np.float32), 48000, 24000
    ).astype(np.float32)
    assert np.allclose(recorded_wavs[0][0], expected_ref_16, atol=1e-6)
    assert np.allclose(recorded_wavs[1][0], expected_span_48, atol=1e-6)

    # 2. Monkeypatched scipy.signal.resample_poly verifies exact rational up/down factors
    resample_poly_calls: list[tuple[int, int, int]] = []

    def _fake_resample_poly(x: np.ndarray, up: int, down: int) -> np.ndarray:
        resample_poly_calls.append((len(x), int(up), int(down)))
        out_len = max(1, (len(x) * up + down - 1) // down)
        return np.linspace(-0.2, 0.2, out_len, dtype=np.float64)

    fake_scipy = types.ModuleType("scipy")
    fake_scipy_signal = types.ModuleType("scipy.signal")
    fake_scipy_signal.resample_poly = _fake_resample_poly  # type: ignore[attr-defined]
    fake_scipy.signal = fake_scipy_signal  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scipy", fake_scipy)
    monkeypatch.setitem(sys.modules, "scipy.signal", fake_scipy_signal)

    recorded_wavs.clear()
    scipy_res = speaker_embed_worker.extract_embeddings(
        cand_16k,
        ref_48k,
        [(0, 16000)],
    )
    assert scipy_res["sample_rate"] == 16000
    assert scipy_res["ref_sample_rate"] == 48000
    assert scipy_res["spans"][0]["start_sample"] == 0
    assert scipy_res["spans"][0]["end_sample"] == 16000
    assert resample_poly_calls == [(48000, 1, 2), (16000, 3, 2)]
    assert [sr for _, sr in recorded_wavs] == [24000, 24000]
    assert [len(w) for w, _ in recorded_wavs] == [24000, 24000]

    # 3. 24 kHz pass-through skips resampling altogether
    resample_poly_calls.clear()
    recorded_wavs.clear()
    pass_res = speaker_embed_worker.extract_embeddings(
        cand_24k,
        ref_24k,
        [(1200, 22800)],
    )
    assert resample_poly_calls == []
    assert pass_res["sample_rate"] == 24000
    assert pass_res["ref_sample_rate"] == 24000
    assert pass_res["spans"][0]["start_sample"] == 1200
    assert pass_res["spans"][0]["end_sample"] == 22800
    assert [sr for _, sr in recorded_wavs] == [24000, 24000]
    assert np.allclose(recorded_wavs[0][0], wav_24k.astype(np.float32), atol=1e-6)
    assert np.allclose(recorded_wavs[1][0], wav_24k[1200:22800].astype(np.float32), atol=1e-6)


def test_extract_imports_no_forbidden_ml_modules() -> None:
    assert _FORBIDDEN_ML_MODULES.isdisjoint(sys.modules)
