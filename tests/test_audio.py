"""Offline unit tests for qwen3_tts_ft.audio."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from qwen3_tts_ft.audio import (
    AudioError,
    AudioQualityMetrics,
    analyze_audio,
    analyze_samples,
    compute_cleanliness_score,
    resample_audio_to_wav,
    resample_samples,
    split_long_audio,
    write_pcm16_wav,
)


def _speech_burst(
    duration_sec: float,
    sample_rate: int,
    *,
    amplitude: float = 0.25,
    freq_hz: float = 220.0,
) -> np.ndarray:
    n = round(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t)


def _silence(duration_sec: float, sample_rate: int) -> np.ndarray:
    return np.zeros(round(duration_sec * sample_rate), dtype=np.float64)


def _make_clean_utterance(
    sample_rate: int = 24000,
    speech_sec: float = 4.0,
    pause_sec: float = 1.0,
    amplitude: float = 0.25,
) -> np.ndarray:
    half_pause = pause_sec / 2.0
    return np.concatenate(
        [
            _silence(half_pause, sample_rate),
            _speech_burst(speech_sec, sample_rate, amplitude=amplitude),
            _silence(half_pause, sample_rate),
        ]
    )


def test_analyze_samples_distinguishes_clean_noisy_and_clipped() -> None:
    sr = 24000
    rng = np.random.default_rng(42)

    clean = _make_clean_utterance(sr, speech_sec=4.0, pause_sec=1.5, amplitude=0.25)
    noisy = clean + rng.normal(0.0, 0.06, size=clean.shape)
    clipped = np.clip(
        _make_clean_utterance(sr, speech_sec=4.0, pause_sec=1.5, amplitude=1.8),
        -1.0,
        1.0,
    )

    clean_m = analyze_samples(clean, sr)
    noisy_m = analyze_samples(noisy, sr)
    clipped_m = analyze_samples(clipped, sr)

    assert isinstance(clean_m, AudioQualityMetrics)
    assert clean_m.sample_rate == sr
    assert clean_m.channels == 1
    assert clean_m.duration_sec == pytest.approx(5.5, abs=1e-3)
    assert clean_m.estimated_snr_db > 40.0
    assert clean_m.clipping_ratio == 0.0

    assert noisy_m.estimated_snr_db < 20.0
    assert noisy_m.noise_floor_dbfs > clean_m.noise_floor_dbfs + 30.0
    assert clipped_m.clipping_ratio > 0.2
    assert clipped_m.peak_dbfs >= -0.1

    assert compute_cleanliness_score(clean_m) > compute_cleanliness_score(noisy_m)
    assert compute_cleanliness_score(clean_m) > compute_cleanliness_score(clipped_m)

    for metric_obj in (clean_m, noisy_m, clipped_m):
        for val in metric_obj.to_dict().values():
            assert math.isfinite(float(val))


def test_analyze_samples_all_zero_silence_and_dc_offset_are_finite() -> None:
    sr = 24000
    zeros = np.zeros(sr * 2, dtype=np.float64)
    zero_m = analyze_samples(zeros, sr)
    assert zero_m.speech_rms_dbfs == -120.0
    assert zero_m.noise_floor_dbfs == -120.0
    assert zero_m.estimated_snr_db == 0.0
    assert zero_m.peak_dbfs == -120.0

    dc_signal = _make_clean_utterance(sr) + 0.15
    dc_m = analyze_samples(dc_signal, sr)
    assert dc_m.dc_offset == pytest.approx(0.15, abs=1e-3)


def test_analyze_audio_reads_wav_and_flac_and_rejects_bad_files(tmp_path: Path) -> None:
    sr = 24000
    samples = _make_clean_utterance(sr)
    wav_path = tmp_path / "clean.wav"
    flac_path = tmp_path / "clean.flac"
    write_pcm16_wav(wav_path, samples, sr)
    sf.write(str(flac_path), samples, sr, format="FLAC")

    wav_m = analyze_audio(wav_path)
    flac_m = analyze_audio(flac_path)
    assert wav_m.sample_rate == sr
    assert flac_m.sample_rate == sr
    assert wav_m.estimated_snr_db > 35.0
    assert flac_m.estimated_snr_db > 35.0

    missing = tmp_path / "missing.wav"
    with pytest.raises(AudioError):
        analyze_audio(missing)

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a valid wav file")
    with pytest.raises(AudioError):
        analyze_audio(corrupt)

    empty_wav = tmp_path / "empty.wav"
    sf.write(str(empty_wav), np.array([], dtype=np.float64), sr, subtype="PCM_16", format="WAV")
    with pytest.raises(AudioError):
        analyze_audio(empty_wav)


def test_split_long_audio_in_range_and_too_short() -> None:
    sr = 24000
    short = _make_clean_utterance(sr, speech_sec=1.0, pause_sec=0.2)
    assert split_long_audio(short, sr, min_duration_sec=2.0, max_duration_sec=12.0) == []

    in_range = _make_clean_utterance(sr, speech_sec=4.0, pause_sec=1.0)
    segs = split_long_audio(in_range, sr, min_duration_sec=2.0, max_duration_sec=12.0)
    assert len(segs) == 1
    assert segs[0].duration_sec == pytest.approx(5.0, abs=1e-3)


def test_split_long_audio_splits_at_lowest_energy_valleys_with_edge_padding() -> None:
    sr = 24000
    # 16s clip with two clear silence valleys at 4.5-5.5s and 10.5-11.5s, plus a mild dip at 8.0s
    # Make valley 1 (-120 dBFS) quieter than mild dip (-25 dBFS), so splits avoid mid-speech dip.
    part1 = _speech_burst(4.5, sr, amplitude=0.25)
    valley1 = _silence(1.0, sr)
    part2_a = _speech_burst(2.4, sr, amplitude=0.25)
    mild_dip = _speech_burst(0.2, sr, amplitude=0.05)
    part2_b = _speech_burst(2.4, sr, amplitude=0.25)
    valley2 = _silence(1.0, sr)
    part3 = _speech_burst(4.5, sr, amplitude=0.25)

    combined = np.concatenate([part1, valley1, part2_a, mild_dip, part2_b, valley2, part3])
    segs = split_long_audio(
        combined,
        sr,
        min_duration_sec=2.0,
        max_duration_sec=8.0,
        edge_pad_sec=0.08,
    )

    assert len(segs) == 3
    for seg in segs:
        assert 2.0 <= seg.duration_sec <= 8.0
        assert seg.sample_rate == sr
        # Each segment should still contain speech energy
        assert analyze_samples(seg.samples, sr).estimated_snr_db > 15.0 or (
            analyze_samples(seg.samples, sr).speech_rms_dbfs > -20.0
        )

    assert segs[0].end_sec < 4.75
    assert segs[1].start_sec > 5.25
    assert segs[1].end_sec < 10.75
    assert segs[2].start_sec > 11.25


def test_split_long_audio_fails_closed_without_valley() -> None:
    sr = 24000
    continuous = _speech_burst(16.0, sr, amplitude=0.25)
    segs = split_long_audio(continuous, sr, min_duration_sec=2.0, max_duration_sec=12.0)
    assert segs == []


def test_resample_samples_and_resample_audio_to_wav_deterministic(tmp_path: Path) -> None:
    src_rate = 48000
    duration = 2.0
    t = np.arange(int(src_rate * duration), dtype=np.float64) / float(src_rate)
    left = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.1 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([left, right], axis=1)

    src_wav = tmp_path / "stereo_48k.wav"
    sf.write(str(src_wav), stereo, src_rate, subtype="PCM_24", format="WAV")
    src_bytes_before = src_wav.read_bytes()

    dst_24k = tmp_path / "out" / "mono_24k.wav"
    dst_24k_b = tmp_path / "out" / "mono_24k_b.wav"
    resample_audio_to_wav(src_wav, dst_24k, target_sample_rate=24000)
    resample_audio_to_wav(src_wav, dst_24k_b, target_sample_rate=24000)

    # Source file must remain untouched
    assert src_wav.read_bytes() == src_bytes_before
    assert dst_24k.read_bytes() == dst_24k_b.read_bytes()

    info = sf.info(str(dst_24k))
    assert info.samplerate == 24000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert info.frames == 48000

    # Upsampling 24k -> 48k also works deterministically
    upsampled = resample_samples(np.zeros(2400, dtype=np.float64), 24000, 48000)
    assert upsampled.shape == (4800,)

    # Refuses mutating source in place
    with pytest.raises(AudioError):
        resample_audio_to_wav(src_wav, src_wav, target_sample_rate=24000)
