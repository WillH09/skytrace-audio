"""Tests for spectral candidate detection, including telephony Doppler recovery."""

from __future__ import annotations

import numpy as np
import pytest

from generate_synthetic_audio import (
    FUNDAMENTAL_HZ,
    TELEPHONY_BAND_HZ,
    _normalise_peak,
    apply_telephony_bandpass,
    resample_audio,
    synthesize_flyover,
)
from skytrace.dsp.detector import (
    HOP_LENGTH,
    N_FFT,
    compute_stft,
    detect_chunk,
)
from skytrace.dsp.preprocess import preprocess_chunk
from skytrace.dsp.tracker import track_curve
from skytrace.models import AudioChunk, utc_now


@pytest.fixture(scope="module")
def synthetic_flyover() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    samples, _geometry, fundamental_freqs = synthesize_flyover(sample_rate=48_000)
    times = np.arange(fundamental_freqs.shape[0], dtype=np.float64) / 48_000
    return samples, times, fundamental_freqs


@pytest.fixture(scope="module")
def telephony_chunk(synthetic_flyover: tuple[np.ndarray, np.ndarray, np.ndarray]) -> AudioChunk:
    wideband, _times, _freqs = synthetic_flyover
    low_hz, high_hz = TELEPHONY_BAND_HZ
    assert (low_hz, high_hz) == (300.0, 3_400.0)
    bandlimited = apply_telephony_bandpass(wideband, 48_000)
    telephony = resample_audio(bandlimited, 48_000, 8_000)
    telephony = _normalise_peak(telephony, target_peak=0.9).astype(np.float32)
    return AudioChunk(
        samples=telephony,
        sample_rate=8_000,
        timestamp_utc=utc_now(),
        mode="telephony",
        source_id="telephony-fixture",
    )


def test_compute_stft_uses_high_resolution_parameters() -> None:
    sample_rate = 16_000
    times = np.arange(sample_rate, dtype=np.float64) / sample_rate
    samples = np.sin(2.0 * np.pi * 1_000.0 * times)
    stft = compute_stft(samples, sample_rate)

    assert stft.magnitude.ndim == 2
    assert stft.times_s.shape[0] == stft.magnitude.shape[0]
    assert stft.frequencies_hz.shape[0] == N_FFT // 2 + 1
    assert stft.frequencies_hz[1] == pytest.approx(sample_rate / N_FFT, rel=1e-9)
    assert np.allclose(np.diff(stft.times_s), HOP_LENGTH / sample_rate)

    tone_bin = int(np.argmin(np.abs(stft.frequencies_hz - 1_000.0)))
    assert tone_bin == int(np.argmax(stft.magnitude.mean(axis=0)))


def test_telephony_detector_recovers_synthetic_doppler_curve(
    telephony_chunk: AudioChunk,
    synthetic_flyover: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    _wideband, truth_times, truth_freqs = synthetic_flyover

    processed = preprocess_chunk(telephony_chunk)
    detections = detect_chunk(processed)
    curve = track_curve(detections)

    expected = np.interp(curve.times_s, truth_times, truth_freqs)
    relative_error = np.abs(curve.freqs_hz - expected) / expected

    assert curve.mode == "telephony"
    assert curve.confidence > 0.5
    assert float(np.mean(relative_error)) < 0.05
    assert float(np.max(relative_error)) < 0.05
    # The recovered path must be the fundamental (120 Hz rest), not a harmonic.
    assert curve.min_freq_hz > 0.7 * FUNDAMENTAL_HZ
    assert curve.max_freq_hz < 1.3 * FUNDAMENTAL_HZ
    assert curve.relative_shift[0] > 0.0
    assert curve.relative_shift[-1] < 0.0


def test_wideband_detector_tracks_dominant_fundamental_peak(
    synthetic_flyover: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    wideband, truth_times, truth_freqs = synthetic_flyover
    chunk = AudioChunk(
        samples=wideband,
        sample_rate=48_000,
        timestamp_utc=utc_now(),
        mode="wideband",
        source_id="wideband-fixture",
    )

    curve = track_curve(detect_chunk(preprocess_chunk(chunk)))
    expected = np.interp(curve.times_s, truth_times, truth_freqs)
    relative_error = np.abs(curve.freqs_hz - expected) / expected

    assert curve.mode == "wideband"
    assert float(np.mean(relative_error)) < 0.02
    assert float(np.max(relative_error)) < 0.02


def test_telephony_gate_rejects_broadband_speech_like_transient(
    telephony_chunk: AudioChunk,
) -> None:
    samples = np.array(telephony_chunk.samples, dtype=np.float32, copy=True)
    sample_rate = telephony_chunk.sample_rate
    rng = np.random.default_rng(11)
    start = int(4.5 * sample_rate)
    end = int(4.9 * sample_rate)
    samples[start:end] += (1.5 * rng.standard_normal(end - start)).astype(np.float32)
    burst_chunk = AudioChunk(
        samples=samples,
        sample_rate=sample_rate,
        timestamp_utc=telephony_chunk.timestamp_utc,
        mode="telephony",
        source_id="transient-fixture",
    )

    detections = detect_chunk(preprocess_chunk(burst_chunk))
    burst_mask = (detections.times_s >= 4.5) & (detections.times_s <= 4.9)
    burst_core = (detections.times_s >= 4.6) & (detections.times_s <= 4.8)

    assert detections.gate_mask is not None
    assert float(np.mean(detections.gate_mask[~burst_mask])) > 0.95
    assert float(np.mean(detections.gate_mask[burst_core])) == 0.0
    assert float(np.mean(detections.gate_mask[burst_mask])) < 0.4
