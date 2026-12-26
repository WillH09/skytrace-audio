"""Tests for in-memory audio preprocessing."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from skytrace.dsp.preprocess import preprocess_chunk
from skytrace.models import AudioChunk, utc_now


def _band_energy(samples: np.ndarray, sample_rate: int, low_hz: float, high_hz: float) -> float:
    data = np.asarray(samples, dtype=np.float64)
    spectrum = np.fft.rfft(data)
    freqs = np.fft.rfftfreq(data.shape[0], d=1.0 / sample_rate)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    return float(np.sum(np.abs(spectrum[mask]) ** 2))


def test_preprocess_resamples_normalises_and_preserves_chunk_metadata() -> None:
    sample_rate = 8_000
    times = np.arange(int(0.5 * sample_rate), dtype=np.float64) / sample_rate
    samples = (0.1 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    timestamp = utc_now()
    chunk = AudioChunk(
        samples=samples,
        sample_rate=sample_rate,
        timestamp_utc=timestamp,
        mode="wideband",
        source_id="sdr-test",
    )

    processed = preprocess_chunk(chunk)

    assert processed.sample_rate == 16_000
    assert processed.samples.dtype == np.float32
    assert processed.samples.ndim == 1
    assert not processed.samples.flags.writeable
    assert np.all(np.isfinite(processed.samples))
    assert float(np.max(np.abs(processed.samples))) == pytest.approx(1.0, rel=1e-5)
    assert processed.timestamp_utc == timestamp
    assert processed.source_id == "sdr-test"
    assert processed.mode == "wideband"


def test_preprocess_telephony_applies_300_3200_bandpass() -> None:
    sample_rate = 8_000
    times = np.arange(int(0.5 * sample_rate), dtype=np.float64) / sample_rate
    low_tone = 0.4 * np.sin(2.0 * np.pi * 100.0 * times)
    mid_tone = 0.4 * np.sin(2.0 * np.pi * 1_000.0 * times)
    chunk = AudioChunk(
        samples=(low_tone + mid_tone).astype(np.float32),
        sample_rate=sample_rate,
        timestamp_utc=utc_now(),
        mode="telephony",
        source_id="phone",
    )

    processed = preprocess_chunk(chunk, apply_whitening=False)

    low_energy = _band_energy(processed.samples, processed.sample_rate, 60.0, 160.0)
    mid_energy = _band_energy(processed.samples, processed.sample_rate, 800.0, 1_200.0)
    assert 10.0 * np.log10((low_energy + 1e-30) / (mid_energy + 1e-30)) < -20.0


def test_preprocess_telephony_whitening_flattens_coloured_noise() -> None:
    sample_rate = 8_000
    rng = np.random.default_rng(7)
    white = rng.standard_normal(int(1.0 * sample_rate))
    # Strongly tilt the noise spectrum downward across the telephony band.
    sos = signal.butter(2, 700.0, btype="lowpass", fs=sample_rate, output="sos")
    coloured = signal.sosfilt(sos, white)
    coloured = coloured + 0.15 * white
    chunk = AudioChunk(
        samples=coloured.astype(np.float32),
        sample_rate=sample_rate,
        timestamp_utc=utc_now(),
        mode="telephony",
        source_id="phone",
    )

    without_whitening = preprocess_chunk(chunk, apply_whitening=False)
    whitened = preprocess_chunk(chunk, apply_whitening=True)

    def low_high_ratio(samples: np.ndarray, rate: int) -> float:
        low = _band_energy(samples, rate, 350.0, 900.0)
        high = _band_energy(samples, rate, 2_000.0, 3_000.0)
        return low / high

    before = low_high_ratio(without_whitening.samples, without_whitening.sample_rate)
    after = low_high_ratio(whitened.samples, whitened.sample_rate)
    assert before > 4.0
    assert after < before / 2.0
    assert np.all(np.isfinite(whitened.samples))
