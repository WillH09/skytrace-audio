"""Tests for the synthetic flyover WAV generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from generate_synthetic_audio import (
    DURATION_S,
    FUNDAMENTAL_HZ,
    HARMONIC_COUNT,
    SAMPLE_RATE,
    TELEPHONY_FILENAME,
    TELEPHONY_SAMPLE_RATE,
    WIDEBAND_FILENAME,
    FlyoverGeometry,
    apply_telephony_bandpass,
    generate_flyover_wavs,
    synthesize_engine_tone,
)


def _band_energy(samples: np.ndarray, sample_rate: int, low_hz: float, high_hz: float) -> float:
    spectrum = np.fft.rfft(samples.astype(np.float64))
    freqs = np.fft.rfftfreq(samples.shape[0], d=1.0 / sample_rate)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    power = np.abs(spectrum[mask]) ** 2
    return float(np.sum(power))


def test_generator_creates_both_wavs(tmp_path: Path) -> None:
    wideband_path, telephony_path = generate_flyover_wavs(tmp_path)

    assert wideband_path == tmp_path / WIDEBAND_FILENAME
    assert telephony_path == tmp_path / TELEPHONY_FILENAME
    assert wideband_path.is_file() and wideband_path.stat().st_size > 0
    assert telephony_path.is_file() and telephony_path.stat().st_size > 0

    wideband_info = sf.info(str(wideband_path))
    assert wideband_info.format == "WAV"
    assert wideband_info.samplerate == SAMPLE_RATE
    assert wideband_info.channels == 1
    assert wideband_info.duration == pytest.approx(DURATION_S, abs=0.01)

    telephony_info = sf.info(str(telephony_path))
    assert telephony_info.format == "WAV"
    assert telephony_info.samplerate == TELEPHONY_SAMPLE_RATE
    assert telephony_info.channels == 1
    assert telephony_info.duration == pytest.approx(DURATION_S, abs=0.01)

    wideband, rate = sf.read(str(wideband_path), dtype="float32")
    assert wideband.ndim == 1
    assert wideband.shape[0] == int(DURATION_S * rate)
    assert np.all(np.isfinite(wideband))
    assert 0.05 < float(np.sqrt(np.mean(wideband**2))) < 0.8


def test_doppler_curve_is_monotonic_s_curve() -> None:
    geometry = FlyoverGeometry()
    times = np.linspace(0.0, DURATION_S, 1001)
    freqs = geometry.observed_frequency_hz(times, FUNDAMENTAL_HZ)

    assert freqs[0] > FUNDAMENTAL_HZ * 1.1  # approaching: blueshifted
    assert freqs[-1] < FUNDAMENTAL_HZ * 0.9  # receding: redshifted
    assert freqs[500] == pytest.approx(FUNDAMENTAL_HZ, rel=1e-9)
    assert np.all(np.diff(freqs) < 0)

    radial = geometry.radial_velocity_mps(times)
    assert radial[0] > 0
    assert radial[-1] < 0
    assert radial[500] == pytest.approx(0.0, abs=1e-9)


def test_engine_tone_contains_fundamental_and_harmonics() -> None:
    sample_rate = SAMPLE_RATE
    times = np.arange(sample_rate, dtype=np.float64) / sample_rate
    freqs = np.full_like(times, FUNDAMENTAL_HZ)
    tone = synthesize_engine_tone(times, freqs)

    spectrum = np.abs(np.fft.rfft(tone))
    bins = np.fft.rfftfreq(tone.shape[0], d=1.0 / sample_rate)
    for harmonic in range(1, HARMONIC_COUNT + 1):
        target = harmonic * FUNDAMENTAL_HZ
        nearest = int(np.argmin(np.abs(bins - target)))
        assert spectrum[nearest] > 1.0


def test_telephony_bandpass_rejects_out_of_band_energy(tmp_path: Path) -> None:
    wideband_path, _ = generate_flyover_wavs(tmp_path)
    wideband, rate = sf.read(str(wideband_path), dtype="float64")
    filtered = apply_telephony_bandpass(wideband, rate)

    low_wide = _band_energy(wideband, rate, 60.0, 220.0)
    low_filtered = _band_energy(filtered, rate, 60.0, 220.0)
    high_wide = _band_energy(wideband, rate, 4_000.0, 8_000.0)
    high_filtered = _band_energy(filtered, rate, 4_000.0, 8_000.0)

    assert 10.0 * np.log10(low_filtered / low_wide) < -20.0
    assert 10.0 * np.log10(high_filtered / high_wide) < -20.0

    passband_energy = _band_energy(filtered, rate, 400.0, 3_300.0)
    assert passband_energy > 10.0 * low_filtered
    assert passband_energy > 10.0 * high_filtered


def test_telephony_wav_is_8khz_band_limited(tmp_path: Path) -> None:
    wideband_path, telephony_path = generate_flyover_wavs(tmp_path)
    wideband, wide_rate = sf.read(str(wideband_path), dtype="float64")
    telephony, telephony_rate = sf.read(str(telephony_path), dtype="float64")

    assert telephony_rate == TELEPHONY_SAMPLE_RATE
    assert telephony.shape[0] == int(DURATION_S * TELEPHONY_SAMPLE_RATE)

    telephony_low = _band_energy(telephony, telephony_rate, 60.0, 220.0)
    telephony_passband = _band_energy(telephony, telephony_rate, 400.0, 3_300.0)
    assert 10.0 * np.log10(telephony_low / telephony_passband) < -25.0

    # The telephony version should retain the engine harmonics in its passband.
    wide_passband = _band_energy(wideband, wide_rate, 400.0, 3_300.0)
    assert wide_passband > 0.0
    assert telephony_passband > 0.0
