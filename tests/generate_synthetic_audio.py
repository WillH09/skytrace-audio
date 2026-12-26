#!/usr/bin/env python3
"""Synthesize realistic synthetic aircraft flyover recordings.

The generator produces two 10-second mono WAV files:

* ``flyover_wideband.wav`` - 48 kHz capture with a 120 Hz engine fundamental,
  harmonics 2x-12x following a physically derived Doppler S-curve, a flyover
  amplitude envelope, and shaped ambient noise.
* ``flyover_telephony.wav`` - the same recording degraded through a 300-3400 Hz
  telephony bandpass filter and resampled to 8 kHz.

The geometry is a straight, constant-speed, constant-altitude flyover passing
its closest point of approach (CPA) at the midpoint of the clip. Only the
radial velocity component produces Doppler shift, so the observed frequency is::

    f_obs(t) = f_rest * c / (c - v_r(t))

where ``v_r(t)`` is positive while the aircraft is approaching the receiver.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
from scipy import integrate, signal

SAMPLE_RATE = 48_000
TELEPHONY_SAMPLE_RATE = 8_000
DURATION_S = 10.0
FUNDAMENTAL_HZ = 120.0
HARMONIC_COUNT = 12
SPEED_OF_SOUND_MPS = 343.0
AIRCRAFT_SPEED_MPS = 80.0
ALTITUDE_M = 500.0
LATERAL_OFFSET_M = 300.0
NOISE_SNR_DB = 8.0
DEFAULT_SEED = 20261221
TELEPHONY_BAND_HZ = (300.0, 3400.0)
WIDEBAND_FILENAME = "flyover_wideband.wav"
TELEPHONY_FILENAME = "flyover_telephony.wav"


@dataclass(frozen=True, slots=True)
class FlyoverGeometry:
    """Straight-line flyover geometry relative to a stationary receiver."""

    speed_mps: float = AIRCRAFT_SPEED_MPS
    altitude_m: float = ALTITUDE_M
    lateral_offset_m: float = LATERAL_OFFSET_M
    cpa_time_s: float = DURATION_S / 2.0
    speed_of_sound_mps: float = SPEED_OF_SOUND_MPS

    @property
    def closest_range_m(self) -> float:
        """Slant range at closest point of approach."""
        return math.hypot(self.altitude_m, self.lateral_offset_m)

    def slant_range_m(self, times_s: np.ndarray) -> np.ndarray:
        """Slant range from receiver to aircraft at each time."""
        dt = np.asarray(times_s, dtype=np.float64) - self.cpa_time_s
        along_track = self.speed_mps * dt
        return np.sqrt(along_track**2 + self.closest_range_m**2)

    def radial_velocity_mps(self, times_s: np.ndarray) -> np.ndarray:
        """Radial velocity toward the receiver (positive while approaching)."""
        dt = np.asarray(times_s, dtype=np.float64) - self.cpa_time_s
        ranges = self.slant_range_m(times_s)
        return -(self.speed_mps**2 * dt) / ranges

    def observed_frequency_hz(
        self,
        times_s: np.ndarray,
        rest_frequency_hz: float,
    ) -> np.ndarray:
        """Doppler-shifted frequency for a source emitting at rest frequency."""
        if rest_frequency_hz <= 0:
            raise ValueError("rest_frequency_hz must be positive")
        v_r = self.radial_velocity_mps(times_s)
        c = self.speed_of_sound_mps
        if np.any(v_r >= c):
            raise ValueError("aircraft speed approaches or exceeds the speed of sound")
        return rest_frequency_hz * c / (c - v_r)

    def amplitude_envelope(self, times_s: np.ndarray) -> np.ndarray:
        """Distance attenuation envelope peaking at closest approach."""
        r0 = self.closest_range_m
        ranges = self.slant_range_m(times_s)
        return (r0 / ranges) ** 1.5


def synthesize_engine_tone(
    times_s: np.ndarray,
    fundamental_freqs_hz: np.ndarray,
    *,
    harmonic_count: int = HARMONIC_COUNT,
) -> np.ndarray:
    """Build a harmonic engine tone following an instantaneous frequency curve.

    Phase is integrated from instantaneous frequency so each harmonic stays
    phase-coherent through the Doppler shift.
    """
    times = np.asarray(times_s, dtype=np.float64)
    freqs = np.asarray(fundamental_freqs_hz, dtype=np.float64)
    if times.ndim != 1 or freqs.shape != times.shape:
        raise ValueError("times_s and fundamental_freqs_hz must be equal-length 1-D arrays")
    if harmonic_count < 1:
        raise ValueError("harmonic_count must be at least 1")

    phase = 2.0 * np.pi * integrate.cumulative_trapezoid(freqs, times, initial=0.0)
    tone = np.zeros_like(times)
    for harmonic in range(1, harmonic_count + 1):
        weight = 1.0 / harmonic**1.15
        tone += weight * np.sin(harmonic * phase)
    peak = float(np.max(np.abs(tone)))
    if peak > 0.0:
        tone /= peak
    return tone


def synthesize_ambient_noise(
    num_samples: int,
    sample_rate: int,
    rng: np.random.Generator,
    *,
    cutoff_hz: float = 6_000.0,
) -> np.ndarray:
    """Generate shaped broadband ambient noise, normalised to unit RMS."""
    white = rng.standard_normal(num_samples)
    cutoff = min(cutoff_hz, 0.45 * sample_rate)
    sos = signal.butter(2, cutoff, btype="lowpass", fs=sample_rate, output="sos")
    noise = signal.sosfilt(sos, white)
    rms = float(np.sqrt(np.mean(noise**2)))
    return noise / rms if rms > 0 else noise


def apply_telephony_bandpass(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Zero-phase 300-3400 Hz bandpass emulating telephony audio."""
    low_hz, high_hz = TELEPHONY_BAND_HZ
    nyquist = sample_rate / 2.0
    if high_hz >= nyquist:
        raise ValueError(
            f"sample_rate {sample_rate} Hz is too low for telephony band {low_hz}-{high_hz} Hz"
        )
    sos = signal.butter(
        4,
        [low_hz, high_hz],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    return signal.sosfiltfilt(sos, np.asarray(samples, dtype=np.float64))


def resample_audio(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Polyphase resample mono audio between two sample rates."""
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate:
        return np.asarray(samples, dtype=np.float64).copy()
    divisor = math.gcd(source_rate, target_rate)
    up = target_rate // divisor
    down = source_rate // divisor
    return signal.resample_poly(samples, up, down)


def _normalise_peak(samples: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(samples)))
    if peak <= target_peak or peak == 0.0:
        return samples
    return samples * (target_peak / peak)


def synthesize_flyover(
    *,
    duration_s: float = DURATION_S,
    sample_rate: int = SAMPLE_RATE,
    seed: int = DEFAULT_SEED,
    snr_db: float = NOISE_SNR_DB,
) -> tuple[np.ndarray, FlyoverGeometry, np.ndarray]:
    """Synthesize a wideband flyover signal.

    Returns the mono float32 samples, the geometry used, and the instantaneous
    fundamental frequency curve in Hz.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if sample_rate < 2 * TELEPHONY_BAND_HZ[1]:
        raise ValueError("sample_rate must exceed 6800 Hz")

    num_samples = int(round(duration_s * sample_rate))
    times = np.arange(num_samples, dtype=np.float64) / sample_rate
    geometry = FlyoverGeometry(cpa_time_s=duration_s / 2.0)
    rng = np.random.default_rng(seed)

    fundamental_freqs = geometry.observed_frequency_hz(times, FUNDAMENTAL_HZ)
    tone = synthesize_engine_tone(times, fundamental_freqs)
    tone *= geometry.amplitude_envelope(times)

    tone_rms = float(np.sqrt(np.mean(tone**2)))
    noise = synthesize_ambient_noise(num_samples, sample_rate, rng)
    noise *= tone_rms / (10.0 ** (snr_db / 20.0))

    mix = _normalise_peak(tone + noise)
    return mix.astype(np.float32), geometry, fundamental_freqs


def generate_flyover_wavs(
    output_dir: Path | str,
    *,
    duration_s: float = DURATION_S,
    sample_rate: int = SAMPLE_RATE,
    telephony_sample_rate: int = TELEPHONY_SAMPLE_RATE,
    seed: int = DEFAULT_SEED,
) -> tuple[Path, Path]:
    """Write wideband and telephony-degraded flyover WAVs to ``output_dir``."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    wideband, _, _ = synthesize_flyover(
        duration_s=duration_s,
        sample_rate=sample_rate,
        seed=seed,
    )

    bandlimited = apply_telephony_bandpass(wideband, sample_rate)
    telephony = resample_audio(bandlimited, sample_rate, telephony_sample_rate)
    telephony = _normalise_peak(telephony, target_peak=0.9).astype(np.float32)

    wideband_path = output_path / WIDEBAND_FILENAME
    telephony_path = output_path / TELEPHONY_FILENAME
    sf.write(wideband_path, wideband, sample_rate, subtype="PCM_16", format="WAV")
    sf.write(telephony_path, telephony, telephony_sample_rate, subtype="PCM_16", format="WAV")
    return wideband_path, telephony_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "fixtures",
        help="Directory for generated WAV files (default: tests/fixtures).",
    )
    parser.add_argument("--duration", type=float, default=DURATION_S, help="Clip length in seconds.")
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE, help="Wideband sample rate.")
    parser.add_argument(
        "--telephony-sample-rate",
        type=int,
        default=TELEPHONY_SAMPLE_RATE,
        help="Telephony sample rate.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for fixture generation."""
    args = _parse_args(argv)
    wideband_path, telephony_path = generate_flyover_wavs(
        args.output_dir,
        duration_s=args.duration,
        sample_rate=args.sample_rate,
        telephony_sample_rate=args.telephony_sample_rate,
        seed=args.seed,
    )
    print(f"wrote {wideband_path} ({wideband_path.stat().st_size} bytes)")
    print(f"wrote {telephony_path} ({telephony_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
