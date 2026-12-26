"""In-memory audio preprocessing for Doppler analysis.

Every function in this module operates on :class:`AudioChunk` objects (or plain
in-memory NumPy arrays internally).  Nothing here touches the filesystem.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, signal

from skytrace.models import AudioChunk

TARGET_SAMPLE_RATE = 16_000
TELEPHONY_BAND_HZ = (300.0, 3_200.0)
BANDPASS_ORDER = 4

# Parameters for the rolling-median spectral whitening stage.
WHITENING_N_FFT = 1_024
WHITENING_HOP = 256
WHITENING_MEDIAN_BINS = 41


def _normalise_peak(samples: np.ndarray, *, target_peak: float = 1.0) -> np.ndarray:
    """Peak-normalise a signal to ``target_peak``; leave silence untouched."""
    arr = np.asarray(samples, dtype=np.float64)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.0:
        arr = arr * (target_peak / peak)
    return arr


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Polyphase resample a mono float signal."""
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    arr = np.asarray(samples, dtype=np.float64)
    if source_rate == target_rate:
        return arr.copy()
    divisor = math.gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    return signal.resample_poly(arr, up, down)


def _bandpass_telephony(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply a zero-phase 4th-order Butterworth 300-3200 Hz bandpass."""
    arr = np.asarray(samples, dtype=np.float64)
    low_hz, high_hz = TELEPHONY_BAND_HZ
    nyquist = sample_rate / 2.0
    if high_hz >= nyquist:
        raise ValueError(
            f"sample_rate {sample_rate} Hz is too low for telephony band "
            f"{low_hz:g}-{high_hz:g} Hz"
        )
    sos = signal.butter(
        BANDPASS_ORDER,
        [low_hz, high_hz],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    try:
        return signal.sosfiltfilt(sos, arr)
    except ValueError:
        # ``sosfiltfilt`` needs a minimum number of samples for its padding.
        # Fall back to causal filtering for very short in-memory chunks.
        return signal.sosfilt(sos, arr)


def _spectral_whiten(
    samples: np.ndarray,
    sample_rate: int,
    *,
    n_fft: int = WHITENING_N_FFT,
    hop: int = WHITENING_HOP,
    median_bins: int = WHITENING_MEDIAN_BINS,
) -> np.ndarray:
    """Flatten the spectral envelope with a rolling-median whitening filter.

    For each STFT frame the magnitude spectrum is divided by a running median
    across neighbouring frequency bins.  This removes the fixed spectral
    colouration of a telephony channel and broadband noise floor while
    preserving (and sharpening) narrowband harmonic peaks.
    """
    arr = np.asarray(samples, dtype=np.float64)
    original_length = arr.shape[0]
    if original_length < 16:
        return arr.copy()

    # Pick a transform size that still gives a meaningful spectrum for short
    # chunks while keeping the default high-resolution hop for normal audio.
    if arr.shape[0] < n_fft:
        n_fft = max(16, 1 << int(math.floor(math.log2(max(arr.shape[0], 16)))))
        hop = max(1, min(hop, n_fft // 4))

    freqs, _times, spectrum = signal.stft(
        arr,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        boundary="zeros",
        padded=True,
    )
    magnitude = np.abs(spectrum)
    if magnitude.size == 0:
        return arr.copy()

    kernel = int(min(max(3, median_bins), magnitude.shape[0]))
    if kernel % 2 == 0:
        kernel -= 1
    if kernel >= 3:
        baseline = ndimage.median_filter(magnitude, size=(kernel, 1), mode="nearest")
    else:
        baseline = magnitude

    eps = max(float(np.max(magnitude)) * 1e-6, np.finfo(np.float64).tiny)
    # Preserve phase and set the new magnitude to |Z| / local_median.
    whitened_spectrum = spectrum / np.maximum(baseline, eps)

    _, reconstructed = signal.istft(
        whitened_spectrum,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        input_onesided=True,
        boundary=True,
    )
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    if reconstructed.shape[0] < original_length:
        reconstructed = np.pad(reconstructed, (0, original_length - reconstructed.shape[0]))
    else:
        reconstructed = reconstructed[:original_length]
    return reconstructed


def preprocess_chunk(
    chunk: AudioChunk,
    *,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    apply_telephony_filter: bool = True,
    apply_whitening: bool = True,
    apply_bandpass: bool | None = None,
    whiten: bool | None = None,
) -> AudioChunk:
    """Return a normalised mono float32 16 kHz copy of ``chunk``.

    In ``telephony`` mode the signal is additionally passed through an
    optional 4th-order Butterworth 300-3200 Hz bandpass and a rolling-median
    spectral whitening stage.  ``apply_bandpass`` and ``whiten`` are accepted
    as aliases for ``apply_telephony_filter`` and ``apply_whitening``.
    """
    if not isinstance(chunk, AudioChunk):
        raise TypeError("preprocess_chunk expects an AudioChunk")
    if apply_bandpass is not None:
        apply_telephony_filter = bool(apply_bandpass)
    if whiten is not None:
        apply_whitening = bool(whiten)

    samples = np.asarray(chunk.samples, dtype=np.float64)
    samples = _resample(samples, chunk.sample_rate, target_sample_rate)

    if chunk.mode == "telephony":
        if apply_telephony_filter:
            samples = _bandpass_telephony(samples, target_sample_rate)
        if apply_whitening:
            samples = _spectral_whiten(samples, target_sample_rate)

    samples = _normalise_peak(samples, target_peak=1.0)
    samples = np.ascontiguousarray(samples, dtype=np.float32)

    return AudioChunk(
        samples=samples,
        sample_rate=int(target_sample_rate),
        timestamp_utc=chunk.timestamp_utc,
        mode=chunk.mode,
        source_id=chunk.source_id,
    )


# Familiar short alias.
preprocess = preprocess_chunk

__all__ = [
    "BANDPASS_ORDER",
    "TARGET_SAMPLE_RATE",
    "TELEPHONY_BAND_HZ",
    "WHITENING_HOP",
    "WHITENING_MEDIAN_BINS",
    "WHITENING_N_FFT",
    "preprocess",
    "preprocess_chunk",
]
