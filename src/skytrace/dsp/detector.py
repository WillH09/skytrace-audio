"""Spectral candidate detection for wideband and telephony audio.

The detector works purely on in-memory :class:`AudioChunk` objects and emits
per-frame candidate frequencies and scores for the dynamic-programming tracker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal

from skytrace.models import AudioChunk, AudioMode

N_FFT = 4_096
HOP_LENGTH = 256

TELEPHONY_LOW_HZ = 300.0
TELEPHONY_HIGH_HZ = 3_200.0

F0_MIN_HZ = 50.0
F0_MAX_HZ = 400.0
F0_STEP_HZ = 0.25
# Mild harmonic-count normalisation: true fundamentals have more in-band
# harmonics than integer multiples of the fundamental, while sub-harmonics
# would otherwise collect too much broadband noise across their many empty
# comb teeth.  A small exponent (rather than 1/sqrt(N) or 1/N) balances both.
HARMONIC_WEIGHT_EXPONENT = 0.1

WIDEBAND_MIN_HZ = 40.0
WIDEBAND_MAX_HZ = 6_000.0

DEFAULT_MAX_CANDIDATES = 8

# Speech/transient gate parameters for telephony mode.
FLUX_THRESHOLD = 0.15
FLATNESS_THRESHOLD = 0.40


@dataclass(frozen=True)
class StftResult:
    """Magnitude spectrogram and its time/frequency axes."""

    frequencies_hz: np.ndarray
    times_s: np.ndarray
    magnitude: np.ndarray

    @property
    def power(self) -> np.ndarray:
        return self.magnitude**2


@dataclass(frozen=True)
class DetectionResult:
    """Per-frame candidate frequencies and scores for curve tracking.

    ``candidate_freqs_hz`` and ``candidate_scores`` have shape
    ``(num_frames, max_candidates)``.  Missing slots are padded with ``NaN``.
    """

    times_s: np.ndarray
    candidate_freqs_hz: np.ndarray
    candidate_scores: np.ndarray
    mode: AudioMode
    gate_mask: np.ndarray | None = None
    frame_confidence: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.times_s.shape[0])


def compute_stft(
    samples: np.ndarray,
    sample_rate: int,
    *,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> StftResult:
    """Compute a high-resolution Hann-windowed STFT magnitude spectrogram."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("samples must be a 1-D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if n_fft <= 0 or hop_length <= 0:
        raise ValueError("n_fft and hop_length must be positive")
    if x.size == 0:
        raise ValueError("samples must not be empty")

    # Ensure at least two overlapping frames so downstream curve models always
    # have a strictly increasing time axis.
    min_length = n_fft + hop_length
    if x.size < min_length:
        x = np.pad(x, (0, min_length - x.size))

    window = signal.windows.hann(n_fft, sym=False)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop_length]
    num_frames = frames.shape[0]
    windowed = frames * window
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=-1)
    magnitude = np.abs(spectrum)
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    times = (np.arange(num_frames, dtype=np.float64) * hop_length + n_fft / 2.0) / sample_rate
    return StftResult(
        frequencies_hz=frequencies.astype(np.float64, copy=False),
        times_s=times,
        magnitude=np.ascontiguousarray(magnitude, dtype=np.float64),
    )


def _build_comb_matrix(
    frequencies_hz: np.ndarray,
    *,
    f0_min: float = F0_MIN_HZ,
    f0_max: float = F0_MAX_HZ,
    f0_step: float = F0_STEP_HZ,
    low_hz: float = TELEPHONY_LOW_HZ,
    high_hz: float = TELEPHONY_HIGH_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a harmonic comb-filter matrix for candidate fundamentals.

    Returns ``(f0_grid_hz, comb)`` where ``comb`` has shape
    ``(num_candidates, num_inband_bins)``.  Each harmonic contributes weight
    ``1 / N**HARMONIC_WEIGHT_EXPONENT`` split linearly across the two nearest
    bins.  The mild count penalty stops sub-harmonics (which collect noise in
    many empty teeth) from outscoring the true fundamental, while still
    rewarding the denser harmonic series of a true fundamental over a sparse
    subset of its upper harmonics.
    """
    df = float(frequencies_hz[1] - frequencies_hz[0])
    inband = (frequencies_hz >= low_hz) & (frequencies_hz <= high_hz)
    band_freqs = frequencies_hz[inband]
    num_band_bins = band_freqs.shape[0]
    first_bin = int(np.flatnonzero(inband)[0])
    band_max = float(band_freqs[-1]) if num_band_bins else high_hz

    f0_grid = np.arange(f0_min, f0_max + 0.5 * f0_step, f0_step, dtype=np.float64)
    comb = np.zeros((f0_grid.shape[0], num_band_bins), dtype=np.float64)

    for idx, f0 in enumerate(f0_grid):
        k_min = max(1, int(np.ceil(low_hz / f0)))
        k_max = int(np.floor(band_max / f0))
        if k_max < k_min:
            continue
        harmonics = np.arange(k_min, k_max + 1, dtype=np.float64) * f0
        harmonics = harmonics[(harmonics >= low_hz) & (harmonics <= band_max)]
        if harmonics.size == 0:
            continue
        weight = 1.0 / float(harmonics.size) ** HARMONIC_WEIGHT_EXPONENT
        positions = harmonics / df - first_bin
        lower = np.floor(positions).astype(np.int64)
        frac = positions - lower
        np.add.at(comb[idx], np.clip(lower, 0, num_band_bins - 1), weight * (1.0 - frac))
        np.add.at(
            comb[idx],
            np.clip(lower + 1, 0, num_band_bins - 1),
            weight * frac,
        )
    return f0_grid, comb


def score_telephony_comb(
    stft: StftResult,
    *,
    low_hz: float = TELEPHONY_LOW_HZ,
    high_hz: float = TELEPHONY_HIGH_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score harmonic-comb candidates for every STFT frame.

    Returns ``(f0_grid_hz, raw_scores, inband_power)`` with ``raw_scores`` of
    shape ``(num_frames, num_candidates)``.
    """
    freqs = stft.frequencies_hz
    inband = (freqs >= low_hz) & (freqs <= high_hz)
    band_power = stft.power[:, inband]
    f0_grid, comb = _build_comb_matrix(
        freqs,
        low_hz=low_hz,
        high_hz=high_hz,
    )
    raw_scores = band_power @ comb.T
    inband_power = np.sum(band_power, axis=1)
    return f0_grid, raw_scores, inband_power


def _telephony_gate(
    stft: StftResult,
    *,
    low_hz: float = TELEPHONY_LOW_HZ,
    high_hz: float = TELEPHONY_HIGH_HZ,
    flux_threshold: float = FLUX_THRESHOLD,
    flatness_threshold: float = FLATNESS_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spectral-flux and spectral-flatness transient gate.

    Returns ``(gate_mask, flux, flatness)``.  Frames with a large positive
    spectral change (speech onsets/transients) or a noise-like flat spectrum
    are rejected.
    """
    freqs = stft.frequencies_hz
    inband = (freqs >= low_hz) & (freqs <= high_hz)
    mag = stft.magnitude[:, inband]
    power = stft.power[:, inband]
    num_frames = mag.shape[0]

    # Positive spectral flux between consecutive frames, normalised by the
    # current frame's spectral energy.  This responds both to spectral-shape
    # changes and to sudden energy onsets such as speech plosives.
    frame_sum = np.sum(mag, axis=1)
    flux = np.zeros(num_frames, dtype=np.float64)
    if num_frames > 1:
        diff = np.maximum(mag[1:] - mag[:-1], 0.0)
        flux[1:] = np.sum(diff, axis=1) / np.maximum(frame_sum[1:], np.finfo(np.float64).tiny)

    # Spectral flatness = geometric mean / arithmetic mean of the power.
    eps = max(float(np.max(power)) * 1e-12, np.finfo(np.float64).tiny)
    safe_power = power + eps
    geometric = np.exp(np.mean(np.log(safe_power), axis=1))
    arithmetic = np.mean(safe_power, axis=1)
    flatness = geometric / np.maximum(arithmetic, eps)

    gate_mask = (flux <= flux_threshold) & (flatness <= flatness_threshold)
    # Always allow the first frame; it has no predecessor for flux gating.
    if num_frames:
        gate_mask[0] = flatness[0] <= flatness_threshold
    return gate_mask, flux, flatness


def _select_top_peaks(
    row: np.ndarray,
    axis_values: np.ndarray,
    *,
    max_candidates: int,
    min_height: float = 0.0,
    require_local_max: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the strongest local maxima from a 1-D score curve."""
    values = np.asarray(row, dtype=np.float64)
    if values.size == 0:
        return np.empty(0), np.empty(0)
    peak_idx = np.empty(0, dtype=np.int64)
    if require_local_max and values.size >= 3:
        peak_idx, _ = signal.find_peaks(values, height=min_height)
    if peak_idx.size == 0:
        peak_idx = np.array([int(np.argmax(values))], dtype=np.int64)
    heights = values[peak_idx]
    order = np.argsort(heights)[::-1][:max_candidates]
    selected = peak_idx[order]
    return np.asarray(axis_values[selected], dtype=np.float64), np.asarray(heights[order], dtype=np.float64)


def _pad_candidates(
    freqs_list: list[np.ndarray],
    scores_list: list[np.ndarray],
    max_candidates: int,
) -> tuple[np.ndarray, np.ndarray]:
    num_frames = len(freqs_list)
    freqs = np.full((num_frames, max_candidates), np.nan, dtype=np.float64)
    scores = np.full((num_frames, max_candidates), np.nan, dtype=np.float64)
    for t, (f, s) in enumerate(zip(freqs_list, scores_list)):
        count = min(f.shape[0], max_candidates)
        if count:
            freqs[t, :count] = f[:count]
            scores[t, :count] = s[:count]
    return freqs, scores


def detect_telephony_candidates(
    stft: StftResult,
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    flux_threshold: float = FLUX_THRESHOLD,
    flatness_threshold: float = FLATNESS_THRESHOLD,
) -> DetectionResult:
    """Detect fundamental-frequency candidates in telephony mode."""
    f0_grid, raw_scores, inband_power = score_telephony_comb(stft)
    gate_mask, flux, flatness = _telephony_gate(
        stft,
        flux_threshold=flux_threshold,
        flatness_threshold=flatness_threshold,
    )

    frame_max = np.max(raw_scores, axis=1)
    eps = max(float(np.max(raw_scores)) * 1e-12, np.finfo(np.float64).tiny)
    peak_fraction = frame_max / np.maximum(inband_power, eps)

    freqs_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    for t in range(raw_scores.shape[0]):
        row = raw_scores[t]
        # Normalise within frame so the tracker's data term is comparable;
        # gated frames receive zero score and therefore only carry smoothness.
        normalised = row / max(float(frame_max[t]), eps)
        f, s = _select_top_peaks(
            normalised,
            f0_grid,
            max_candidates=max_candidates,
        )
        if not gate_mask[t]:
            s = np.zeros_like(s)
        freqs_list.append(f)
        scores_list.append(s)

    freqs, scores = _pad_candidates(freqs_list, scores_list, max_candidates)
    frame_confidence = np.clip(peak_fraction * 4.0, 0.0, 1.0) * gate_mask
    return DetectionResult(
        times_s=stft.times_s.copy(),
        candidate_freqs_hz=freqs,
        candidate_scores=scores,
        mode="telephony",
        gate_mask=gate_mask,
        frame_confidence=frame_confidence,
        metadata={
            "method": "harmonic_comb",
            "flux": flux,
            "flatness": flatness,
            "gate_mask": gate_mask,
        },
    )


def detect_wideband_candidates(
    stft: StftResult,
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    min_hz: float = WIDEBAND_MIN_HZ,
    max_hz: float = WIDEBAND_MAX_HZ,
) -> DetectionResult:
    """Track dominant spectral peaks in wideband mode."""
    freqs = stft.frequencies_hz
    valid_bins = (freqs >= min_hz) & (freqs <= max_hz)
    bin_indices = np.flatnonzero(valid_bins)
    band_mag = stft.magnitude[:, valid_bins]
    band_freqs = freqs[valid_bins]
    num_frames = band_mag.shape[0]

    freqs_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    frame_confidence = np.zeros(num_frames, dtype=np.float64)
    eps = max(float(np.max(band_mag)) * 1e-12, np.finfo(np.float64).tiny)
    df = float(freqs[1] - freqs[0])

    for t in range(num_frames):
        row = band_mag[t]
        frame_max = float(np.max(row)) if row.size else 0.0
        if frame_max <= eps:
            freqs_list.append(np.array([band_freqs[0] if band_freqs.size else min_hz]))
            scores_list.append(np.array([0.0]))
            continue

        min_height = 0.08 * frame_max
        peak_idx, _ = signal.find_peaks(row, height=min_height, distance=2)
        if peak_idx.size == 0:
            peak_idx = np.array([int(np.argmax(row))], dtype=np.int64)
        heights = row[peak_idx]
        order = np.argsort(heights)[::-1][:max_candidates]
        selected = peak_idx[order]
        selected_heights = heights[order]

        # Sub-bin parabolic interpolation in log-magnitude for smoother peaks.
        refined = band_freqs[selected].astype(np.float64)
        for j, idx in enumerate(selected):
            full_idx = int(idx) + int(bin_indices[0])
            if 0 < full_idx < stft.magnitude.shape[1] - 1:
                left = np.log(max(stft.magnitude[t, full_idx - 1], eps))
                centre = np.log(max(stft.magnitude[t, full_idx], eps))
                right = np.log(max(stft.magnitude[t, full_idx + 1], eps))
                denom = left - 2.0 * centre + right
                if abs(denom) > 1e-12:
                    delta = 0.5 * (left - right) / denom
                    if abs(delta) <= 0.5:
                        refined[j] = freqs[full_idx] + delta * df

        scores = selected_heights / frame_max
        freqs_list.append(refined)
        scores_list.append(scores)
        frame_confidence[t] = 1.0 if frame_max > eps else 0.0

    cand_freqs, cand_scores = _pad_candidates(freqs_list, scores_list, max_candidates)
    gate_mask = np.ones(num_frames, dtype=bool)
    return DetectionResult(
        times_s=stft.times_s.copy(),
        candidate_freqs_hz=cand_freqs,
        candidate_scores=cand_scores,
        mode="wideband",
        gate_mask=gate_mask,
        frame_confidence=frame_confidence,
        metadata={"method": "spectral_peaks"},
    )


def detect_chunk(
    chunk: AudioChunk,
    *,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    flux_threshold: float = FLUX_THRESHOLD,
    flatness_threshold: float = FLATNESS_THRESHOLD,
) -> DetectionResult:
    """Compute STFT and spectral candidates directly from an ``AudioChunk``."""
    if not isinstance(chunk, AudioChunk):
        raise TypeError("detect_chunk expects an AudioChunk")
    stft = compute_stft(
        chunk.samples,
        chunk.sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    if chunk.mode == "telephony":
        return detect_telephony_candidates(
            stft,
            max_candidates=max_candidates,
            flux_threshold=flux_threshold,
            flatness_threshold=flatness_threshold,
        )
    return detect_wideband_candidates(stft, max_candidates=max_candidates)


# Familiar short alias.
detect = detect_chunk

__all__ = [
    "DEFAULT_MAX_CANDIDATES",
    "FLATNESS_THRESHOLD",
    "FLUX_THRESHOLD",
    "F0_MAX_HZ",
    "F0_MIN_HZ",
    "F0_STEP_HZ",
    "HARMONIC_WEIGHT_EXPONENT",
    "HOP_LENGTH",
    "N_FFT",
    "DetectionResult",
    "StftResult",
    "compute_stft",
    "detect",
    "detect_chunk",
    "detect_telephony_candidates",
    "detect_wideband_candidates",
    "score_telephony_comb",
]
