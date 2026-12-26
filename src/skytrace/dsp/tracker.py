"""Viterbi-style Doppler curve extraction from spectral candidates."""

from __future__ import annotations

import numpy as np

from skytrace.dsp.detector import DetectionResult
from skytrace.models import DopplerCurve

DEFAULT_JUMP_PENALTY = 0.002


def estimate_rest_frequency(freqs_hz: np.ndarray) -> float:
    """Estimate the emitter rest frequency from an observed Doppler curve.

    For a constant-frequency emitter ``f_obs = f_rest * c / (c - v_r)``.  Over
    a symmetric flyover the reciprocal of the observed frequencies averages to
    ``1 / f_rest``, so the harmonic mean is a robust estimate of the rest
    frequency without requiring knowledge of the aircraft geometry.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    if freqs.size == 0 or np.any(freqs <= 0):
        raise ValueError("freqs_hz must be non-empty and strictly positive")
    return float(1.0 / np.mean(1.0 / freqs))


def _fill_empty_frames(
    freqs: np.ndarray,
    scores: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure every frame has at least one finite candidate."""
    freqs = freqs.copy()
    scores = scores.copy()
    valid = valid.copy()
    num_frames = freqs.shape[0]
    last_valid_freqs: np.ndarray | None = None
    for t in range(num_frames):
        if valid[t].any():
            last_valid_freqs = freqs[t, valid[t]]
        elif last_valid_freqs is not None:
            count = min(last_valid_freqs.shape[0], freqs.shape[1])
            freqs[t, :count] = last_valid_freqs[:count]
            scores[t, :count] = 0.0
            valid[t, :count] = True
    # If the leading frames were empty, backfill from the first valid frame.
    first_valid_index = next((t for t in range(num_frames) if valid[t].any()), None)
    if first_valid_index is None:
        raise ValueError("no valid candidate detections to track")
    if first_valid_index > 0:
        seed = freqs[first_valid_index, valid[first_valid_index]]
        count = min(seed.shape[0], freqs.shape[1])
        for t in range(first_valid_index):
            freqs[t, :count] = seed[:count]
            scores[t, :count] = 0.0
            valid[t, :count] = True
    return freqs, scores, valid


def track_curve(
    detections: DetectionResult,
    *,
    rest_frequency_hz: float | None = None,
    jump_penalty: float = DEFAULT_JUMP_PENALTY,
) -> DopplerCurve:
    """Extract the smoothest candidate path with dynamic programming.

    The objective maximises the sum of per-frame candidate scores minus a
    quadratic jump penalty ``jump_penalty * (f_t - f_{t-1})^2``.  The resulting
    trajectory is converted to a :class:`DopplerCurve` whose
    ``relative_shift`` is ``f_observed / f_rest - 1``.
    """
    if not isinstance(detections, DetectionResult):
        raise TypeError("track_curve expects a DetectionResult")
    if jump_penalty < 0.0:
        raise ValueError("jump_penalty must be non-negative")

    times = np.asarray(detections.times_s, dtype=np.float64)
    freqs = np.asarray(detections.candidate_freqs_hz, dtype=np.float64)
    scores = np.asarray(detections.candidate_scores, dtype=np.float64)
    if freqs.ndim != 2 or scores.shape != freqs.shape:
        raise ValueError("candidate arrays must be 2-D with matching shape")
    if freqs.shape[0] != times.shape[0]:
        raise ValueError("candidate arrays must match times length")
    if times.shape[0] < 2:
        raise ValueError("at least two frames are required to track a curve")

    valid = np.isfinite(freqs) & np.isfinite(scores) & (freqs > 0.0)
    freqs, scores, valid = _fill_empty_frames(freqs, scores, valid)

    num_frames, num_candidates = freqs.shape
    dp = np.full((num_frames, num_candidates), -np.inf, dtype=np.float64)
    back = np.full((num_frames, num_candidates), -1, dtype=np.int64)

    dp[0, valid[0]] = scores[0, valid[0]]
    back[0, valid[0]] = np.flatnonzero(valid[0])

    for t in range(1, num_frames):
        prev_valid = valid[t - 1] & np.isfinite(dp[t - 1])
        curr_valid = valid[t]
        if not prev_valid.any() or not curr_valid.any():
            continue
        prev_idx = np.flatnonzero(prev_valid)
        curr_idx = np.flatnonzero(curr_valid)
        prev_freqs = freqs[t - 1, prev_idx]
        curr_freqs = freqs[t, curr_idx]
        delta = curr_freqs[:, None] - prev_freqs[None, :]
        transition = dp[t - 1, prev_idx][None, :] - jump_penalty * delta**2
        best_local = np.argmax(transition, axis=1)
        best_value = transition[np.arange(curr_idx.shape[0]), best_local]
        dp[t, curr_idx] = scores[t, curr_idx] + best_value
        back[t, curr_idx] = prev_idx[best_local]

    final_valid = np.isfinite(dp[-1])
    if not final_valid.any():
        raise ValueError("failed to find a valid tracking path")
    chosen = np.empty(num_frames, dtype=np.int64)
    chosen[-1] = int(np.argmax(dp[-1]))
    for t in range(num_frames - 1, 0, -1):
        chosen[t - 1] = back[t, chosen[t]]

    tracked_freqs = freqs[np.arange(num_frames), chosen]
    tracked_scores = np.clip(scores[np.arange(num_frames), chosen], 0.0, 1.0)

    if rest_frequency_hz is None:
        rest = estimate_rest_frequency(tracked_freqs)
    else:
        rest = float(rest_frequency_hz)
        if rest <= 0.0:
            raise ValueError("rest_frequency_hz must be positive")
    relative_shift = tracked_freqs / rest - 1.0

    confidence = float(np.mean(tracked_scores))
    if detections.gate_mask is not None and detections.gate_mask.size:
        confidence *= float(np.mean(detections.gate_mask))
    confidence = float(np.clip(confidence, 0.0, 1.0))

    return DopplerCurve(
        times_s=times,
        freqs_hz=tracked_freqs,
        relative_shift=relative_shift,
        confidence=confidence,
        mode=detections.mode,
    )


extract_curve = track_curve
extract_doppler_curve = track_curve

__all__ = [
    "DEFAULT_JUMP_PENALTY",
    "estimate_rest_frequency",
    "extract_curve",
    "extract_doppler_curve",
    "track_curve",
]
