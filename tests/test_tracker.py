"""Tests for Viterbi-style Doppler curve tracking."""

from __future__ import annotations

import numpy as np
import pytest

from skytrace.dsp.detector import DetectionResult
from skytrace.dsp.tracker import (
    estimate_rest_frequency,
    extract_doppler_curve,
    track_curve,
)
from skytrace.models import DopplerCurve


def _make_detections() -> DetectionResult:
    times = np.array([0.0, 0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    true_freqs = np.array([119.0, 120.0, 121.0, 120.0, 119.0], dtype=np.float64)
    outlier = 250.0
    candidate_freqs = np.column_stack([true_freqs, np.full_like(true_freqs, outlier)])
    candidate_scores = np.column_stack(
        [
            np.full(5, 0.80),
            np.array([0.10, 0.10, 0.99, 0.10, 0.10]),
        ]
    )
    return DetectionResult(
        times_s=times,
        candidate_freqs_hz=candidate_freqs,
        candidate_scores=candidate_scores,
        mode="telephony",
        gate_mask=np.ones(5, dtype=bool),
        frame_confidence=np.ones(5, dtype=np.float64),
    )


def test_tracker_rejects_one_frame_outlier_and_returns_smooth_curve() -> None:
    detections = _make_detections()

    curve = track_curve(detections, rest_frequency_hz=120.0)

    assert isinstance(curve, DopplerCurve)
    assert curve.mode == "telephony"
    assert curve.times_s == pytest.approx(detections.times_s)
    # The isolated, higher-scoring outlier at 250 Hz must be rejected.
    assert np.allclose(curve.freqs_hz, [119.0, 120.0, 121.0, 120.0, 119.0])
    assert np.allclose(curve.relative_shift, curve.freqs_hz / 120.0 - 1.0)
    assert 0.0 <= curve.confidence <= 1.0
    assert curve.relative_shift[2] > 0.0
    assert curve.relative_shift[-1] < 0.0


def test_tracker_estimates_rest_frequency_and_alias_matches() -> None:
    detections = _make_detections()
    curve = extract_doppler_curve(detections)

    rest = estimate_rest_frequency(curve.freqs_hz)
    assert rest == pytest.approx(1.0 / np.mean(1.0 / curve.freqs_hz))
    assert np.allclose(curve.relative_shift, curve.freqs_hz / rest - 1.0)


def test_tracker_raises_when_no_candidates_are_valid() -> None:
    detections = DetectionResult(
        times_s=np.array([0.0, 0.1]),
        candidate_freqs_hz=np.full((2, 2), np.nan),
        candidate_scores=np.full((2, 2), np.nan),
        mode="telephony",
    )
    with pytest.raises(ValueError):
        track_curve(detections)
