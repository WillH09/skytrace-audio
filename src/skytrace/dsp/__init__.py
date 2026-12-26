"""In-memory DSP stage: preprocessing, spectral detection, and curve tracking."""

from __future__ import annotations

from skytrace.dsp.detector import (
    DetectionResult,
    StftResult,
    compute_stft,
    detect,
    detect_chunk,
    detect_telephony_candidates,
    detect_wideband_candidates,
    score_telephony_comb,
)
from skytrace.dsp.preprocess import preprocess, preprocess_chunk
from skytrace.dsp.tracker import (
    estimate_rest_frequency,
    extract_curve,
    extract_doppler_curve,
    track_curve,
)
from skytrace.models import AudioChunk, DopplerCurve


def process_chunk(
    chunk: AudioChunk,
    *,
    rest_frequency_hz: float | None = None,
) -> DopplerCurve:
    """Run preprocess -> detect -> track on an in-memory audio chunk."""
    processed = preprocess_chunk(chunk)
    detections = detect_chunk(processed)
    return track_curve(detections, rest_frequency_hz=rest_frequency_hz)


analyze_chunk = process_chunk

__all__ = [
    "DetectionResult",
    "StftResult",
    "analyze_chunk",
    "compute_stft",
    "detect",
    "detect_chunk",
    "detect_telephony_candidates",
    "detect_wideband_candidates",
    "estimate_rest_frequency",
    "extract_curve",
    "extract_doppler_curve",
    "preprocess",
    "preprocess_chunk",
    "process_chunk",
    "score_telephony_comb",
    "track_curve",
]
