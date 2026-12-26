"""Shared analysis, geometry, and candidate-row helpers for CLI and streams."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from skytrace.adsb import BoundingBox
from skytrace.matcher import MatchResult
from skytrace.matcher.doppler_matcher import _geodetic_to_ecef, _track_geometry
from skytrace.models import DopplerCurve

DEFAULT_RECEIVER_LATITUDE_DEG = 37.7749
DEFAULT_RECEIVER_LONGITUDE_DEG = -122.4194
EARTH_RADIUS_M = 6_371_008.8
MAX_CANDIDATE_ROWS = 10


def closest_approach_metrics(
    result: MatchResult,
    curve: DopplerCurve,
    *,
    reference_time_utc: datetime,
    receiver_latitude_deg: float,
    receiver_longitude_deg: float,
    receiver_altitude_m: float = 0.0,
) -> dict[str, Any]:
    """Estimate horizontal distance and TCA offset for a matched track."""
    times = np.asarray(curve.times_s, dtype=np.float64)
    t_start = float(times[0])
    t_end = float(times[-1])
    num_samples = max(201, int(math.ceil(max(t_end - t_start, 0.0) * 100.0)) + 1)
    dense_times = np.linspace(t_start, t_end, num_samples)
    query_unix = reference_time_utc.timestamp() + dense_times
    positions, _velocities = _track_geometry(result.track, query_unix)
    receiver_ecef = _geodetic_to_ecef(
        receiver_latitude_deg,
        receiver_longitude_deg,
        receiver_altitude_m,
    )
    deltas = positions - receiver_ecef[None, :]
    slant_ranges = np.linalg.norm(deltas, axis=1)
    best_index = int(np.argmin(slant_ranges))

    tca_offset_s = float(dense_times[best_index])
    if 0 < best_index < num_samples - 1:
        left = float(slant_ranges[best_index - 1])
        centre = float(slant_ranges[best_index])
        right = float(slant_ranges[best_index + 1])
        denominator = left - 2.0 * centre + right
        if abs(denominator) > 1e-12:
            fraction = 0.5 * (left - right) / denominator
            if abs(fraction) <= 1.0:
                step = float(dense_times[1] - dense_times[0])
                tca_offset_s = float(dense_times[best_index] + fraction * step)

    delta_at_tca = np.array(
        [np.interp(tca_offset_s, dense_times, deltas[:, axis]) for axis in range(3)],
        dtype=np.float64,
    )
    lat = math.radians(receiver_latitude_deg)
    lon = math.radians(receiver_longitude_deg)
    up = np.array(
        [
            math.cos(lat) * math.cos(lon),
            math.cos(lat) * math.sin(lon),
            math.sin(lat),
        ],
        dtype=np.float64,
    )
    slant_m = float(np.linalg.norm(delta_at_tca))
    vertical_m = float(np.dot(delta_at_tca, up))
    horizontal_m = math.sqrt(max(slant_m**2 - vertical_m**2, 0.0))

    tca_time = reference_time_utc + timedelta(seconds=tca_offset_s)
    nearest_state = min(
        result.track.states,
        key=lambda state: abs((state.timestamp_utc - tca_time).total_seconds()),
    )
    return {
        "distance_km": horizontal_m / 1000.0,
        "tca_offset_s": tca_offset_s,
        "slant_range_km": slant_m / 1000.0,
        "latitude_deg": nearest_state.latitude_deg,
        "longitude_deg": nearest_state.longitude_deg,
        "altitude_m": nearest_state.altitude_m,
    }


def build_candidate_rows(
    results: list[MatchResult],
    curve: DopplerCurve,
    *,
    reference_time_utc: datetime,
    receiver_latitude_deg: float,
    receiver_longitude_deg: float,
    max_rows: int = MAX_CANDIDATE_ROWS,
) -> list[dict[str, Any]]:
    """Convert matcher results into JSON/table-friendly candidate rows."""
    rows: list[dict[str, Any]] = []
    for rank, result in enumerate(results[:max_rows], start=1):
        metrics = closest_approach_metrics(
            result,
            curve,
            reference_time_utc=reference_time_utc,
            receiver_latitude_deg=receiver_latitude_deg,
            receiver_longitude_deg=receiver_longitude_deg,
        )
        rows.append(
            {
                "rank": rank,
                "icao24": result.icao24,
                "callsign": result.callsign,
                "score": float(result.score),
                "probability": float(result.probability),
                "correlation": float(result.correlation),
                "rmse": float(result.rmse),
                **metrics,
            }
        )
    return rows


def bbox_for_receiver(
    receiver_latitude_deg: float,
    receiver_longitude_deg: float,
    radius_km: float,
) -> BoundingBox:
    """Build the search bounding box around a receiver location."""
    return BoundingBox.from_center(
        receiver_latitude_deg,
        receiver_longitude_deg,
        radius_km,
    )


__all__ = [
    "DEFAULT_RECEIVER_LATITUDE_DEG",
    "DEFAULT_RECEIVER_LONGITUDE_DEG",
    "EARTH_RADIUS_M",
    "MAX_CANDIDATE_ROWS",
    "bbox_for_receiver",
    "build_candidate_rows",
    "closest_approach_metrics",
]
