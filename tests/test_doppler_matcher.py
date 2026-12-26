"""Tests for Doppler curve matching against ADS-B tracks."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from mock_provider import MockProvider
from skytrace.adsb import AircraftState, AircraftTrack, BoundingBox
from skytrace.matcher import (
    SPEED_OF_SOUND_MPS,
    predicted_doppler_ratio,
    rank_candidates,
)
from skytrace.models import DopplerCurve

REFERENCE_TIME = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
RECEIVER_LAT = 37.7749
RECEIVER_LON = -122.4194
EARTH_RADIUS_M = 6_371_008.8
DURATION_S = 10.0
REST_FREQUENCY_HZ = 120.0


def _offset_latlon(east_m: np.ndarray, north_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat = RECEIVER_LAT + np.degrees(north_m / EARTH_RADIUS_M)
    lon = RECEIVER_LON + np.degrees(
        east_m / (EARTH_RADIUS_M * math.cos(math.radians(RECEIVER_LAT)))
    )
    return lat, lon


def _flyover_track(
    icao24: str,
    callsign: str,
    *,
    speed_mps: float,
    heading_deg: float,
    cpa_time_s: float,
    cpa_east_m: float,
    cpa_north_m: float,
    altitude_m: float,
    times_s: np.ndarray,
) -> tuple[AircraftTrack, np.ndarray]:
    """Build a straight-line track and its analytic radial velocity curve."""
    heading = math.radians(heading_deg)
    east = cpa_east_m + speed_mps * math.sin(heading) * (times_s - cpa_time_s)
    north = cpa_north_m + speed_mps * math.cos(heading) * (times_s - cpa_time_s)
    up = np.full_like(times_s, altitude_m)

    lat, lon = _offset_latlon(east, north)
    states = tuple(
        AircraftState(
            icao24=icao24,
            timestamp_utc=REFERENCE_TIME + timedelta(seconds=float(t)),
            latitude_deg=float(lat[i]),
            longitude_deg=float(lon[i]),
            altitude_m=altitude_m,
            ground_speed_mps=speed_mps,
            track_deg=heading_deg,
            vertical_rate_mps=0.0,
            callsign=callsign,
            source="mock",
        )
        for i, t in enumerate(times_s)
    )
    track = AircraftTrack(icao24=icao24, states=states, callsign=callsign, source="mock")

    ranges = np.sqrt(east**2 + north**2 + up**2)
    v_east = speed_mps * math.sin(heading)
    v_north = speed_mps * math.cos(heading)
    radial_velocity = (v_east * east + v_north * north) / ranges
    return track, radial_velocity


def _make_true_curve(times_s: np.ndarray) -> tuple[DopplerCurve, AircraftTrack]:
    true_track, radial_velocity = _flyover_track(
        "abc001",
        "SKY1",
        speed_mps=80.0,
        heading_deg=90.0,
        cpa_time_s=5.0,
        cpa_east_m=0.0,
        cpa_north_m=300.0,
        altitude_m=500.0,
        times_s=times_s,
    )
    ratio = predicted_doppler_ratio(radial_velocity)
    freqs = REST_FREQUENCY_HZ * ratio
    curve = DopplerCurve(
        times_s=times_s,
        freqs_hz=freqs,
        relative_shift=ratio - 1.0,
        confidence=0.9,
        mode="wideband",
    )
    return curve, true_track


def _make_decoys(times_s: np.ndarray) -> list[AircraftTrack]:
    # Receding flyover with CPA at the start of the clip has a monotonic
    # Doppler curve rather than the observed approach/recede S-curve.
    decoy_receding, _ = _flyover_track(
        "abc002",
        "DECOY1",
        speed_mps=80.0,
        heading_deg=270.0,
        cpa_time_s=0.0,
        cpa_east_m=0.0,
        cpa_north_m=300.0,
        altitude_m=500.0,
        times_s=times_s,
    )
    # Faster, higher aircraft with an early CPA has a very different curve.
    decoy_fast, _ = _flyover_track(
        "abc003",
        "DECOY2",
        speed_mps=120.0,
        heading_deg=90.0,
        cpa_time_s=1.0,
        cpa_east_m=0.0,
        cpa_north_m=1200.0,
        altitude_m=900.0,
        times_s=times_s,
    )
    return [decoy_receding, decoy_fast]


def test_predicted_doppler_ratio_formula_and_validation() -> None:
    v_r = np.array([-50.0, 0.0, 50.0])
    ratios = predicted_doppler_ratio(v_r, speed_of_sound_mps=SPEED_OF_SOUND_MPS)
    assert np.allclose(ratios, SPEED_OF_SOUND_MPS / (SPEED_OF_SOUND_MPS + v_r))
    assert ratios[0] > 1.0
    assert ratios[1] == pytest.approx(1.0)
    assert ratios[2] < 1.0

    with pytest.raises(ValueError):
        predicted_doppler_ratio(np.array([-SPEED_OF_SOUND_MPS]))


def test_mock_provider_three_candidates_true_match_ranks_first() -> None:
    times_s = np.linspace(0.0, DURATION_S, 41)
    curve, true_track = _make_true_curve(times_s)
    decoys = _make_decoys(times_s)

    provider = MockProvider(tracks=[true_track, *decoys])
    box = BoundingBox(south=37.0, west=-123.0, north=38.0, east=-122.0)
    candidates = provider.fetch_tracks(
        box,
        start_time=REFERENCE_TIME,
        end_time=REFERENCE_TIME + timedelta(seconds=DURATION_S),
    )
    assert len(candidates) == 3

    results = rank_candidates(
        curve,
        candidates,
        receiver_latitude_deg=RECEIVER_LAT,
        receiver_longitude_deg=RECEIVER_LON,
        receiver_altitude_m=0.0,
        reference_time_utc=REFERENCE_TIME,
    )

    assert len(results) == 3
    assert results[0].icao24 == "abc001"
    assert results[0].callsign == "SKY1"
    assert results[0].score == pytest.approx(1.0, abs=2e-3)
    assert results[0].score > results[1].score > results[2].score
    assert results[0].probability > results[1].probability
    assert sum(result.probability for result in results) == pytest.approx(1.0)
    assert all(0.0 <= result.probability <= 1.0 for result in results)
    assert all(0.0 <= result.score <= 1.0 for result in results)

    # Predicted ratio and radial velocity use the documented c / (c + v_r).
    best = results[0]
    assert np.allclose(
        best.predicted_ratio,
        SPEED_OF_SOUND_MPS / (SPEED_OF_SOUND_MPS + best.predicted_radial_velocity_mps),
    )
    assert np.allclose(best.predicted_relative_shift, curve.relative_shift, atol=2e-3)
    # Approaching before CPA (negative radial velocity) => ratio > 1.
    assert best.predicted_radial_velocity_mps[0] < 0.0
    assert best.predicted_radial_velocity_mps[-1] > 0.0
    assert best.predicted_ratio[0] > 1.0
    assert best.predicted_ratio[-1] < 1.0


def test_single_state_candidate_and_relative_time_alignment() -> None:
    times_s = np.linspace(0.0, DURATION_S, 21)
    curve, true_track = _make_true_curve(times_s)
    # A single state with velocity/heading should still produce a trajectory.
    state = true_track.states[0]
    provider = MockProvider(tracks=[AircraftTrack(icao24="abc001", states=(state,))])
    candidates = provider.fetch_tracks(
        BoundingBox(south=37.0, west=-123.0, north=38.0, east=-122.0)
    )
    results = rank_candidates(
        curve,
        candidates,
        receiver_latitude_deg=RECEIVER_LAT,
        receiver_longitude_deg=RECEIVER_LON,
        receiver_altitude_m=0.0,
    )
    assert len(results) == 1
    assert results[0].icao24 == "abc001"
    assert results[0].probability == pytest.approx(1.0)
    assert results[0].score > 0.99
