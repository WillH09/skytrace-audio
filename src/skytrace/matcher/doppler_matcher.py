"""Match observed Doppler curves against ADS-B aircraft trajectories.

Radial velocity is defined as positive when the aircraft is receding from the
receiver (slant range increasing).  For a stationary receiver and source the
observed Doppler ratio is therefore::

    f_observed / f_rest = c / (c + v_r(t))

with ``c = 343 m/s``.  Observed ``DopplerCurve.relative_shift`` is
``f_observed / f_rest - 1``, so the predicted relative shift is
``c / (c + v_r(t)) - 1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Sequence

import numpy as np

from skytrace.adsb.client import AircraftState, AircraftTrack
from skytrace.models import DopplerCurve

SPEED_OF_SOUND_MPS = 343.0
DEFAULT_CORRELATION_WEIGHT = 0.5
DEFAULT_RMSE_WEIGHT = 0.5
DEFAULT_PROBABILITY_TEMPERATURE = 0.1
DEFAULT_MIN_RMSE_SCALE = 0.01

WGS84_SEMI_MAJOR_AXIS_M = 6_378_137.0
WGS84_ECCENTRICITY_SQUARED = 6.69437999014e-3

CandidateLike = AircraftTrack | AircraftState | Sequence[AircraftState]


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    return value.astimezone(timezone.utc)


def _geodetic_to_ecef(
    latitude_deg: float | np.ndarray,
    longitude_deg: float | np.ndarray,
    altitude_m: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Convert WGS-84 geodetic coordinates (degrees, metres) to ECEF metres."""
    lat = np.radians(np.asarray(latitude_deg, dtype=np.float64))
    lon = np.radians(np.asarray(longitude_deg, dtype=np.float64))
    alt = np.asarray(altitude_m, dtype=np.float64)

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    prime_vertical = WGS84_SEMI_MAJOR_AXIS_M / np.sqrt(
        1.0 - WGS84_ECCENTRICITY_SQUARED * sin_lat**2
    )
    x = (prime_vertical + alt) * cos_lat * cos_lon
    y = (prime_vertical + alt) * cos_lat * sin_lon
    z = (
        prime_vertical * (1.0 - WGS84_ECCENTRICITY_SQUARED) + alt
    ) * sin_lat
    return np.stack((x, y, z), axis=-1)


def _enu_velocity_to_ecef(
    latitude_deg: float,
    longitude_deg: float,
    east_mps: float,
    north_mps: float,
    up_mps: float,
) -> np.ndarray:
    """Rotate a local east/north/up velocity into ECEF."""
    lat = math.radians(latitude_deg)
    lon = math.radians(longitude_deg)
    east = np.array([-math.sin(lon), math.cos(lon), 0.0], dtype=np.float64)
    north = np.array(
        [
            -math.sin(lat) * math.cos(lon),
            -math.sin(lat) * math.sin(lon),
            math.cos(lat),
        ],
        dtype=np.float64,
    )
    up = np.array(
        [
            math.cos(lat) * math.cos(lon),
            math.cos(lat) * math.sin(lon),
            math.sin(lat),
        ],
        dtype=np.float64,
    )
    return east_mps * east + north_mps * north + up_mps * up


def _state_velocity_ecef(state: AircraftState) -> np.ndarray | None:
    """Return the state's ECEF velocity vector, or ``None`` if unavailable."""
    if (
        state.ground_speed_mps is None
        or state.track_deg is None
        or state.latitude_deg is None
        or state.longitude_deg is None
    ):
        return None
    heading = math.radians(state.track_deg)
    east = state.ground_speed_mps * math.sin(heading)
    north = state.ground_speed_mps * math.cos(heading)
    up = state.vertical_rate_mps if state.vertical_rate_mps is not None else 0.0
    return _enu_velocity_to_ecef(
        state.latitude_deg,
        state.longitude_deg,
        east,
        north,
        up,
    )


def _coerce_track(candidate: CandidateLike) -> AircraftTrack:
    if isinstance(candidate, AircraftTrack):
        return candidate
    if isinstance(candidate, AircraftState):
        return AircraftTrack(icao24=candidate.icao24, states=(candidate,))
    if isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
        states = tuple(candidate)
        if not states or not all(isinstance(state, AircraftState) for state in states):
            raise TypeError(
                "candidate sequences must be non-empty sequences of AircraftState"
            )
        icaos = {state.icao24 for state in states}
        if len(icaos) != 1:
            raise ValueError("all states in a candidate sequence must share one icao24")
        return AircraftTrack(icao24=next(iter(icaos)), states=states)
    raise TypeError(
        "candidates must be AircraftTrack, AircraftState, or sequences of AircraftState"
    )


def _interp_linear_extrapolate(
    query_times: np.ndarray,
    known_times: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate each column, extrapolating with endpoint slopes."""
    tq = np.asarray(query_times, dtype=np.float64)
    tk = np.asarray(known_times, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
        squeeze = True
    else:
        squeeze = False

    if tk.size == 1:
        out = np.repeat(v, tq.size, axis=0)
    else:
        out = np.empty((tq.size, v.shape[1]), dtype=np.float64)
        left = tq < tk[0]
        right = tq > tk[-1]
        for col in range(v.shape[1]):
            column = np.interp(tq, tk, v[:, col])
            if np.any(left):
                slope_left = (v[1, col] - v[0, col]) / (tk[1] - tk[0])
                column[left] = v[0, col] + slope_left * (tq[left] - tk[0])
            if np.any(right):
                slope_right = (v[-1, col] - v[-2, col]) / (tk[-1] - tk[-2])
                column[right] = v[-1, col] + slope_right * (tq[right] - tk[-1])
            out[:, col] = column

    return out[:, 0] if squeeze else out


def _dedupe_states(states: Iterable[AircraftState]) -> list[AircraftState]:
    """Return positioned states sorted by time, keeping the last per timestamp."""
    ordered = sorted(states, key=lambda state: state.timestamp_utc)
    deduped: list[AircraftState] = []
    for state in ordered:
        if not state.has_position:
            continue
        if deduped and deduped[-1].timestamp_utc == state.timestamp_utc:
            deduped[-1] = state
        else:
            deduped.append(state)
    return deduped


def _track_geometry(
    track: AircraftTrack,
    query_times_unix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate aircraft ECEF positions and velocities at query times."""
    states = _dedupe_states(track.states)
    if not states:
        raise ValueError(f"track {track.icao24} has no positioned states")

    t_state = np.array(
        [state.timestamp_utc.timestamp() for state in states],
        dtype=np.float64,
    )
    lat = np.array([state.latitude_deg for state in states], dtype=np.float64)
    lon = np.array([state.longitude_deg for state in states], dtype=np.float64)
    alt = np.array(
        [state.altitude_m if state.altitude_m is not None else 0.0 for state in states],
        dtype=np.float64,
    )
    p_state = _geodetic_to_ecef(lat, lon, alt)

    if len(states) == 1:
        velocity = _state_velocity_ecef(states[0])
        if velocity is None:
            velocity = np.zeros(3, dtype=np.float64)
        dt = np.asarray(query_times_unix, dtype=np.float64) - t_state[0]
        p_query = p_state[0][None, :] + dt[:, None] * velocity[None, :]
        v_query = np.broadcast_to(velocity, p_query.shape).copy()
        return p_query, v_query

    v_state = np.full((len(states), 3), np.nan, dtype=np.float64)
    for index, state in enumerate(states):
        velocity = _state_velocity_ecef(state)
        if velocity is not None:
            v_state[index] = velocity

    missing = ~np.isfinite(v_state).all(axis=1)
    if np.any(missing):
        gradients = np.gradient(p_state, t_state, axis=0)
        v_state[missing] = gradients[missing]

    p_query = _interp_linear_extrapolate(query_times_unix, t_state, p_state)
    v_query = _interp_linear_extrapolate(query_times_unix, t_state, v_state)
    return p_query, v_query


def _absolute_query_times(
    times_s: np.ndarray,
    reference_time_utc: datetime | None,
    track: AircraftTrack,
) -> np.ndarray:
    times = np.asarray(times_s, dtype=np.float64)
    if reference_time_utc is not None:
        reference = _require_utc(reference_time_utc)
        return reference.timestamp() + times
    # Without an absolute reference, align the curve's first sample with the
    # start of each candidate track.
    return track.start_time.timestamp() + (times - times[0])


def predicted_radial_velocity(
    candidate: CandidateLike,
    times_s: np.ndarray | Sequence[float],
    *,
    receiver_latitude_deg: float,
    receiver_longitude_deg: float,
    receiver_altitude_m: float = 0.0,
    reference_time_utc: datetime | None = None,
) -> np.ndarray:
    """Predict radial velocity ``v_r(t)`` in m/s (positive while receding)."""
    track = _coerce_track(candidate)
    times = np.asarray(times_s, dtype=np.float64)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times_s must be a non-empty 1-D array")
    if not np.all(np.isfinite(times)):
        raise ValueError("times_s must contain only finite values")

    receiver_lat = float(receiver_latitude_deg)
    receiver_lon = float(receiver_longitude_deg)
    receiver_alt = float(receiver_altitude_m)
    if not math.isfinite(receiver_lat) or not -90.0 <= receiver_lat <= 90.0:
        raise ValueError("receiver_latitude_deg must be within [-90, 90]")
    if not math.isfinite(receiver_lon) or not -180.0 <= receiver_lon <= 180.0:
        raise ValueError("receiver_longitude_deg must be within [-180, 180]")
    if not math.isfinite(receiver_alt):
        raise ValueError("receiver_altitude_m must be finite")

    query_times = _absolute_query_times(times, reference_time_utc, track)
    positions, velocities = _track_geometry(track, query_times)
    receiver_position = _geodetic_to_ecef(receiver_lat, receiver_lon, receiver_alt)
    los = positions - receiver_position[None, :]
    ranges = np.linalg.norm(los, axis=1)
    safe_ranges = np.maximum(ranges, 1e-9)
    unit_los = los / safe_ranges[:, None]
    # A coincident receiver/aircraft has no defined line of sight; treat its
    # radial component as zero.
    unit_los[ranges <= 1e-9] = 0.0
    return np.sum(velocities * unit_los, axis=1)


def predicted_doppler_ratio(
    radial_velocity_mps: np.ndarray | Sequence[float] | float,
    *,
    speed_of_sound_mps: float = SPEED_OF_SOUND_MPS,
) -> np.ndarray:
    """Return expected Doppler ratio ``c / (c + v_r)`` for radial velocities."""
    c = float(speed_of_sound_mps)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError("speed_of_sound_mps must be finite and positive")
    v_r = np.asarray(radial_velocity_mps, dtype=np.float64)
    if not np.all(np.isfinite(v_r)):
        raise ValueError("radial velocities must be finite")
    denominator = c + v_r
    if np.any(denominator <= 0.0):
        raise ValueError("radial velocity approaches or exceeds the speed of sound")
    return c / denominator


def _normalised_correlation(observed: np.ndarray, predicted: np.ndarray) -> float:
    """Pearson correlation of two curves, or a sensible constant-curve value."""
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    if obs.shape != pred.shape:
        raise ValueError("observed and predicted curves must have the same shape")
    if obs.size < 2:
        return 0.0
    obs_std = float(np.std(obs))
    pred_std = float(np.std(pred))
    if obs_std <= 1e-12 and pred_std <= 1e-12:
        return 1.0 if np.allclose(obs, pred, atol=1e-9) else 0.0
    if obs_std <= 1e-12 or pred_std <= 1e-12:
        return 0.0
    obs_centered = obs - float(np.mean(obs))
    pred_centered = pred - float(np.mean(pred))
    correlation = float(
        np.sum(obs_centered * pred_centered)
        / (math.sqrt(float(np.sum(obs_centered**2)) * float(np.sum(pred_centered**2))))
    )
    return float(np.clip(correlation, -1.0, 1.0))


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Scored and ranked association between a curve and an aircraft."""

    icao24: str
    callsign: str | None
    score: float
    probability: float
    correlation: float
    rmse: float
    predicted_radial_velocity_mps: np.ndarray
    predicted_ratio: np.ndarray
    predicted_relative_shift: np.ndarray
    track: AircraftTrack


def _score_curves(
    observed_shift: np.ndarray,
    predicted_shift: np.ndarray,
    *,
    correlation_weight: float,
    rmse_weight: float,
    rmse_scale: float | None,
) -> tuple[float, float, float]:
    correlation = _normalised_correlation(observed_shift, predicted_shift)
    correlation_score = max(0.0, correlation)
    rmse = float(np.sqrt(np.mean((observed_shift - predicted_shift) ** 2)))
    if rmse_scale is None:
        scale = max(float(np.std(observed_shift)), DEFAULT_MIN_RMSE_SCALE)
    else:
        scale = float(rmse_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("rmse_scale must be finite and positive")
    rmse_score = float(math.exp(-((rmse / scale) ** 2)))
    total_weight = correlation_weight + rmse_weight
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError("correlation_weight + rmse_weight must be positive")
    score = (
        correlation_weight * correlation_score + rmse_weight * rmse_score
    ) / total_weight
    return float(np.clip(score, 0.0, 1.0)), correlation, rmse


def rank_candidates(
    curve: DopplerCurve,
    candidates: Iterable[CandidateLike],
    *,
    receiver_latitude_deg: float,
    receiver_longitude_deg: float,
    receiver_altitude_m: float = 0.0,
    reference_time_utc: datetime | None = None,
    speed_of_sound_mps: float = SPEED_OF_SOUND_MPS,
    correlation_weight: float = DEFAULT_CORRELATION_WEIGHT,
    rmse_weight: float = DEFAULT_RMSE_WEIGHT,
    rmse_scale: float | None = None,
    probability_temperature: float = DEFAULT_PROBABILITY_TEMPERATURE,
) -> list[MatchResult]:
    """Score candidates against a curve and return them ranked best-first.

    The score combines normalized curve correlation and RMSE of the predicted
    relative Doppler shift.  Scores are converted to probabilities with a
    temperature-scaled softmax so the returned probabilities sum to 1.0.
    """
    if not isinstance(curve, DopplerCurve):
        raise TypeError("curve must be a DopplerCurve")
    if correlation_weight < 0.0 or rmse_weight < 0.0:
        raise ValueError("correlation and RMSE weights must be non-negative")
    if correlation_weight + rmse_weight <= 0.0:
        raise ValueError("at least one score weight must be positive")
    if not math.isfinite(probability_temperature) or probability_temperature <= 0.0:
        raise ValueError("probability_temperature must be finite and positive")

    tracks = [_coerce_track(candidate) for candidate in candidates]
    if not tracks:
        return []

    observed_shift = np.asarray(curve.relative_shift, dtype=np.float64)
    provisional: list[tuple[int, MatchResult]] = []
    for index, track in enumerate(tracks):
        radial_velocity = predicted_radial_velocity(
            track,
            curve.times_s,
            receiver_latitude_deg=receiver_latitude_deg,
            receiver_longitude_deg=receiver_longitude_deg,
            receiver_altitude_m=receiver_altitude_m,
            reference_time_utc=reference_time_utc,
        )
        ratio = predicted_doppler_ratio(
            radial_velocity,
            speed_of_sound_mps=speed_of_sound_mps,
        )
        predicted_shift = ratio - 1.0
        score, correlation, rmse = _score_curves(
            observed_shift,
            predicted_shift,
            correlation_weight=correlation_weight,
            rmse_weight=rmse_weight,
            rmse_scale=rmse_scale,
        )
        provisional.append(
            (
                index,
                MatchResult(
                    icao24=track.icao24,
                    callsign=track.callsign,
                    score=score,
                    probability=0.0,
                    correlation=correlation,
                    rmse=rmse,
                    predicted_radial_velocity_mps=radial_velocity,
                    predicted_ratio=ratio,
                    predicted_relative_shift=predicted_shift,
                    track=track,
                ),
            )
        )

    scores = np.array([result.score for _, result in provisional], dtype=np.float64)
    logits = scores / float(probability_temperature)
    logits -= float(np.max(logits))
    weights = np.exp(logits)
    probabilities = weights / float(np.sum(weights))
    # Renormalise after the final division so float rounding cannot drift.
    probabilities = probabilities / float(np.sum(probabilities))

    ranked: list[MatchResult] = []
    for (index, result), probability in zip(provisional, probabilities):
        ranked.append(
            MatchResult(
                icao24=result.icao24,
                callsign=result.callsign,
                score=result.score,
                probability=float(probability),
                correlation=result.correlation,
                rmse=result.rmse,
                predicted_radial_velocity_mps=result.predicted_radial_velocity_mps,
                predicted_ratio=result.predicted_ratio,
                predicted_relative_shift=result.predicted_relative_shift,
                track=result.track,
            )
        )
    ranked.sort(key=lambda result: (-result.score, result.icao24))
    return ranked


match_candidates = rank_candidates
match_curve = rank_candidates


__all__ = [
    "DEFAULT_CORRELATION_WEIGHT",
    "DEFAULT_PROBABILITY_TEMPERATURE",
    "DEFAULT_RMSE_WEIGHT",
    "SPEED_OF_SOUND_MPS",
    "MatchResult",
    "match_candidates",
    "match_curve",
    "predicted_doppler_ratio",
    "predicted_radial_velocity",
    "rank_candidates",
]
