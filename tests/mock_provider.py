"""Deterministic in-memory ADS-B provider and mock tracks for tests only.

Production runtime code deliberately contains no mock provider or simulated
flight injection.  Keeping this helper under ``tests/`` lets the unit and
WebSocket integration suites run offline deterministically without polluting
``src/skytrace``.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Iterable, Mapping, Sequence

import numpy as np

from skytrace.adsb import AdsbProvider, AircraftState, AircraftTrack, BoundingBox
from skytrace.adsb.priors import coerce_bbox

EARTH_RADIUS_M = 6_371_008.8


def offset_latlon(
    receiver_latitude_deg: float,
    receiver_longitude_deg: float,
    east_m: np.ndarray,
    north_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert local east/north metre offsets to geodetic coordinates."""
    lat = receiver_latitude_deg + np.degrees(north_m / EARTH_RADIUS_M)
    cos_lat = max(math.cos(math.radians(receiver_latitude_deg)), 1e-6)
    lon = receiver_longitude_deg + np.degrees(east_m / (EARTH_RADIUS_M * cos_lat))
    return lat, lon


def build_mock_track(
    icao24: str,
    callsign: str,
    *,
    receiver_latitude_deg: float,
    receiver_longitude_deg: float,
    reference_time_utc: datetime,
    times_s: np.ndarray,
    speed_mps: float,
    heading_deg: float,
    cpa_time_s: float,
    cpa_east_m: float,
    cpa_north_m: float,
    altitude_m: float,
) -> AircraftTrack:
    """Construct a deterministic straight-line flyover track around a receiver."""
    heading = math.radians(heading_deg)
    dt = np.asarray(times_s, dtype=np.float64) - cpa_time_s
    east = cpa_east_m + speed_mps * math.sin(heading) * dt
    north = cpa_north_m + speed_mps * math.cos(heading) * dt
    lat, lon = offset_latlon(
        receiver_latitude_deg,
        receiver_longitude_deg,
        east,
        north,
    )
    states = tuple(
        AircraftState(
            icao24=icao24,
            timestamp_utc=reference_time_utc + timedelta(seconds=float(t)),
            latitude_deg=float(lat[index]),
            longitude_deg=float(lon[index]),
            altitude_m=altitude_m,
            ground_speed_mps=speed_mps,
            track_deg=heading_deg,
            vertical_rate_mps=0.0,
            callsign=callsign,
            source="mock",
        )
        for index, t in enumerate(times_s)
    )
    return AircraftTrack(
        icao24=icao24,
        states=states,
        callsign=callsign,
        source="mock",
    )


def build_mock_provider(
    *,
    receiver_latitude_deg: float,
    receiver_longitude_deg: float,
    reference_time_utc: datetime,
    duration_s: float,
    cpa_time_s: float | None = None,
) -> "MockProvider":
    """Build deterministic mock tracks matching the synthetic flyover geometry."""
    duration = max(float(duration_s), 1.0)
    cpa = duration / 2.0 if cpa_time_s is None else float(cpa_time_s)
    num_states = max(21, int(round(duration * 4.0)) + 1)
    times_s = np.linspace(0.0, duration, num_states)

    true_track = build_mock_track(
        "abc001",
        "SKY1",
        receiver_latitude_deg=receiver_latitude_deg,
        receiver_longitude_deg=receiver_longitude_deg,
        reference_time_utc=reference_time_utc,
        times_s=times_s,
        speed_mps=80.0,
        heading_deg=90.0,
        cpa_time_s=cpa,
        cpa_east_m=0.0,
        cpa_north_m=300.0,
        altitude_m=500.0,
    )
    decoy_receding = build_mock_track(
        "abc002",
        "DECOY1",
        receiver_latitude_deg=receiver_latitude_deg,
        receiver_longitude_deg=receiver_longitude_deg,
        reference_time_utc=reference_time_utc,
        times_s=times_s,
        speed_mps=80.0,
        heading_deg=270.0,
        cpa_time_s=0.0,
        cpa_east_m=0.0,
        cpa_north_m=300.0,
        altitude_m=500.0,
    )
    decoy_fast = build_mock_track(
        "abc003",
        "DECOY2",
        receiver_latitude_deg=receiver_latitude_deg,
        receiver_longitude_deg=receiver_longitude_deg,
        reference_time_utc=reference_time_utc,
        times_s=times_s,
        speed_mps=120.0,
        heading_deg=90.0,
        cpa_time_s=1.0,
        cpa_east_m=0.0,
        cpa_north_m=1200.0,
        altitude_m=900.0,
    )
    return MockProvider(tracks=[true_track, decoy_receding, decoy_fast])


class MockProvider(AdsbProvider):
    """Deterministic in-memory provider for offline unit tests."""

    def __init__(
        self,
        *,
        states: Iterable[AircraftState] | None = None,
        tracks: Iterable[AircraftTrack] | None = None,
    ) -> None:
        self._tracks: list[AircraftTrack] = list(tracks) if tracks is not None else []
        if states is not None:
            self._states: list[AircraftState] = list(states)
        else:
            derived: list[AircraftState] = []
            for track in self._tracks:
                derived.extend(track.states)
            self._states = derived

        if tracks is None:
            self._tracks = _group_states_into_tracks(self._states)
        else:
            existing_icaos = {track.icao24 for track in self._tracks}
            for track in _group_states_into_tracks(self._states):
                if track.icao24 not in existing_icaos:
                    self._tracks.append(track)

    @property
    def states(self) -> tuple[AircraftState, ...]:
        return tuple(self._states)

    @property
    def tracks(self) -> tuple[AircraftTrack, ...]:
        return tuple(self._tracks)

    def fetch_states(
        self,
        bbox: BoundingBox | Sequence[float] | Mapping[str, float],
        *,
        at_time: datetime | None = None,
    ) -> list[AircraftState]:
        box = coerce_bbox(bbox)
        target_time = _require_utc(at_time) if at_time is not None else None
        grouped: dict[str, list[AircraftState]] = {}
        for state in self._states:
            if not state.has_position:
                continue
            assert state.latitude_deg is not None and state.longitude_deg is not None
            if box.contains(state.latitude_deg, state.longitude_deg):
                grouped.setdefault(state.icao24, []).append(state)

        selected: list[AircraftState] = []
        for icao in sorted(grouped):
            candidates = grouped[icao]
            if target_time is None:
                selected.append(max(candidates, key=lambda item: item.timestamp_utc))
            else:
                selected.append(
                    min(
                        candidates,
                        key=lambda item: (
                            abs((item.timestamp_utc - target_time).total_seconds()),
                            item.timestamp_utc,
                        ),
                    )
                )
        selected.sort(key=lambda item: (item.icao24, item.timestamp_utc))
        return selected

    def fetch_track(
        self,
        icao24: str,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> AircraftTrack | None:
        icao = _normalise_icao24(icao24)
        track = next((item for item in self._tracks if item.icao24 == icao), None)
        if track is None:
            states = tuple(
                state
                for state in self._states
                if state.icao24 == icao and state.has_position
            )
            if not states:
                return None
            track = AircraftTrack(icao24=icao, states=states)
        return track.filtered(start_time=start_time, end_time=end_time)

    def fetch_tracks(
        self,
        bbox: BoundingBox | Sequence[float] | Mapping[str, float],
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[AircraftTrack]:
        box = coerce_bbox(bbox)
        start = _require_utc(start_time) if start_time is not None else None
        end = _require_utc(end_time) if end_time is not None else None
        selected: list[AircraftTrack] = []
        for track in sorted(self._tracks, key=lambda item: item.icao24):
            states_in_time = tuple(
                state
                for state in track.states
                if (start is None or state.timestamp_utc >= start)
                and (end is None or state.timestamp_utc <= end)
            )
            if not states_in_time:
                continue
            if not any(
                state.has_position
                and state.latitude_deg is not None
                and state.longitude_deg is not None
                and box.contains(state.latitude_deg, state.longitude_deg)
                for state in states_in_time
            ):
                continue
            if len(states_in_time) == len(track.states):
                selected.append(track)
            else:
                selected.append(
                    AircraftTrack(
                        icao24=track.icao24,
                        states=states_in_time,
                        callsign=track.callsign,
                        source=track.source,
                        metadata=dict(track.metadata),
                    )
                )
        return selected


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    return value.astimezone(timezone.utc)


def _normalise_icao24(value: str) -> str:
    cleaned = str(value).strip().lower()
    if len(cleaned) != 6 or any(c not in "0123456789abcdef" for c in cleaned):
        raise ValueError("icao24 must be exactly 6 hexadecimal characters")
    return cleaned


def _group_states_into_tracks(states: Iterable[AircraftState]) -> list[AircraftTrack]:
    grouped: dict[str, list[AircraftState]] = {}
    for state in states:
        if not state.has_position:
            continue
        grouped.setdefault(state.icao24, []).append(state)
    tracks: list[AircraftTrack] = []
    for icao in sorted(grouped):
        tracks.append(AircraftTrack(icao24=icao, states=tuple(grouped[icao])))
    return tracks
