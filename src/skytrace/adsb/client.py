"""ADS-B data providers and aircraft state/track models.

The module defines a small provider abstraction used by the matcher:

* :class:`OpenSkyProvider` queries the OpenSky Network states/tracks REST API
  using OAuth2 client credentials when available (anonymous otherwise) and
  caches responses in a local SQLite database.
* :class:`AdsbLolProvider` queries the public ``https://api.adsb.lol`` API.

:func:`create_provider` defaults to ``adsb.lol`` and honours the optional
``SKYTRACE_PROVIDER=adsblol|opensky`` environment override.  There is no mock
provider in runtime code; deterministic test doubles live only under
``tests/``.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import httpx

from skytrace.adsb.priors import BoundingBox, coerce_bbox

OPENSKY_BASE_URL = "https://opensky-network.org"
OPENSKY_AUTH_URL = (
    "https://auth.opensky-network.org/auth/realms/opensky-network/"
    "protocol/openid-connect/token"
)
ADSB_LOL_BASE_URL = "https://api.adsb.lol"

KNOTS_TO_MPS = 0.514444
FEET_TO_METRES = 0.3048
FEET_PER_MINUTE_TO_MPS = FEET_TO_METRES / 60.0
KM_PER_NAUTICAL_MILE = 1.852
ADSB_LOL_MAX_RADIUS_NM = 250.0


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    return value.astimezone(timezone.utc)


def _normalise_icao24(value: str) -> str:
    cleaned = str(value).strip().lower()
    if len(cleaned) != 6 or any(c not in "0123456789abcdef" for c in cleaned):
        raise ValueError("icao24 must be exactly 6 hexadecimal characters")
    return cleaned


def _clean_callsign(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


@dataclass(frozen=True, slots=True)
class AircraftState:
    """A single ADS-B state observation for one aircraft."""

    icao24: str
    timestamp_utc: datetime
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    altitude_m: float | None = None
    ground_speed_mps: float | None = None
    track_deg: float | None = None
    vertical_rate_mps: float | None = None
    callsign: str | None = None
    on_ground: bool = False
    squawk: str | None = None
    origin_country: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        icao = _normalise_icao24(self.icao24)
        timestamp = _require_utc(self.timestamp_utc)
        object.__setattr__(self, "icao24", icao)
        object.__setattr__(self, "timestamp_utc", timestamp)
        object.__setattr__(self, "callsign", _clean_callsign(self.callsign))

        has_lat = self.latitude_deg is not None
        has_lon = self.longitude_deg is not None
        if has_lat != has_lon:
            raise ValueError("latitude_deg and longitude_deg must be provided together")
        if has_lat and has_lon:
            lat = float(self.latitude_deg)
            lon = float(self.longitude_deg)
            if not math.isfinite(lat) or not -90.0 <= lat <= 90.0:
                raise ValueError("latitude_deg must be within [-90, 90]")
            if not math.isfinite(lon) or not -180.0 <= lon <= 180.0:
                raise ValueError("longitude_deg must be within [-180, 180]")
            object.__setattr__(self, "latitude_deg", lat)
            object.__setattr__(self, "longitude_deg", lon)
        if self.altitude_m is not None:
            altitude = float(self.altitude_m)
            if not math.isfinite(altitude):
                raise ValueError("altitude_m must be finite")
            object.__setattr__(self, "altitude_m", altitude)
        if self.ground_speed_mps is not None:
            speed = float(self.ground_speed_mps)
            if not math.isfinite(speed) or speed < 0.0:
                raise ValueError("ground_speed_mps must be finite and non-negative")
            object.__setattr__(self, "ground_speed_mps", speed)
        if self.track_deg is not None:
            track = float(self.track_deg)
            if not math.isfinite(track):
                raise ValueError("track_deg must be finite")
            object.__setattr__(self, "track_deg", track % 360.0)
        if self.vertical_rate_mps is not None:
            rate = float(self.vertical_rate_mps)
            if not math.isfinite(rate):
                raise ValueError("vertical_rate_mps must be finite")
            object.__setattr__(self, "vertical_rate_mps", rate)
        object.__setattr__(self, "on_ground", bool(self.on_ground))

    @property
    def has_position(self) -> bool:
        return self.latitude_deg is not None and self.longitude_deg is not None

    @property
    def velocity_mps(self) -> float | None:
        """Alias for ground speed in metres per second."""
        return self.ground_speed_mps

    @property
    def heading_deg(self) -> float | None:
        """Alias for track angle clockwise from true north."""
        return self.track_deg


@dataclass(frozen=True, slots=True)
class AircraftTrack:
    """A time-ordered trajectory of states for one aircraft."""

    icao24: str
    states: tuple[AircraftState, ...]
    callsign: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        icao = _normalise_icao24(self.icao24)
        states = tuple(sorted(self.states, key=lambda state: state.timestamp_utc))
        if not states:
            raise ValueError("AircraftTrack requires at least one state")
        if any(state.icao24 != icao for state in states):
            raise ValueError("all track states must share the track icao24")
        callsign = _clean_callsign(self.callsign)
        if callsign is None:
            callsign = next((state.callsign for state in states if state.callsign), None)
        source = self.source or next((state.source for state in states if state.source), None)
        object.__setattr__(self, "icao24", icao)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "callsign", callsign)
        object.__setattr__(self, "source", source)

    def __len__(self) -> int:
        return len(self.states)

    @property
    def start_time(self) -> datetime:
        return self.states[0].timestamp_utc

    @property
    def end_time(self) -> datetime:
        return self.states[-1].timestamp_utc

    def filtered(
        self,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> "AircraftTrack | None":
        """Return a sub-track within a UTC time window, or ``None`` if empty."""
        start = _require_utc(start_time) if start_time is not None else None
        end = _require_utc(end_time) if end_time is not None else None
        states = tuple(
            state
            for state in self.states
            if (start is None or state.timestamp_utc >= start)
            and (end is None or state.timestamp_utc <= end)
        )
        if not states:
            return None
        if len(states) == len(self.states):
            return self
        return AircraftTrack(
            icao24=self.icao24,
            states=states,
            callsign=self.callsign,
            source=self.source,
            metadata=dict(self.metadata),
        )


def default_cache_path() -> Path:
    """Default on-disk SQLite cache path for ADS-B responses."""
    cache_dir = os.environ.get("SKYTRACE_CACHE_DIR")
    if cache_dir:
        return Path(cache_dir).expanduser() / "adsb.sqlite"
    return Path.home() / ".cache" / "skytrace" / "adsb.sqlite"


def _state_to_dict(state: AircraftState) -> dict[str, Any]:
    return {
        "icao24": state.icao24,
        "timestamp_utc": state.timestamp_utc.isoformat(),
        "latitude_deg": state.latitude_deg,
        "longitude_deg": state.longitude_deg,
        "altitude_m": state.altitude_m,
        "ground_speed_mps": state.ground_speed_mps,
        "track_deg": state.track_deg,
        "vertical_rate_mps": state.vertical_rate_mps,
        "callsign": state.callsign,
        "on_ground": state.on_ground,
        "squawk": state.squawk,
        "origin_country": state.origin_country,
        "source": state.source,
        "metadata": dict(state.metadata),
    }


def _state_from_dict(data: Mapping[str, Any]) -> AircraftState:
    return AircraftState(
        icao24=data["icao24"],
        timestamp_utc=datetime.fromisoformat(data["timestamp_utc"]),
        latitude_deg=data.get("latitude_deg"),
        longitude_deg=data.get("longitude_deg"),
        altitude_m=data.get("altitude_m"),
        ground_speed_mps=data.get("ground_speed_mps"),
        track_deg=data.get("track_deg"),
        vertical_rate_mps=data.get("vertical_rate_mps"),
        callsign=data.get("callsign"),
        on_ground=bool(data.get("on_ground", False)),
        squawk=data.get("squawk"),
        origin_country=data.get("origin_country"),
        source=data.get("source"),
        metadata=dict(data.get("metadata") or {}),
    )


def _track_to_dict(track: AircraftTrack | None) -> dict[str, Any] | None:
    if track is None:
        return None
    return {
        "icao24": track.icao24,
        "callsign": track.callsign,
        "source": track.source,
        "metadata": dict(track.metadata),
        "states": [_state_to_dict(state) for state in track.states],
    }


def _track_from_dict(data: Mapping[str, Any] | None) -> AircraftTrack | None:
    if data is None:
        return None
    return AircraftTrack(
        icao24=data["icao24"],
        callsign=data.get("callsign"),
        source=data.get("source"),
        metadata=dict(data.get("metadata") or {}),
        states=tuple(_state_from_dict(item) for item in data.get("states", [])),
    )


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


class AdsbProvider(ABC):
    """Abstract interface implemented by all ADS-B data sources."""

    @abstractmethod
    def fetch_states(
        self,
        bbox: BoundingBox | Sequence[float] | Mapping[str, float],
        *,
        at_time: datetime | None = None,
    ) -> list[AircraftState]:
        """Return aircraft states within ``bbox`` (a snapshot near ``at_time``)."""

    @abstractmethod
    def fetch_track(
        self,
        icao24: str,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> AircraftTrack | None:
        """Return a trajectory for one aircraft, optionally within a time window."""

    def fetch_tracks(
        self,
        bbox: BoundingBox | Sequence[float] | Mapping[str, float],
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[AircraftTrack]:
        """Return trajectories for aircraft visible in ``bbox``."""
        snapshot_time = end_time or start_time
        states = self.fetch_states(bbox, at_time=snapshot_time)
        return _group_states_into_tracks(states)

    def close(self) -> None:
        """Release any provider resources (HTTP clients, SQLite handles)."""

    def __enter__(self) -> "AdsbProvider":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class OpenSkyProvider(AdsbProvider):
    """OpenSky Network states/tracks provider with OAuth2 and SQLite caching."""

    def __init__(
        self,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        cache_path: Path | str | None = None,
        cache_ttl_s: float | None = 300.0,
        timeout_s: float = 15.0,
        base_url: str = OPENSKY_BASE_URL,
        auth_url: str = OPENSKY_AUTH_URL,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.client_id = client_id if client_id is not None else os.environ.get("OPENSKY_CLIENT_ID")
        self.client_secret = (
            client_secret if client_secret is not None else os.environ.get("OPENSKY_CLIENT_SECRET")
        )
        self.cache_path = Path(cache_path).expanduser() if cache_path is not None else default_cache_path()
        self.cache_ttl_s = cache_ttl_s
        self.timeout_s = float(timeout_s)
        self.base_url = base_url.rstrip("/")
        self.auth_url = auth_url
        self._http = http_client
        self._owns_http = http_client is None
        self._token: str | None = None
        self._token_expiry: float = 0.0
        self._conn: sqlite3.Connection | None = None

    # -- HTTP/token helpers -------------------------------------------------
    def _get_http(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=self.timeout_s)
        return self._http

    def _get_access_token(self) -> str | None:
        if not self.client_id or not self.client_secret:
            return None
        now = time.time()
        if self._token and self._token_expiry > now + 30.0:
            return self._token
        try:
            response = self._get_http().post(
                self.auth_url,
                data={
                    "grant_type": "client_credentials",
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                },
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            payload = response.json()
            token = payload.get("access_token")
            if not token:
                return None
            expires_in = float(payload.get("expires_in", 1800.0))
            self._token = str(token)
            self._token_expiry = now + expires_in
            return self._token
        except (httpx.HTTPError, ValueError, TypeError):
            # Fall back to anonymous access if OAuth2 token acquisition fails.
            return None

    def _auth_headers(self) -> dict[str, str]:
        token = self._get_access_token()
        return {"Authorization": f"Bearer {token}"} if token else {}

    # -- SQLite cache helpers ----------------------------------------------
    def _ensure_cache(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        if str(self.cache_path) != ":memory:":
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.cache_path), check_same_thread=False)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS adsb_cache ("
            "key TEXT PRIMARY KEY, "
            "created_at REAL NOT NULL, "
            "payload TEXT NOT NULL)"
        )
        conn.commit()
        self._conn = conn
        return conn

    def _cache_get(self, key: str, ttl_s: float | None) -> Any | None:
        conn = self._ensure_cache()
        row = conn.execute(
            "SELECT created_at, payload FROM adsb_cache WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        created_at, payload = row
        if ttl_s is not None and time.time() - float(created_at) > ttl_s:
            return None
        try:
            return json.loads(payload)
        except (TypeError, ValueError):
            return None

    def _cache_set(self, key: str, value: Any) -> None:
        conn = self._ensure_cache()
        conn.execute(
            "INSERT OR REPLACE INTO adsb_cache (key, created_at, payload) VALUES (?, ?, ?)",
            (key, time.time(), json.dumps(value)),
        )
        conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._http is not None and self._owns_http:
            self._http.close()
            self._http = None

    # -- OpenSky parsing ----------------------------------------------------
    def _parse_states(
        self,
        payload: Mapping[str, Any],
        *,
        at_time: datetime | None,
    ) -> list[AircraftState]:
        response_time = payload.get("time")
        raw_states = payload.get("states") or []
        states: list[AircraftState] = []
        for raw in raw_states:
            if not isinstance(raw, (list, tuple)) or len(raw) < 15:
                continue
            icao24 = raw[0]
            lon = raw[5]
            lat = raw[6]
            if icao24 is None or lon is None or lat is None:
                continue

            last_contact = raw[4]
            time_position = raw[3]
            if last_contact is not None:
                timestamp_unix = last_contact
            elif time_position is not None:
                timestamp_unix = time_position
            elif response_time is not None:
                timestamp_unix = response_time
            elif at_time is not None:
                timestamp_unix = at_time.timestamp()
            else:
                timestamp_unix = time.time()
            try:
                timestamp = datetime.fromtimestamp(float(timestamp_unix), tz=timezone.utc)
                altitude = raw[7] if raw[7] is not None else raw[13]
                state = AircraftState(
                    icao24=str(icao24),
                    timestamp_utc=timestamp,
                    latitude_deg=float(lat),
                    longitude_deg=float(lon),
                    altitude_m=float(altitude) if altitude is not None else None,
                    ground_speed_mps=float(raw[9]) if raw[9] is not None else None,
                    track_deg=float(raw[10]) if raw[10] is not None else None,
                    vertical_rate_mps=float(raw[11]) if raw[11] is not None else None,
                    callsign=raw[1],
                    on_ground=bool(raw[8]) if raw[8] is not None else False,
                    squawk=str(raw[14]).strip() if raw[14] is not None else None,
                    origin_country=str(raw[2]) if raw[2] is not None else None,
                    source="opensky",
                    metadata={
                        "time_position": raw[3],
                        "last_contact": raw[4],
                        "position_source": raw[16] if len(raw) > 16 else None,
                        "category": raw[17] if len(raw) > 17 else None,
                    },
                )
            except (TypeError, ValueError):
                continue
            states.append(state)
        return states

    def fetch_states(
        self,
        bbox: BoundingBox | Sequence[float] | Mapping[str, float],
        *,
        at_time: datetime | None = None,
    ) -> list[AircraftState]:
        box = coerce_bbox(bbox)
        if at_time is not None:
            at_time = _require_utc(at_time)
        time_key = int(at_time.timestamp()) if at_time is not None else "latest"
        bbox_key = f"{box.south:.6f},{box.west:.6f},{box.north:.6f},{box.east:.6f}"
        cache_key = f"opensky:states:{bbox_key}:{time_key}"

        cached = self._cache_get(cache_key, self.cache_ttl_s)
        if cached is not None:
            return [_state_from_dict(item) for item in cached]

        params = box.to_opensky_params()
        if at_time is not None:
            params["time"] = int(at_time.timestamp())
        try:
            response = self._get_http().get(
                f"{self.base_url}/api/states/all",
                params=params,
                headers=self._auth_headers(),
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            payload = response.json()
            states = self._parse_states(payload, at_time=at_time)
        except httpx.HTTPError:
            stale = self._cache_get(cache_key, None)
            if stale is not None:
                return [_state_from_dict(item) for item in stale]
            raise

        self._cache_set(cache_key, [_state_to_dict(state) for state in states])
        return states

    def _parse_track(
        self,
        payload: Any,
        icao24: str,
        *,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> AircraftTrack | None:
        if isinstance(payload, Mapping):
            if "path" in payload:
                items: list[Any] = [payload]
            elif isinstance(payload.get("tracks"), list):
                items = payload["tracks"]
            else:
                items = []
        elif isinstance(payload, list):
            items = payload
        else:
            items = []

        for item in items:
            if not isinstance(item, Mapping):
                continue
            item_icao = str(item.get("icao24", icao24)).strip().lower()
            if item_icao != icao24:
                continue
            path = item.get("path") or []
            callsign = _clean_callsign(item.get("callsign"))
            states: list[AircraftState] = []
            for point in path:
                if not isinstance(point, (list, tuple)) or len(point) < 3:
                    continue
                if point[1] is None or point[2] is None:
                    continue
                try:
                    timestamp = datetime.fromtimestamp(float(point[0]), tz=timezone.utc)
                    altitude = float(point[3]) if len(point) > 3 and point[3] is not None else None
                    track_deg = float(point[4]) if len(point) > 4 and point[4] is not None else None
                    on_ground = bool(point[5]) if len(point) > 5 and point[5] is not None else False
                    state = AircraftState(
                        icao24=icao24,
                        timestamp_utc=timestamp,
                        latitude_deg=float(point[1]),
                        longitude_deg=float(point[2]),
                        altitude_m=altitude,
                        track_deg=track_deg,
                        callsign=callsign,
                        on_ground=on_ground,
                        source="opensky",
                    )
                except (TypeError, ValueError):
                    continue
                states.append(state)
            track = AircraftTrack(
                icao24=icao24,
                states=tuple(states),
                callsign=callsign,
                source="opensky",
            ) if states else None
            if track is not None:
                filtered = track.filtered(start_time=start_time, end_time=end_time)
                if filtered is not None:
                    return filtered
        return None

    def fetch_track(
        self,
        icao24: str,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> AircraftTrack | None:
        icao = _normalise_icao24(icao24)
        start = _require_utc(start_time) if start_time is not None else None
        end = _require_utc(end_time) if end_time is not None else None
        query_time = end or start or datetime.now(timezone.utc)
        cache_key = (
            f"opensky:track:{icao}:{int(query_time.timestamp())}:"
            f"{int(start.timestamp()) if start else '-'}:"
            f"{int(end.timestamp()) if end else '-'}"
        )
        cached = self._cache_get(cache_key, self.cache_ttl_s)
        if cached is not None:
            return _track_from_dict(cached.get("track"))

        params: dict[str, Any] = {"icao24": icao, "time": int(query_time.timestamp())}
        try:
            response = self._get_http().get(
                f"{self.base_url}/api/tracks",
                params=params,
                headers=self._auth_headers(),
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            track = self._parse_track(
                response.json(),
                icao,
                start_time=start,
                end_time=end,
            )
        except httpx.HTTPError:
            stale = self._cache_get(cache_key, None)
            if stale is not None:
                return _track_from_dict(stale.get("track"))
            raise

        self._cache_set(cache_key, {"track": _track_to_dict(track)})
        return track

    def fetch_tracks(
        self,
        bbox: BoundingBox | Sequence[float] | Mapping[str, float],
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[AircraftTrack]:
        states = self.fetch_states(bbox, at_time=end_time or start_time)
        grouped = _group_states_into_tracks(states)
        if start_time is None and end_time is None:
            return grouped
        tracks: list[AircraftTrack] = []
        for fallback_track in grouped:
            track = self.fetch_track(
                fallback_track.icao24,
                start_time=start_time,
                end_time=end_time,
            )
            tracks.append(track if track is not None else fallback_track)
        return tracks


class AdsbLolProvider(AdsbProvider):
    """Provider for the public ``https://api.adsb.lol`` snapshot API."""

    def __init__(
        self,
        *,
        base_url: str = ADSB_LOL_BASE_URL,
        timeout_s: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._http = http_client
        self._owns_http = http_client is None

    def _get_http(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=self.timeout_s)
        return self._http

    def close(self) -> None:
        if self._http is not None and self._owns_http:
            self._http.close()
            self._http = None

    @staticmethod
    def _bbox_radius_nm(box: BoundingBox) -> float:
        center_lat = box.center_lat
        center_lon = box.center_lon
        corners = (
            (box.south, box.west),
            (box.south, box.east),
            (box.north, box.west),
            (box.north, box.east),
        )
        radius_km = 0.0
        lat1 = math.radians(center_lat)
        lon1 = math.radians(center_lon)
        for lat, lon in corners:
            lat2 = math.radians(lat)
            lon2 = math.radians(lon)
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            hav = (
                math.sin(dlat / 2.0) ** 2
                + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
            )
            dist_km = 2.0 * 6371.0088 * math.asin(min(1.0, math.sqrt(hav)))
            radius_km = max(radius_km, dist_km)
        radius_nm = radius_km / KM_PER_NAUTICAL_MILE
        if radius_nm <= 0.0:
            return 1.0
        return float(min(ADSB_LOL_MAX_RADIUS_NM, max(1.0, math.ceil(radius_nm))))

    def _parse_aircraft(
        self,
        aircraft: Mapping[str, Any],
        *,
        now: float,
    ) -> AircraftState | None:
        icao24 = aircraft.get("hex")
        lat = aircraft.get("lat")
        lon = aircraft.get("lon")
        if icao24 is None or lat is None or lon is None:
            return None

        seen_pos = aircraft.get("seen_pos")
        if isinstance(seen_pos, (int, float)) and math.isfinite(float(seen_pos)):
            timestamp_unix = now - float(seen_pos)
        else:
            timestamp_unix = now

        alt_baro = aircraft.get("alt_baro")
        on_ground = False
        altitude_ft: float | None = None
        if isinstance(alt_baro, str) and alt_baro.strip().lower() == "ground":
            on_ground = True
        elif isinstance(alt_baro, (int, float)) and math.isfinite(float(alt_baro)):
            altitude_ft = float(alt_baro)
        alt_geom = aircraft.get("alt_geom")
        if altitude_ft is None and isinstance(alt_geom, (int, float)) and math.isfinite(float(alt_geom)):
            altitude_ft = float(alt_geom)

        gs = aircraft.get("gs")
        ground_speed_mps = (
            float(gs) * KNOTS_TO_MPS
            if isinstance(gs, (int, float)) and math.isfinite(float(gs))
            else None
        )
        track = aircraft.get("track")
        track_deg = (
            float(track)
            if isinstance(track, (int, float)) and math.isfinite(float(track))
            else None
        )
        rate = aircraft.get("baro_rate", aircraft.get("geom_rate"))
        vertical_rate_mps = (
            float(rate) * FEET_PER_MINUTE_TO_MPS
            if isinstance(rate, (int, float)) and math.isfinite(float(rate))
            else None
        )
        try:
            return AircraftState(
                icao24=str(icao24),
                timestamp_utc=datetime.fromtimestamp(timestamp_unix, tz=timezone.utc),
                latitude_deg=float(lat),
                longitude_deg=float(lon),
                altitude_m=altitude_ft * FEET_TO_METRES if altitude_ft is not None else None,
                ground_speed_mps=ground_speed_mps,
                track_deg=track_deg,
                vertical_rate_mps=vertical_rate_mps,
                callsign=aircraft.get("flight") or aircraft.get("callsign"),
                on_ground=on_ground,
                squawk=str(aircraft["squawk"]) if aircraft.get("squawk") is not None else None,
                origin_country=aircraft.get("cou") or aircraft.get("country"),
                source="adsb.lol",
                metadata={
                    "seen_pos": seen_pos,
                    "alt_baro": alt_baro if isinstance(alt_baro, (int, float, str)) else None,
                    "type": aircraft.get("t"),
                    "registration": aircraft.get("r"),
                },
            )
        except (TypeError, ValueError):
            return None

    def fetch_states(
        self,
        bbox: BoundingBox | Sequence[float] | Mapping[str, float],
        *,
        at_time: datetime | None = None,
    ) -> list[AircraftState]:
        box = coerce_bbox(bbox)
        radius_nm = self._bbox_radius_nm(box)
        url = (
            f"{self.base_url}/v2/lat/{box.center_lat:.6f}"
            f"/lon/{box.center_lon:.6f}/dist/{radius_nm:.0f}"
        )
        response = self._get_http().get(url, timeout=self.timeout_s)
        response.raise_for_status()
        payload = response.json()
        now = payload.get("now")
        if not isinstance(now, (int, float)) or not math.isfinite(float(now)):
            now = time.time()
        now = float(now)
        states: list[AircraftState] = []
        for aircraft in payload.get("ac") or []:
            if not isinstance(aircraft, Mapping):
                continue
            state = self._parse_aircraft(aircraft, now=now)
            if state is None or not state.has_position:
                continue
            if box.contains(state.latitude_deg, state.longitude_deg):  # type: ignore[arg-type]
                states.append(state)
        return states

    def fetch_track(
        self,
        icao24: str,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> AircraftTrack | None:
        icao = _normalise_icao24(icao24)
        url = f"{self.base_url}/v2/hex/{icao}"
        response = self._get_http().get(url, timeout=self.timeout_s)
        response.raise_for_status()
        payload = response.json()
        now = payload.get("now")
        if not isinstance(now, (int, float)) or not math.isfinite(float(now)):
            now = time.time()
        now = float(now)
        states: list[AircraftState] = []
        for aircraft in payload.get("ac") or []:
            if not isinstance(aircraft, Mapping):
                continue
            state = self._parse_aircraft(aircraft, now=now)
            if state is not None and state.icao24 == icao and state.has_position:
                states.append(state)
        if not states:
            return None
        track = AircraftTrack(icao24=icao, states=tuple(states), source="adsb.lol")
        return track.filtered(start_time=start_time, end_time=end_time)


PROVIDER_ENV_VAR = "SKYTRACE_PROVIDER"
DEFAULT_PROVIDER_NAME = "adsblol"
_PROVIDER_ALIASES = {
    "adsblol": "adsblol",
    "adsb.lol": "adsblol",
    "adsb_lol": "adsblol",
    "opensky": "opensky",
}


def normalize_provider_name(name: str | None = None) -> str:
    """Return ``"adsblol"`` or ``"opensky"``, consulting the environment."""
    raw = name
    if raw is None or not str(raw).strip():
        raw = os.environ.get(PROVIDER_ENV_VAR, DEFAULT_PROVIDER_NAME)
    key = str(raw).strip().lower()
    try:
        return _PROVIDER_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(set(_PROVIDER_ALIASES.values())))
        raise ValueError(
            f"unsupported ADS-B provider: {raw!r} (expected one of: {supported})"
        ) from exc


def default_provider_name() -> str:
    """Return the configured default provider (adsb.lol unless overridden)."""
    return normalize_provider_name(None)


def create_provider(name: str | None = None) -> AdsbProvider:
    """Create a live ADS-B provider from ``name`` or ``SKYTRACE_PROVIDER``."""
    resolved = normalize_provider_name(name)
    if resolved == "adsblol":
        return AdsbLolProvider()
    return OpenSkyProvider()


__all__ = [
    "ADSB_LOL_BASE_URL",
    "ADSB_LOL_MAX_RADIUS_NM",
    "DEFAULT_PROVIDER_NAME",
    "OPENSKY_AUTH_URL",
    "OPENSKY_BASE_URL",
    "PROVIDER_ENV_VAR",
    "AdsbLolProvider",
    "AdsbProvider",
    "AircraftState",
    "AircraftTrack",
    "OpenSkyProvider",
    "create_provider",
    "default_cache_path",
    "default_provider_name",
    "normalize_provider_name",
]
