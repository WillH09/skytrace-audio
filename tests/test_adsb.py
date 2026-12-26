"""Tests for ADS-B priors, providers, and SQLite caching."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from mock_provider import MockProvider
from skytrace.adsb import (
    FALLBACK_REGIONS,
    AdsbLolProvider,
    AircraftState,
    AircraftTrack,
    BoundingBox,
    OpenSkyProvider,
    create_provider,
    default_provider_name,
    load_area_code_table,
    normalize_provider_name,
    resolve_bbox,
    resolve_search_bboxes,
)

REFERENCE_TIME = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)


def test_explicit_circle_and_bbox_resolution() -> None:
    boxes = resolve_search_bboxes(latitude=37.7749, longitude=-122.4194, radius_km=50.0)
    assert len(boxes) == 1
    box = boxes[0]
    assert isinstance(box, BoundingBox)
    assert box.source == "explicit"
    assert box.contains(37.7749, -122.4194)
    assert box.south < 37.7749 < box.north
    assert box.west < -122.4194 < box.east
    assert box.height_deg == pytest.approx(2 * 50.0 / 111.195, rel=1e-2)

    explicit = resolve_bbox(bbox=(30.0, -10.0, 40.0, 10.0))
    assert explicit.as_tuple() == (30.0, -10.0, 40.0, 10.0)
    assert explicit.to_opensky_params() == {
        "lamin": 30.0,
        "lomin": -10.0,
        "lamax": 40.0,
        "lomax": 10.0,
    }


def test_area_and_country_code_lookup_resolution() -> None:
    table = load_area_code_table()
    assert len(table.area_codes) + len(table.country_codes) >= 15

    area_box = resolve_bbox(area_code="415")
    assert area_box.source == "area_code:415"
    assert area_box.contains(37.7749, -122.4194)

    country_box = resolve_bbox(country_code="+44")
    assert country_box.source == "country_code:GB"
    assert country_box.contains(51.5074, -0.1278)

    with pytest.raises(ValueError):
        resolve_bbox(area_code="999999")
    with pytest.raises(ValueError):
        resolve_bbox(country_code="ZZ")


def test_multi_region_fallback_and_custom_lookup_path(tmp_path) -> None:
    fallback = resolve_search_bboxes()
    assert len(fallback) == len(FALLBACK_REGIONS)
    assert len(fallback) >= 2
    assert all(box.source == "fallback" for box in fallback)

    merged = resolve_bbox()
    assert merged.source == "fallback"
    assert merged.south <= min(box.south for box in fallback)
    assert merged.north >= max(box.north for box in fallback)

    custom_path = tmp_path / "codes.json"
    custom_path.write_text(
        json.dumps(
            {
                "area_codes": {
                    "555": {
                        "name": "Test Area",
                        "latitude": 10.0,
                        "longitude": 20.0,
                        "radius_km": 25.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    box = resolve_bbox(area_code="555", lookup_path=custom_path)
    assert box.label == "Test Area"
    assert box.contains(10.0, 20.0)


def _make_state(
    icao24: str,
    *,
    lat: float,
    lon: float,
    timestamp: datetime = REFERENCE_TIME,
) -> AircraftState:
    return AircraftState(
        icao24=icao24,
        timestamp_utc=timestamp,
        latitude_deg=lat,
        longitude_deg=lon,
        altitude_m=1000.0,
        ground_speed_mps=80.0,
        track_deg=90.0,
    )


def test_default_provider_is_adsblol_with_env_override(monkeypatch) -> None:
    monkeypatch.delenv("SKYTRACE_PROVIDER", raising=False)
    assert default_provider_name() == "adsblol"
    assert normalize_provider_name("adsb.lol") == "adsblol"
    with create_provider() as provider:
        assert isinstance(provider, AdsbLolProvider)

    monkeypatch.setenv("SKYTRACE_PROVIDER", "opensky")
    assert default_provider_name() == "opensky"
    with create_provider() as provider:
        assert isinstance(provider, OpenSkyProvider)

    monkeypatch.setenv("SKYTRACE_PROVIDER", "mock")
    with pytest.raises(ValueError):
        default_provider_name()


def test_mock_provider_filters_states_and_tracks() -> None:
    inside_a = _make_state("abc001", lat=37.8, lon=-122.4)
    inside_b = _make_state("abc001", lat=37.81, lon=-122.39, timestamp=REFERENCE_TIME + timedelta(seconds=5))
    outside = _make_state("abc002", lat=51.5, lon=-0.1)
    provider = MockProvider(states=[inside_a, inside_b, outside])
    box = BoundingBox(south=37.0, west=-123.0, north=38.0, east=-122.0)

    states = provider.fetch_states(box, at_time=REFERENCE_TIME)
    assert [state.icao24 for state in states] == ["abc001"]
    assert states[0].timestamp_utc == REFERENCE_TIME

    track = provider.fetch_track("abc001")
    assert isinstance(track, AircraftTrack)
    assert len(track) == 2
    tracks = provider.fetch_tracks(box, start_time=REFERENCE_TIME, end_time=REFERENCE_TIME)
    assert len(tracks) == 1
    assert tracks[0].start_time == REFERENCE_TIME


def test_opensky_provider_parses_states_and_uses_sqlite_cache(tmp_path) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.url.path == "/api/states/all"
        assert request.url.params["lamin"] == "37.0"
        return httpx.Response(
            200,
            json={
                "time": 1_700_000_000,
                "states": [
                    [
                        "abc123",
                        " SKY123  ",
                        "United States",
                        1_700_000_000,
                        1_700_000_000,
                        -122.4,
                        37.8,
                        1000.0,
                        False,
                        80.0,
                        90.0,
                        -1.5,
                        None,
                        1005.0,
                        "1200",
                        False,
                        0,
                        0,
                    ]
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        provider = OpenSkyProvider(
            cache_path=tmp_path / "adsb.sqlite",
            http_client=http_client,
            cache_ttl_s=3600.0,
        )
        try:
            box = BoundingBox(south=37.0, west=-123.0, north=38.0, east=-122.0)
            first = provider.fetch_states(box)
            second = provider.fetch_states(box)
        finally:
            provider.close()

    assert len(calls) == 1
    assert len(first) == len(second) == 1
    state = first[0]
    assert state.icao24 == "abc123"
    assert state.callsign == "SKY123"
    assert state.latitude_deg == pytest.approx(37.8)
    assert state.longitude_deg == pytest.approx(-122.4)
    assert state.altitude_m == pytest.approx(1000.0)
    assert state.ground_speed_mps == pytest.approx(80.0)
    assert state.vertical_rate_mps == pytest.approx(-1.5)
    assert state.squawk == "1200"
    assert state.source == "opensky"


def test_adsb_lol_provider_parses_snapshot_units() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "now": 1_700_000_000,
                "ac": [
                    {
                        "hex": "abc123",
                        "flight": " SKY123 ",
                        "lat": 37.8,
                        "lon": -122.4,
                        "alt_baro": 1640.0,
                        "gs": 155.0,
                        "track": 90.0,
                        "baro_rate": 600.0,
                        "seen_pos": 2.0,
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        provider = AdsbLolProvider(http_client=http_client)
        box = BoundingBox(south=37.0, west=-123.0, north=38.0, east=-122.0)
        states = provider.fetch_states(box)

    assert len(requested_urls) == 1
    assert "/v2/lat/" in requested_urls[0]
    assert len(states) == 1
    state = states[0]
    assert state.icao24 == "abc123"
    assert state.callsign == "SKY123"
    assert state.altitude_m == pytest.approx(1640.0 * 0.3048)
    assert state.ground_speed_mps == pytest.approx(155.0 * 0.514444)
    assert state.vertical_rate_mps == pytest.approx(600.0 * 0.3048 / 60.0)
    assert state.source == "adsb.lol"
    assert state.timestamp_utc == datetime.fromtimestamp(1_700_000_000 - 2.0, tz=timezone.utc)
