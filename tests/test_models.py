"""Tests for Pydantic frame models."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from skytrace.models import AircraftMatch, AudioChunk, DopplerCurve, utc_now


def _make_curve() -> DopplerCurve:
    times = np.linspace(0.0, 1.0, 5)
    freqs = np.linspace(130.0, 110.0, 5)
    shift = freqs / 120.0 - 1.0
    return DopplerCurve(
        times_s=times,
        freqs_hz=freqs,
        relative_shift=shift,
        confidence=0.8,
        mode="wideband",
    )


def test_audio_chunk_coerces_to_readonly_float32_mono() -> None:
    chunk = AudioChunk(
        samples=np.zeros(16, dtype=np.int16),
        sample_rate=48_000,
        timestamp_utc=utc_now(),
        mode="wideband",
        source_id=" sdr-0 ",
    )
    assert chunk.samples.dtype == np.float32
    assert chunk.samples.ndim == 1
    assert not chunk.samples.flags.writeable
    assert chunk.source_id == "sdr-0"
    assert chunk.duration_s == pytest.approx(16 / 48_000)

    with pytest.raises(ValidationError):
        AudioChunk(
            samples=np.zeros((2, 8), dtype=np.float32),
            sample_rate=48_000,
            timestamp_utc=utc_now(),
            mode="wideband",
            source_id="sdr-0",
        )


def test_audio_chunk_requires_timezone_aware_timestamp() -> None:
    with pytest.raises(ValidationError):
        AudioChunk(
            samples=np.zeros(8, dtype=np.float32),
            sample_rate=8_000,
            timestamp_utc=datetime(2026, 1, 1, 12, 0, 0),
            mode="telephony",
            source_id="file",
        )


def test_doppler_curve_validates_shapes_and_order() -> None:
    curve = _make_curve()
    assert curve.duration_s == pytest.approx(1.0)
    assert curve.min_freq_hz == pytest.approx(110.0)
    assert curve.max_freq_hz == pytest.approx(130.0)

    with pytest.raises(ValidationError):
        DopplerCurve(
            times_s=[0.0, 1.0, 2.0],
            freqs_hz=[100.0, 110.0],
            relative_shift=[0.0, 0.1, 0.2],
            confidence=0.5,
            mode="wideband",
        )

    with pytest.raises(ValidationError):
        DopplerCurve(
            times_s=[0.0, 0.5, 0.4],
            freqs_hz=[100.0, 110.0, 120.0],
            relative_shift=[0.0, 0.1, 0.2],
            confidence=0.5,
            mode="wideband",
        )


def test_aircraft_match_normalises_fields() -> None:
    match = AircraftMatch(
        icao24=" ABC123 ",
        callsign="  SKY123  ",
        timestamp_utc=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=2))),
        curve=_make_curve(),
        score=0.92,
        latitude_deg=51.47,
        longitude_deg=-0.4543,
        altitude_m=500.0,
    )
    assert match.icao24 == "abc123"
    assert match.callsign == "SKY123"
    assert match.timestamp_utc.tzinfo == timezone.utc
    assert match.timestamp_utc.hour == 10

    with pytest.raises(ValidationError):
        AircraftMatch(
            icao24="nothex",
            timestamp_utc=utc_now(),
            curve=_make_curve(),
            score=0.5,
        )

    with pytest.raises(ValidationError):
        AircraftMatch(
            icao24="abc123",
            timestamp_utc=utc_now(),
            curve=_make_curve(),
            score=0.5,
            latitude_deg=51.0,
        )
