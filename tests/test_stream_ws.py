"""Integration tests for live telephony WebSocket streaming."""

from __future__ import annotations

import base64
from pathlib import Path

from datetime import datetime, timezone

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from generate_synthetic_audio import generate_flyover_wavs
from mock_provider import MockProvider, build_mock_provider
from skytrace.ingest.ring_buffer import DEFAULT_HOP_S, DEFAULT_SAMPLE_RATE, DEFAULT_WINDOW_S, RingBuffer
from skytrace.ingest.ws_server import create_app, decode_mulaw, encode_mulaw

DENVER_LAT = 39.7392
DENVER_LON = -104.9903


def _mock_provider(duration_s: float = 10.0) -> MockProvider:
    return build_mock_provider(
        receiver_latitude_deg=DENVER_LAT,
        receiver_longitude_deg=DENVER_LON,
        reference_time_utc=datetime.now(timezone.utc),
        duration_s=duration_s,
    )


@pytest.fixture(scope="module")
def telephony_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate the synthetic 10 s telephony flyover WAV for these tests."""
    output_dir = tmp_path_factory.mktemp("flyover")
    _wideband, telephony = generate_flyover_wavs(output_dir)
    return telephony


def test_ring_buffer_yields_overlapping_windows_at_16khz() -> None:
    buffer = RingBuffer()
    assert buffer.sample_rate == DEFAULT_SAMPLE_RATE == 16_000
    assert buffer.window_s == DEFAULT_WINDOW_S == 8.0
    assert buffer.hop_s == DEFAULT_HOP_S == 2.0

    sample_rate = 16_000
    block = np.zeros(int(0.5 * sample_rate), dtype=np.float32)
    emitted = []
    for _ in range(20):  # 10 seconds of audio
        emitted.extend(buffer.push(block))

    assert len(emitted) == 2
    assert emitted[1].timestamp_utc > emitted[0].timestamp_utc
    assert (emitted[1].timestamp_utc - emitted[0].timestamp_utc).total_seconds() == pytest.approx(2.0)
    assert all(chunk.sample_rate == 16_000 for chunk in emitted)
    assert all(chunk.mode == "telephony" for chunk in emitted)
    assert all(chunk.num_samples == 128_000 for chunk in emitted)
    assert all(chunk.duration_s == pytest.approx(8.0) for chunk in emitted)


def test_create_app_defaults_to_adsblol_or_env(monkeypatch) -> None:
    monkeypatch.delenv("SKYTRACE_PROVIDER", raising=False)
    application = create_app(area_code="303")
    assert application.state.stream_settings.provider_name == "adsblol"
    monkeypatch.setenv("SKYTRACE_PROVIDER", "opensky")
    application = create_app(area_code="303")
    assert application.state.stream_settings.provider_name == "opensky"
    with pytest.raises(ValueError):
        create_app(area_code="303", provider_name="mock")


def test_ws_audio_streams_synthetic_telephony_flyover_live(
    telephony_wav: Path,
) -> None:
    samples, sample_rate = sf.read(str(telephony_wav), dtype="int16")
    assert sample_rate == 8_000
    assert samples.ndim == 1
    chunk_samples = int(round(0.2 * sample_rate))  # 200 ms chunks

    application = create_app(area_code="303", provider=_mock_provider())
    updates: list[dict] = []
    with TestClient(application) as client:
        with client.websocket_connect(f"/ws/audio?sample_rate={sample_rate}") as ws:
            for start in range(0, samples.shape[0], chunk_samples):
                chunk = samples[start : start + chunk_samples]
                if chunk.size == 0:
                    continue
                ws.send_bytes(np.asarray(chunk, dtype="<i2").tobytes())
            # 10 s of audio at an 8 s window / 2 s hop produces two updates.
            for _ in range(2):
                updates.append(ws.receive_json())

    assert len(updates) >= 1
    detected = [
        update
        for update in updates
        if update["status"] == "ok" and update.get("candidates")
    ]
    assert detected, updates
    best = detected[0]["candidates"][0]
    assert best["icao24"] == "abc001"
    assert best["callsign"] == "SKY1"
    assert best["probability"] > 0.5
    assert detected[0]["curve"]["confidence"] > 0.5
    # The live curve shows a real Doppler S-curve (approach then recede).
    assert detected[0]["curve"]["start_relative_shift"] > 0.0
    assert detected[0]["curve"]["end_relative_shift"] < 0.0


def test_ws_audio_accepts_twilio_style_base64_mulaw_frames(
    telephony_wav: Path,
) -> None:
    samples, sample_rate = sf.read(str(telephony_wav), dtype="float32")
    # Keep this smoke test fast while still exceeding the 8 s window.
    cut = int(8.4 * sample_rate)
    samples = samples[:cut]
    chunk_samples = int(0.2 * sample_rate)  # 200 ms batches for this smoke test

    application = create_app(area_code="303", provider=_mock_provider())
    with TestClient(application) as client:
        with client.websocket_connect(f"/ws/audio?sample_rate={sample_rate}") as ws:
            ws.send_json(
                {
                    "event": "start",
                    "start": {
                        "mediaFormat": {
                            "encoding": "audio/x-mulaw",
                            "sampleRate": sample_rate,
                        }
                    },
                }
            )
            for start in range(0, samples.shape[0], chunk_samples):
                chunk = samples[start : start + chunk_samples]
                if chunk.size == 0:
                    continue
                payload = base64.b64encode(encode_mulaw(chunk)).decode("ascii")
                ws.send_json({"event": "media", "media": {"payload": payload}})
            update = ws.receive_json()

    assert update["status"] == "ok"
    assert update["candidates"][0]["icao24"] == "abc001"


def test_ws_audio_with_no_adsb_flights_stays_listening(
    telephony_wav: Path,
) -> None:
    samples, sample_rate = sf.read(str(telephony_wav), dtype="int16")
    samples = samples[: int(8.4 * sample_rate)]
    chunk_samples = int(0.2 * sample_rate)

    application = create_app(area_code="303", provider=MockProvider(tracks=[]))
    with TestClient(application) as client:
        with client.websocket_connect(f"/ws/audio?sample_rate={sample_rate}") as ws:
            for start in range(0, samples.shape[0], chunk_samples):
                chunk = samples[start : start + chunk_samples]
                if chunk.size == 0:
                    continue
                ws.send_bytes(np.asarray(chunk, dtype="<i2").tobytes())
            update = ws.receive_json()

    assert update["status"] == "listening"
    assert update["candidates"] == []
    assert update["top_candidate"] is None
    assert update["message"] == "Listening / Waiting for aircraft..."
    assert update["curve"]["confidence"] > 0.5


def test_mulaw_decode_roundtrip_is_reasonable() -> None:
    times = np.arange(800, dtype=np.float64) / 8000.0
    original = (0.5 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    decoded = decode_mulaw(encode_mulaw(original))
    assert decoded.shape == original.shape
    assert float(np.sqrt(np.mean((decoded - original) ** 2))) < 0.05
