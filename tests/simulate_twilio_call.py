#!/usr/bin/env python3
"""Stream the synthetic flyover WAV to /ws/audio as Twilio Media Streams JSON.

The fixture is sliced into 20 ms frames (160 samples at 8 kHz), encoded as
base64 G.711 μ-law, wrapped in Twilio ``media`` event JSON, and sent over a
WebSocket in real time.  Start the local server first, for example::

    skytrace stream --source ws --port 8000 --area-code 303
    python tests/simulate_twilio_call.py

By default it connects to ``ws://localhost:8000/ws/audio``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import soundfile as sf

try:  # Prefer the application's encoder when the package is installed.
    from skytrace.ingest.ws_server import encode_mulaw as _encode_mulaw
except Exception:  # pragma: no cover - standalone fallback
    _encode_mulaw = None  # type: ignore[assignment]

DEFAULT_AUDIO_PATH = Path(__file__).resolve().parent / "fixtures" / "flyover_telephony.wav"
DEFAULT_URL = "ws://localhost:8000/ws/audio"
TWILIO_SAMPLE_RATE = 8_000
TWILIO_FRAME_MS = 20
DEFAULT_STREAM_SID = "MZskytrace"


def encode_mulaw(samples: np.ndarray) -> bytes:
    """Encode float samples in [-1, 1] to G.711 μ-law bytes."""
    if _encode_mulaw is not None:
        return _encode_mulaw(np.asarray(samples, dtype=np.float64))

    arr = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    pcm = np.clip(np.round(arr * 32768.0), -32768, 32767).astype(np.int32)
    sign = np.where(pcm < 0, 0x80, 0)
    magnitude = np.minimum(np.abs(pcm), 32635) + 0x84
    exponent = np.clip(
        np.floor(np.log2(magnitude.astype(np.float64))).astype(np.int32) - 7,
        0,
        7,
    )
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return ((~(sign | (exponent << 4) | mantissa)) & 0xFF).astype(np.uint8).tobytes()


def load_telephony_audio(audio_path: Path | str) -> tuple[np.ndarray, int]:
    """Load a WAV file as mono float32 at 8 kHz."""
    path = Path(audio_path)
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sample_rate != TWILIO_SAMPLE_RATE:
        from scipy import signal

        divisor = math.gcd(int(sample_rate), TWILIO_SAMPLE_RATE)
        up = TWILIO_SAMPLE_RATE // divisor
        down = int(sample_rate) // divisor
        arr = signal.resample_poly(arr.astype(np.float64), up, down).astype(np.float32)
        sample_rate = TWILIO_SAMPLE_RATE
    return np.ascontiguousarray(arr, dtype=np.float32), int(sample_rate)


def iter_twilio_media_frames(
    samples: np.ndarray,
    *,
    sample_rate: int = TWILIO_SAMPLE_RATE,
    frame_ms: int = TWILIO_FRAME_MS,
    stream_sid: str = DEFAULT_STREAM_SID,
    start_sequence: int = 1,
) -> Iterator[dict[str, Any]]:
    """Yield Twilio ``media`` JSON frames for mono float samples."""
    frame_samples = int(round(sample_rate * frame_ms / 1000.0))
    if frame_samples <= 0:
        raise ValueError("frame_ms must span at least one sample")
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)

    sequence = int(start_sequence)
    for offset in range(0, arr.size, frame_samples):
        chunk = arr[offset : offset + frame_samples]
        if chunk.size < frame_samples:
            chunk = np.pad(chunk, (0, frame_samples - chunk.size))
        payload = base64.b64encode(encode_mulaw(chunk)).decode("ascii")
        timestamp_ms = (sequence - 1) * frame_ms
        yield {
            "event": "media",
            "sequenceNumber": str(sequence),
            "streamSid": stream_sid,
            "media": {
                "track": "inbound",
                "chunk": str(sequence - 1),
                "timestamp": str(timestamp_ms),
                "payload": payload,
            },
        }
        sequence += 1


def build_twilio_frames(
    audio_path: Path | str = DEFAULT_AUDIO_PATH,
    *,
    frame_ms: int = TWILIO_FRAME_MS,
    stream_sid: str = DEFAULT_STREAM_SID,
) -> list[dict[str, Any]]:
    """Return 20 ms base64 8 kHz μ-law Twilio ``media`` frames for a WAV."""
    samples, sample_rate = load_telephony_audio(audio_path)
    return list(
        iter_twilio_media_frames(
            samples,
            sample_rate=sample_rate,
            frame_ms=frame_ms,
            stream_sid=stream_sid,
        )
    )


# Common aliases for importers/tests.
build_media_frames = build_twilio_frames
frames_from_wav = build_twilio_frames


def _start_event(stream_sid: str) -> dict[str, Any]:
    return {
        "event": "start",
        "sequenceNumber": "1",
        "streamSid": stream_sid,
        "start": {
            "streamSid": stream_sid,
            "accountSid": "local",
            "callSid": "local",
            "tracks": ["inbound"],
            "mediaFormat": {
                "encoding": "audio/x-mulaw",
                "sampleRate": TWILIO_SAMPLE_RATE,
                "channels": 1,
            },
        },
    }


async def stream_twilio_call(
    audio_path: Path | str = DEFAULT_AUDIO_PATH,
    *,
    url: str = DEFAULT_URL,
    realtime: bool = True,
    frame_ms: int = TWILIO_FRAME_MS,
    stream_sid: str = DEFAULT_STREAM_SID,
    verbose: bool = True,
    drain_timeout_s: float = 2.0,
) -> list[dict[str, Any]]:
    """Stream a WAV as Twilio JSON media frames and return received updates."""
    import websockets
    from websockets.exceptions import ConnectionClosed

    frames = build_twilio_frames(
        audio_path,
        frame_ms=frame_ms,
        stream_sid=stream_sid,
    )
    updates: list[dict[str, Any]] = []

    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"event": "connected"}))
        await ws.send(json.dumps(_start_event(stream_sid)))

        async def receive_updates() -> None:
            try:
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue
                    try:
                        payload = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    updates.append(payload)
                    if verbose:
                        print(json.dumps(payload), flush=True)
            except ConnectionClosed:
                return

        receiver = asyncio.create_task(receive_updates())
        interval_s = (frame_ms / 1000.0) if realtime else 0.0
        start_time = time.monotonic()
        try:
            for index, frame in enumerate(frames):
                if interval_s > 0.0:
                    target = start_time + index * interval_s
                    delay = target - time.monotonic()
                    if delay > 0.0:
                        await asyncio.sleep(delay)
                await ws.send(json.dumps(frame))
            await ws.send(json.dumps({"event": "stop", "streamSid": stream_sid}))
            if drain_timeout_s > 0.0:
                try:
                    await asyncio.wait_for(receiver, timeout=drain_timeout_s)
                except asyncio.TimeoutError:
                    pass
        finally:
            if not receiver.done():
                receiver.cancel()
                try:
                    await receiver
                except (asyncio.CancelledError, ConnectionClosed):
                    pass
    return updates


async def _async_main(args: argparse.Namespace) -> int:
    url = args.url
    if args.area_code:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}area_code={args.area_code}"
    updates = await stream_twilio_call(
        args.audio,
        url=url,
        realtime=not args.fast,
        frame_ms=args.frame_ms,
        verbose=not args.quiet,
        drain_timeout_s=args.drain_timeout,
    )
    if args.quiet:
        print(f"streamed {len(build_twilio_frames(args.audio, frame_ms=args.frame_ms))} frames, "
              f"received {len(updates)} updates")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO_PATH,
                        help="Path to 8 kHz telephony WAV (default: synthetic fixture).")
    parser.add_argument("--url", default=DEFAULT_URL,
                        help=f"WebSocket ingest URL (default: {DEFAULT_URL}).")
    parser.add_argument("--frame-ms", type=int, default=TWILIO_FRAME_MS,
                        help="Twilio media frame duration in ms (default: 20).")
    parser.add_argument("--area-code", default=None,
                        help="Optional area_code query parameter to append to the URL.")
    parser.add_argument("--fast", action="store_true",
                        help="Send frames as fast as possible instead of real time.")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress received JSON update output.")
    parser.add_argument("--drain-timeout", type=float, default=2.0,
                        help="Seconds to wait for final server updates after sending.")
    args = parser.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
