"""Command-line interface for skytrace-audio."""

from __future__ import annotations

import json
import queue
import threading
import time
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from skytrace import __version__
from skytrace.adsb import (
    AdsbProvider,
    create_provider,
    normalize_provider_name,
)
from skytrace.adsb.priors import (
    DEFAULT_RADIUS_KM,
    lookup_region,
    resolve_search_bbox,
)
from skytrace.analysis import (
    DEFAULT_RECEIVER_LATITUDE_DEG,
    DEFAULT_RECEIVER_LONGITUDE_DEG,
    bbox_for_receiver,
    build_candidate_rows,
)
from skytrace.dsp import process_chunk
from skytrace.ingest.file_loader import load_audio_file, parse_utc_timestamp
from skytrace.ingest.live_device import LiveDeviceStream, print_input_devices
from skytrace.matcher import rank_candidates
from skytrace.models import AudioChunk, AudioMode

__all__ = ["app"]

app = typer.Typer(
    name="skytrace",
    help="Geolocate aircraft from audio Doppler shifts matched against ADS-B data.",
    no_args_is_help=True,
    add_completion=False,
)


class ProviderName(str, Enum):
    """Available live ADS-B data providers."""

    adsblol = "adsblol"
    opensky = "opensky"


class StreamSource(str, Enum):
    """Live audio input source."""

    device = "device"
    ws = "ws"


# Compatibility alias for analysis helper used by earlier callers.
_build_candidate_rows = build_candidate_rows


def _resolve_provider_name(provider: ProviderName | str | None) -> str:
    value = provider.value if isinstance(provider, ProviderName) else provider
    return normalize_provider_name(value)


def _create_provider(provider_name: ProviderName | str | None) -> AdsbProvider:
    return create_provider(_resolve_provider_name(provider_name))


def _render_table(
    rows: list[dict[str, Any]],
    console: Console,
    *,
    title: str = "Top Candidate Aircraft",
) -> None:
    if not rows:
        console.print("[yellow]No candidate aircraft found.[/yellow]")
        return

    table = Table(
        title=title,
        header_style="bold cyan",
        show_lines=False,
    )
    table.add_column("ICAO24", no_wrap=True)
    table.add_column("Callsign", no_wrap=True)
    table.add_column("Probability", justify="right", no_wrap=True)
    table.add_column("Distance (km)", justify="right", no_wrap=True)
    table.add_column("TCA offset (s)", justify="right", no_wrap=True)

    for row in rows:
        callsign = row["callsign"] if row["callsign"] else "-"
        table.add_row(
            str(row["icao24"]),
            str(callsign),
            f"{row['probability']:.3f}",
            f"{row['distance_km']:.2f}",
            f"{row['tca_offset_s']:.2f}",
        )
    console.print(table)


def _render_device_table(devices: list[Any], console: Console) -> None:
    if not devices:
        console.print("[yellow]No audio input devices found.[/yellow]")
        return
    table = Table(title="Audio Input Devices", header_style="bold cyan")
    table.add_column("Index", justify="right", no_wrap=True)
    table.add_column("Name", no_wrap=False)
    table.add_column("Inputs", justify="right", no_wrap=True)
    table.add_column("Default rate", justify="right", no_wrap=True)
    table.add_column("Host API", no_wrap=False)
    table.add_column("Virtual", no_wrap=True)
    for device in devices:
        table.add_row(
            str(device.index),
            str(device.name),
            str(device.max_input_channels),
            f"{device.default_sample_rate:.0f}",
            str(device.host_api),
            "yes" if device.is_virtual else "",
        )
    console.print(table)


class _StreamingLinearResampler:
    """Stateful linear resampler for fixed-rate live audio blocks."""

    def __init__(self, source_rate: int, target_rate: int) -> None:
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError("sample rates must be positive")
        self.source_rate = int(source_rate)
        self.target_rate = int(target_rate)
        self._ratio = self.source_rate / float(self.target_rate)
        self._leftover = np.empty(0, dtype=np.float32)
        self._position = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(samples, dtype=np.float32)
        if not arr.size:
            return np.empty(0, dtype=np.float32)
        if self.source_rate == self.target_rate:
            self._leftover = np.empty(0, dtype=np.float32)
            self._position = 0.0
            return arr

        data = np.concatenate((self._leftover, arr))
        out: list[float] = []
        position = self._position
        while position + 1.0 < data.size:
            index = int(position)
            fraction = position - index
            out.append(
                float(data[index]) * (1.0 - fraction)
                + float(data[index + 1]) * fraction
            )
            position += self._ratio
        drop = min(int(position), data.size)
        self._leftover = np.ascontiguousarray(data[drop:], dtype=np.float32)
        self._position = position - drop
        return np.asarray(out, dtype=np.float32)


class _PCM16Encoder:
    """Convert captured mono float samples into 16 kHz PCM16 little-endian bytes."""

    def __init__(self, source_rate: int, target_rate: int = 16_000) -> None:
        self.source_rate = int(source_rate)
        self.target_rate = int(target_rate)
        self._resampler = (
            _StreamingLinearResampler(self.source_rate, self.target_rate)
            if self.source_rate != self.target_rate
            else None
        )

    def encode(self, samples: Any) -> bytes:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim > 1:
            arr = arr.astype(np.float32, copy=False).mean(axis=1)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if self._resampler is not None:
            arr = self._resampler.process(arr)
        if not arr.size:
            return b""
        clipped = np.clip(arr, -1.0, 1.0)
        scaled = np.where(clipped < 0.0, clipped * 32768.0, clipped * 32767.0)
        pcm = np.rint(scaled).astype("<i2", copy=False)
        return pcm.tobytes()


def _resolve_connect_host(host: str) -> str:
    cleaned = (host or "").strip()
    if cleaned in ("", "0.0.0.0", "::", "[::]"):
        return "127.0.0.1"
    return cleaned


def _resolve_display_host(host: str) -> str:
    cleaned = (host or "").strip()
    if cleaned in ("", "0.0.0.0", "::", "[::]", "127.0.0.1"):
        return "localhost"
    return cleaned


def _build_ws_audio_url(
    ws_url: str,
    *,
    area_code: str | None = None,
    provider_name: str | None = None,
) -> str:
    raw = str(ws_url).strip()
    if not raw:
        raise ValueError("--ws-url must not be blank")
    parts = urlsplit(raw)
    if parts.scheme.lower() not in ("ws", "wss"):
        raise ValueError("--ws-url must start with ws:// or wss://")
    if not parts.netloc:
        raise ValueError(f"invalid --ws-url: {ws_url!r}")
    path = parts.path
    if not path or path == "/":
        path = "/ws/audio"
    params = dict(parse_qsl(parts.query, keep_blank_values=True))
    # Device capture is forwarded as 16 kHz PCM16 binary frames.
    params["sample_rate"] = "16000"
    if area_code is not None and str(area_code).strip():
        params.setdefault("area_code", str(area_code).strip())
    if provider_name:
        params.setdefault("provider", str(provider_name).strip().lower())
    return urlunsplit((parts.scheme, parts.netloc, path, urlencode(params), ""))


def _start_inprocess_server(
    application: Any,
    host: str,
    port: int,
) -> tuple[Any, threading.Thread]:
    config = uvicorn.Config(application, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run,
        name="skytrace-map-server",
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 15.0
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        server.should_exit = True
        if thread.is_alive():
            thread.join(timeout=5.0)
        raise RuntimeError(f"failed to start /map server on {host}:{port}")
    return server, thread


def _stop_inprocess_server(
    server: Any | None,
    thread: threading.Thread | None,
) -> None:
    if server is not None:
        server.should_exit = True
    if thread is not None and thread.is_alive():
        thread.join(timeout=5.0)


def _render_stream_update(payload: Any, console: Console) -> None:
    if not isinstance(payload, dict):
        if isinstance(payload, bytes):
            text = payload.decode("utf-8", errors="replace")
        else:
            text = str(payload)
        if text.strip():
            console.print(text.strip())
        return

    status = str(payload.get("status") or "").lower()
    raw_curve = payload.get("curve")
    curve = raw_curve if isinstance(raw_curve, dict) else {}
    candidates = (
        payload.get("candidates")
        or payload.get("detections")
        or payload.get("matches")
        or []
    )
    if status == "ok":
        bits: list[str] = []
        timestamp = payload.get("timestamp_utc") or payload.get("window_end_utc")
        if timestamp:
            bits.append(f"[bold]Window:[/bold] {timestamp}")
        duration = curve.get("duration_s") or payload.get("window_duration_s")
        if duration is not None:
            try:
                bits.append(f"[bold]Duration:[/bold] {float(duration):.1f}s")
            except (TypeError, ValueError):
                pass
        confidence = curve.get("confidence")
        if confidence is not None:
            try:
                bits.append(f"[bold]Confidence:[/bold] {float(confidence):.2f}")
            except (TypeError, ValueError):
                pass
        if bits:
            console.print("  ".join(bits))
        _render_table(list(candidates), console)
        return
    message = payload.get("message") or status or "listening"
    console.print(f"[dim]{message}[/dim]")


def _forward_device_audio_to_ws(
    *,
    ws_url: str,
    device_index: int | None,
    sample_rate: int,
    window_s: float,
    hop_s: float,
    mode: AudioMode,
    console: Console,
) -> None:
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect as ws_connect

    encoder = _PCM16Encoder(source_rate=sample_rate, target_rate=16_000)
    audio_queue: queue.Queue[bytes] = queue.Queue()

    def on_audio(samples: np.ndarray, rate: int) -> None:
        try:
            encoded = encoder.encode(samples)
            if encoded:
                audio_queue.put_nowait(encoded)
        except Exception:  # pragma: no cover - keep capture callback safe
            pass

    source_id = (
        f"device:{device_index}" if device_index is not None else "device:default"
    )
    stream_capture = LiveDeviceStream(
        device_index=device_index,
        sample_rate=sample_rate,
        window_s=window_s,
        hop_s=hop_s,
        mode=mode,
        source_id=source_id,
        on_audio=on_audio,
        queue_windows=False,
    )
    with ws_connect(ws_url, open_timeout=15, close_timeout=2) as websocket:
        console.print(f"[bold]Forwarding 16 kHz PCM16 audio to:[/bold] {ws_url}")
        with stream_capture:
            while True:
                try:
                    payload = audio_queue.get(timeout=0.05)
                except queue.Empty:
                    payload = None
                if payload:
                    websocket.send(payload)
                while True:
                    try:
                        pending = audio_queue.get_nowait()
                    except queue.Empty:
                        break
                    websocket.send(pending)
                try:
                    raw_message = websocket.recv(timeout=0.01)
                except TimeoutError:
                    continue
                except ConnectionClosed:
                    raise
                try:
                    decoded = json.loads(raw_message)
                except (TypeError, ValueError):
                    decoded = raw_message
                _render_stream_update(decoded, console)


def _resolve_stream_location(
    area_code: str | None,
) -> tuple[float, float, float, str]:
    if area_code is None or not str(area_code).strip():
        return (
            DEFAULT_RECEIVER_LATITUDE_DEG,
            DEFAULT_RECEIVER_LONGITUDE_DEG,
            DEFAULT_RADIUS_KM,
            "default receiver",
        )
    entry = lookup_region(str(area_code).strip())
    if entry is None:
        raise ValueError(f"unknown area code: {area_code!r}")
    return entry.latitude, entry.longitude, entry.radius_km, entry.name


@app.callback()
def main() -> None:
    """Skytrace audio Doppler geolocation."""


@app.command()
def version() -> None:
    """Print the installed skytrace-audio version."""
    Console().print(f"skytrace-audio {__version__}")


@app.command()
def analyze(
    audio_path: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to the recorded mono audio file (WAV).",
    ),
    timestamp: str = typer.Option(
        ...,
        "--timestamp",
        help="Capture start time as an ISO-8601 UTC timestamp (e.g. 2026-12-21T12:00:00Z).",
    ),
    lat: float | None = typer.Option(
        None,
        "--lat",
        help="Receiver latitude in degrees (required with --lon for online providers).",
    ),
    lon: float | None = typer.Option(
        None,
        "--lon",
        help="Receiver longitude in degrees (required with --lat for online providers).",
    ),
    radius_km: float = typer.Option(
        DEFAULT_RADIUS_KM,
        "--radius-km",
        min=0.001,
        help="ADS-B search radius around the receiver in kilometres.",
    ),
    telephony_mode: bool = typer.Option(
        False,
        "--telephony-mode",
        help="Treat the recording as 300-3400 Hz telephony audio.",
    ),
    provider: ProviderName | None = typer.Option(
        None,
        "--provider",
        case_sensitive=False,
        help="ADS-B provider: adsblol (default) or opensky. Defaults to SKYTRACE_PROVIDER when set.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON instead of a Rich table.",
    ),
) -> None:
    """Analyze an audio recording and rank candidate aircraft."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        reference_time_utc = parse_utc_timestamp(timestamp)
        provider_name = _resolve_provider_name(provider)

        has_lat = lat is not None
        has_lon = lon is not None
        if has_lat != has_lon:
            raise ValueError("--lat and --lon must be provided together")
        if not (has_lat and has_lon):
            raise ValueError(
                f"--lat and --lon are required for ADS-B provider {provider_name!r}"
            )
        receiver_latitude_deg = float(lat)  # type: ignore[arg-type]
        receiver_longitude_deg = float(lon)  # type: ignore[arg-type]

        bbox = bbox_for_receiver(
            receiver_latitude_deg,
            receiver_longitude_deg,
            radius_km,
        )

        chunk: AudioChunk = load_audio_file(
            audio_path,
            timestamp_utc=reference_time_utc,
            mode="telephony" if telephony_mode else "wideband",
        )
        curve = process_chunk(chunk)

        adsb_provider = _create_provider(provider_name)
        with adsb_provider:
            tracks = adsb_provider.fetch_tracks(
                bbox,
                start_time=reference_time_utc,
                end_time=reference_time_utc + timedelta(seconds=chunk.duration_s),
            )
        results = rank_candidates(
            curve,
            tracks,
            receiver_latitude_deg=receiver_latitude_deg,
            receiver_longitude_deg=receiver_longitude_deg,
            reference_time_utc=reference_time_utc,
        )
        rows = build_candidate_rows(
            results,
            curve,
            reference_time_utc=reference_time_utc,
            receiver_latitude_deg=receiver_latitude_deg,
            receiver_longitude_deg=receiver_longitude_deg,
        )
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a clean CLI error
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        payload = {
            "audio_path": str(audio_path),
            "timestamp_utc": reference_time_utc.isoformat(),
            "provider": provider_name,
            "mode": chunk.mode,
            "receiver": {
                "latitude_deg": receiver_latitude_deg,
                "longitude_deg": receiver_longitude_deg,
                "radius_km": float(radius_km),
            },
            "curve": {
                "confidence": float(curve.confidence),
                "duration_s": float(curve.duration_s),
                "min_freq_hz": float(curve.min_freq_hz),
                "max_freq_hz": float(curve.max_freq_hz),
            },
            "candidates": rows,
        }
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
        return

    console.print(
        f"[bold]Audio:[/bold] {audio_path.name}  "
        f"[bold]Timestamp:[/bold] {reference_time_utc.isoformat()}  "
        f"[bold]Mode:[/bold] {chunk.mode}  "
        f"[bold]Provider:[/bold] {provider_name}"
    )
    _render_table(rows, console)


@app.command()
def stream(
    source: StreamSource = typer.Option(
        StreamSource.device,
        "--source",
        case_sensitive=False,
        help="Live input source: local audio device or WebSocket ingest server.",
    ),
    device_index: int | None = typer.Option(
        None,
        "--device-index",
        min=0,
        help="Local sound device index for --source device.",
    ),
    area_code: str = typer.Option(
        "303",
        "--area-code",
        help="Phone area code prior used to locate the receiver.",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        min=1,
        max=65535,
        help="Listening port for --source ws or the in-process /map server.",
    ),
    list_devices: bool = typer.Option(
        False,
        "--list-devices",
        help="List available local input devices (PipeWire/Pulse/VB-Cable/BlackHole) and exit.",
    ),
    host: str = typer.Option(
        "0.0.0.0",
        "--host",
        help="Bind address for --source ws or the in-process /map server.",
    ),
    provider: ProviderName | None = typer.Option(
        None,
        "--provider",
        case_sensitive=False,
        help="ADS-B provider: adsblol (default) or opensky. Defaults to SKYTRACE_PROVIDER when set.",
    ),
    window_s: float = typer.Option(
        8.0,
        "--window-s",
        min=0.1,
        help="Rolling analysis window length in seconds.",
    ),
    hop_s: float = typer.Option(
        2.0,
        "--hop-s",
        min=0.1,
        help="Advance between rolling windows in seconds.",
    ),
    sample_rate: int = typer.Option(
        16_000,
        "--sample-rate",
        min=8_000,
        help="Capture sample rate for --source device (resampled to 16 kHz).",
    ),
    telephony_mode: bool = typer.Option(
        True,
        "--telephony-mode/--no-telephony-mode",
        help="Treat captured audio as 300-3400 Hz telephony audio (default).",
    ),
    ws_url: str | None = typer.Option(
        None,
        "--ws-url",
        help=(
            "Forward --source device audio (16 kHz PCM16) to a running /ws/audio "
            "endpoint, e.g. ws://localhost:8000/ws/audio. If omitted, serve /map "
            "in-process and feed it directly."
        ),
    ),
) -> None:
    """Run live telephony stream analysis from a device or WebSocket server."""
    console = Console()
    err_console = Console(stderr=True)

    if list_devices:
        try:
            print_input_devices(console)
        except Exception as exc:  # noqa: BLE001
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        return

    if hop_s > window_s:
        err_console.print("[red]Error:[/red] --hop-s must not exceed --window-s")
        raise typer.Exit(code=1)

    mode: AudioMode = "telephony" if telephony_mode else "wideband"
    try:
        provider_name = _resolve_provider_name(provider)
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if source is StreamSource.ws:
        try:
            from skytrace.ingest.ws_server import create_app

            application = create_app(
                area_code=area_code,
                provider_name=provider_name,
                window_s=window_s,
                hop_s=hop_s,
                sample_rate=16_000,
                mode=mode,
            )
        except Exception as exc:  # noqa: BLE001
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        console.print(
            f"[bold]WebSocket ingest:[/bold] ws://{host}:{port}/ws/audio  "
            f"[bold]Area code:[/bold] {area_code}  "
            f"[bold]Provider:[/bold] {provider_name}"
        )
        uvicorn.run(application, host=host, port=port)
        return

    server: Any | None = None
    server_thread: threading.Thread | None = None
    try:
        resolve_search_bbox(area_code=area_code)
        if ws_url:
            target_ws_url = _build_ws_audio_url(
                ws_url,
                area_code=area_code,
                provider_name=provider_name if provider is not None else None,
            )
        else:
            from skytrace.ingest.ws_server import create_app

            application = create_app(
                area_code=area_code,
                provider_name=provider_name,
                window_s=window_s,
                hop_s=hop_s,
                sample_rate=16_000,
                mode=mode,
            )
            server, server_thread = _start_inprocess_server(application, host, port)
            connect_host = _resolve_connect_host(host)
            display_host = _resolve_display_host(host)
            target_ws_url = _build_ws_audio_url(
                f"ws://{connect_host}:{port}/ws/audio",
                area_code=area_code,
                provider_name=provider_name,
            )
            console.print(
                f"[bold]Live map:[/bold] http://{display_host}:{port}/map  "
                f"[bold]Area code:[/bold] {area_code}  "
                f"[bold]Provider:[/bold] {provider_name}"
            )
        _forward_device_audio_to_ws(
            ws_url=target_ws_url,
            device_index=device_index,
            sample_rate=sample_rate,
            window_s=window_s,
            hop_s=hop_s,
            mode=mode,
            console=console,
        )
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped live stream.[/dim]")
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a clean CLI error
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        _stop_inprocess_server(server, server_thread)


if __name__ == "__main__":
    app()
