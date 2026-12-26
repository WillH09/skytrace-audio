"""Command-line interface for skytrace-audio."""

from __future__ import annotations

import json
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import Any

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
from skytrace.adsb.priors import DEFAULT_RADIUS_KM, resolve_search_bbox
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
from skytrace.models import AudioChunk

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
        help="Listening port for --source ws.",
    ),
    list_devices: bool = typer.Option(
        False,
        "--list-devices",
        help="List available local input devices (PipeWire/Pulse/VB-Cable/BlackHole) and exit.",
    ),
    host: str = typer.Option(
        "0.0.0.0",
        "--host",
        help="Bind address for --source ws.",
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

    try:
        box = resolve_search_bbox(area_code=area_code)
        receiver_latitude_deg = float(box.center_lat)
        receiver_longitude_deg = float(box.center_lon)
        stream_capture = LiveDeviceStream(
            device_index=device_index,
            sample_rate=sample_rate,
            window_s=window_s,
            hop_s=hop_s,
            mode="telephony",
            source_id=(
                f"device:{device_index}" if device_index is not None else "device:default"
            ),
        )
        with stream_capture:
            with _create_provider(provider_name) as adsb_provider:
                for chunk in stream_capture.iter_windows():
                    curve = process_chunk(chunk)
                    fetch_start = chunk.timestamp_utc
                    fetch_end = chunk.timestamp_utc + timedelta(seconds=chunk.duration_s)
                    tracks = adsb_provider.fetch_tracks(
                        box,
                        start_time=fetch_start,
                        end_time=fetch_end,
                    )
                    results = rank_candidates(
                        curve,
                        tracks,
                        receiver_latitude_deg=receiver_latitude_deg,
                        receiver_longitude_deg=receiver_longitude_deg,
                        reference_time_utc=chunk.timestamp_utc,
                    )
                    rows = _build_candidate_rows(
                        results,
                        curve,
                        reference_time_utc=chunk.timestamp_utc,
                        receiver_latitude_deg=receiver_latitude_deg,
                        receiver_longitude_deg=receiver_longitude_deg,
                    )
                    console.print(
                        f"[bold]Window:[/bold] {chunk.timestamp_utc.isoformat()}  "
                        f"[bold]Duration:[/bold] {chunk.duration_s:.1f}s  "
                        f"[bold]Confidence:[/bold] {curve.confidence:.2f}"
                    )
                    _render_table(rows, console)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped live stream.[/dim]")
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a clean CLI error
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
