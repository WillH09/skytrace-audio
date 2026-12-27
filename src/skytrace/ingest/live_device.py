"""Local sound-device capture for virtual audio cables and loopbacks.

The wrapper listens to a local input device (PipeWire/PulseAudio monitor,
VB-Cable, BlackHole, etc.) with ``sounddevice``, pushes captured audio into a
:class:`~skytrace.ingest.ring_buffer.RingBuffer`, and exposes completed
overlapping windows to the DSP pipeline.  ``python -m
skytrace.ingest.live_device --list-devices`` prints available input devices.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np

from skytrace.ingest.ring_buffer import (
    DEFAULT_HOP_S,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_WINDOW_S,
    RingBuffer,
)
from skytrace.models import AudioChunk, AudioMode, utc_now

try:  # pragma: no cover - import failure is environment-specific
    import sounddevice as sd
except Exception as exc:  # pragma: no cover
    sd = None  # type: ignore[assignment]
    _SD_IMPORT_ERROR: Exception | None = exc
else:
    _SD_IMPORT_ERROR = None


VIRTUAL_DEVICE_HINTS = (
    "pipewire",
    "pulse",
    "pulseaudio",
    "monitor",
    "loopback",
    "virtual",
    "vb-audio",
    "vb cable",
    "vb-cable",
    "cable",
    "blackhole",
    "soundflower",
    "snd-aloop",
)


def is_virtual_device_name(name: str) -> bool:
    """Return whether a device name looks like a virtual/loopback device."""
    lowered = str(name).lower()
    return any(hint in lowered for hint in VIRTUAL_DEVICE_HINTS)


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Description of one local audio device."""

    index: int
    name: str
    host_api: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    default_input: bool = False

    @property
    def is_input(self) -> bool:
        return self.max_input_channels > 0

    @property
    def hostapi(self) -> str:
        """Alias for :attr:`host_api`."""
        return self.host_api

    @property
    def default_sample_rate(self) -> float:
        """Alias for :attr:`default_samplerate`."""
        return self.default_samplerate

    @property
    def is_virtual(self) -> bool:
        """Whether this looks like a virtual/loopback input device."""
        return is_virtual_device_name(self.name)


def _require_sounddevice() -> Any:
    if sd is None:  # pragma: no cover
        raise RuntimeError(
            "sounddevice/PortAudio is unavailable; install libportaudio2 and "
            "sounddevice to capture local audio devices"
        ) from _SD_IMPORT_ERROR
    return sd


def list_input_devices() -> list[AudioDeviceInfo]:
    """Return all devices that expose at least one input channel."""
    module = _require_sounddevice()
    devices = module.query_devices()
    hostapis = module.query_hostapis()

    default_input: int | None = None
    try:
        default_device = module.default.device
        if isinstance(default_device, (tuple, list)) and default_device:
            default_input = int(default_device[0]) if default_device[0] is not None else None
        elif isinstance(default_device, int):
            default_input = default_device
    except Exception:  # pragma: no cover - defensive
        default_input = None

    result: list[AudioDeviceInfo] = []
    for index, raw in enumerate(devices):
        max_in = int(raw.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        host_index = raw.get("hostapi")
        host_name = ""
        try:
            if host_index is not None and int(host_index) < len(hostapis):
                host_name = str(hostapis[int(host_index)].get("name", ""))
        except Exception:  # pragma: no cover
            host_name = ""
        result.append(
            AudioDeviceInfo(
                index=index,
                name=str(raw.get("name", f"device-{index}")),
                host_api=host_name,
                max_input_channels=max_in,
                max_output_channels=int(raw.get("max_output_channels", 0)),
                default_samplerate=float(raw.get("default_samplerate", 0.0)),
                default_input=(default_input == index),
            )
        )
    return result


# Convenient aliases.
list_devices = list_input_devices
get_input_devices = list_input_devices


def print_input_devices(console: Any | None = None) -> list[AudioDeviceInfo]:
    """Print available input devices and return the device list."""
    devices = list_input_devices()
    if console is None:
        if not devices:
            print("No audio input devices found.")
            return devices
        for device in devices:
            marker = "*" if device.default_input else " "
            virtual = " virtual" if device.is_virtual else ""
            print(
                f"{marker} {device.index:>2}: {device.name} "
                f"[{device.host_api}] inputs={device.max_input_channels} "
                f"default_sr={device.default_samplerate:.0f}{virtual}"
            )
        return devices

    from rich.table import Table

    if not devices:
        console.print("[yellow]No audio input devices found.[/yellow]")
        return devices

    table = Table(title="Audio Input Devices", header_style="bold cyan")
    table.add_column("Idx", justify="right", no_wrap=True)
    table.add_column("Default", no_wrap=True)
    table.add_column("Name", no_wrap=False)
    table.add_column("Host API", no_wrap=True)
    table.add_column("Ch", justify="right", no_wrap=True)
    table.add_column("Rate (Hz)", justify="right", no_wrap=True)
    for device in devices:
        table.add_row(
            str(device.index),
            "*" if device.default_input else "",
            f"{device.name} (virtual)" if device.is_virtual else device.name,
            device.host_api,
            str(device.max_input_channels),
            f"{device.default_samplerate:.0f}",
        )
    console.print(table)
    return devices


# Alias preserving the intuitive name.
print_devices = print_input_devices


class LiveDeviceStream:
    """Capture a local virtual audio device into overlapping window chunks."""

    def __init__(
        self,
        device_index: int | None = None,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = 1,
        block_duration_s: float = 0.2,
        window_s: float = DEFAULT_WINDOW_S,
        hop_s: float = DEFAULT_HOP_S,
        mode: AudioMode = "telephony",
        source_id: str | None = None,
        ring_buffer: RingBuffer | None = None,
        on_audio: Callable[[np.ndarray, int], None] | None = None,
        on_status: Callable[[Any], None] | None = None,
        queue_windows: bool = True,
    ) -> None:
        if channels < 1:
            raise ValueError("channels must be at least 1")
        if block_duration_s <= 0.0:
            raise ValueError("block_duration_s must be positive")
        self.device_index = device_index
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.blocksize = max(1, int(round(self.sample_rate * block_duration_s)))
        self.on_audio = on_audio
        self.on_status = on_status
        self.queue_windows = bool(queue_windows)
        self.source_id = source_id or (
            f"device:{device_index}" if device_index is not None else "device:default"
        )
        self.buffer = ring_buffer or RingBuffer(
            sample_rate=DEFAULT_SAMPLE_RATE,
            window_s=window_s,
            hop_s=hop_s,
            mode=mode,
            source_id=self.source_id,
        )
        self._queue: queue.Queue[AudioChunk] = queue.Queue()
        self._stream: Any | None = None
        self._stop_event = threading.Event()
        self._callback_error: Exception | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._stream is not None and not self._stop_event.is_set()

    @property
    def is_active(self) -> bool:
        return self.is_running

    @property
    def active(self) -> bool:
        return self.is_running

    @property
    def callback_error(self) -> Exception | None:
        return self._callback_error

    def _callback(
        self,
        indata: Any,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        if status and self.on_status is not None:
            try:
                self.on_status(status)
            except Exception:
                pass
        try:
            data = np.asarray(indata)
            if data.ndim == 0:
                samples = data.reshape(1)
            elif data.ndim == 1:
                samples = data
            else:
                samples = data.astype(np.float32, copy=False).mean(axis=1)
            samples = np.ascontiguousarray(samples, dtype=np.float32)
            windows = self.buffer.push(
                samples,
                sample_rate=self.sample_rate,
                timestamp_utc=utc_now(),
            )
            if self.queue_windows:
                for window in windows:
                    self._queue.put_nowait(window)
            if self.on_audio is not None:
                self.on_audio(samples, self.sample_rate)
        except Exception as exc:  # pragma: no cover - callback safety
            self._callback_error = exc

    def start(self) -> "LiveDeviceStream":
        """Open and start the underlying sounddevice input stream."""
        module = _require_sounddevice()
        with self._lock:
            if self._stream is not None:
                return self
            self._stop_event.clear()
            self._callback_error = None
            stream = module.InputStream(
                device=self.device_index,
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._callback,
            )
            stream.start()
            self._stream = stream
        return self

    def stop(self) -> None:
        """Stop and close the underlying input stream."""
        self._stop_event.set()
        with self._lock:
            stream = self._stream
            self._stream = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "LiveDeviceStream":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def read_window(self, timeout: float | None = None) -> AudioChunk | None:
        """Return the next completed window, or ``None`` if not ready."""
        if self._callback_error is not None:
            raise self._callback_error
        try:
            return self._queue.get(timeout=timeout) if timeout is not None else self._queue.get_nowait()
        except queue.Empty:
            return None

    # Alias.
    get_window = read_window

    def iter_windows(self, timeout: float = 0.5) -> Iterator[AudioChunk]:
        """Yield completed windows until the stream is stopped."""
        while not self._stop_event.is_set():
            if self._callback_error is not None:
                raise self._callback_error
            try:
                yield self._queue.get(timeout=timeout)
            except queue.Empty:
                continue
        # Drain anything completed just before stop.
        while True:
            try:
                yield self._queue.get_nowait()
            except queue.Empty:
                break

    def windows(self, timeout: float = 0.5) -> Iterator[AudioChunk]:
        """Alias for :meth:`iter_windows`."""
        return self.iter_windows(timeout=timeout)


# Familiar aliases for the stream wrapper.
SoundDeviceStream = LiveDeviceStream
DeviceStream = LiveDeviceStream
LiveAudioStream = LiveDeviceStream
SoundDeviceInput = LiveDeviceStream
LiveAudioDevice = LiveDeviceStream
InputDevice = AudioDeviceInfo
query_devices = list_input_devices


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="List or capture local audio input devices.")
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit.",
    )
    parser.add_argument("--device-index", type=int, default=None, help="Input device index.")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_S)
    parser.add_argument("--hop", type=float, default=DEFAULT_HOP_S)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.list_devices:
        print_input_devices()
        return 0
    stream = LiveDeviceStream(
        device_index=args.device_index,
        sample_rate=args.sample_rate,
        window_s=args.window,
        hop_s=args.hop,
    )
    with stream:
        try:
            for window in stream.iter_windows():
                print(
                    f"window start={window.timestamp_utc.isoformat()} "
                    f"duration={window.duration_s:.1f}s"
                )
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI helper
    raise SystemExit(main())
