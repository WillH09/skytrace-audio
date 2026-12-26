"""Thread-safe rolling audio buffer for live stream ingestion.

Live sources deliver audio in small, irregular chunks.  :class:`RingBuffer`
accumulates those chunks, resamples them to a common 16 kHz timeline, and
yields overlapping :class:`~skytrace.models.AudioChunk` windows whenever a
complete window is available.  Windows overlap by ``window_s - hop_s`` so
consecutive DSP analyses share most of their audio while still advancing at a
steady cadence.
"""

from __future__ import annotations

import math
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from scipy import signal

from skytrace.models import AudioChunk, AudioMode, utc_now

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_WINDOW_S = 8.0
DEFAULT_HOP_S = 2.0

# Familiar aliases.
TARGET_SAMPLE_RATE = DEFAULT_SAMPLE_RATE
WINDOW_SECONDS = DEFAULT_WINDOW_S
HOP_SECONDS = DEFAULT_HOP_S


def _coerce_timestamp(value: datetime | str | None) -> datetime:
    if value is None:
        return utc_now()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("timestamp must not be blank")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid ISO-8601 UTC timestamp: {value!r}") from exc
    else:
        parsed = value
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    return parsed.astimezone(timezone.utc)


def _to_float32_mono(samples: Any) -> np.ndarray:
    """Convert PCM/float input to a contiguous mono float32 sample array."""
    arr = np.asarray(samples)
    if arr.ndim == 0:
        raise ValueError("samples must be a 1-D array")
    if arr.ndim > 1:
        if arr.shape[1] == 0:
            raise ValueError("samples must have at least one channel")
        arr = arr.astype(np.float64, copy=False).mean(axis=1)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        # Normalise signed PCM to [-1, 1); unsigned PCM is assumed offset-binary.
        if info.min < 0:
            scale = float(max(abs(info.min), info.max))
        else:
            arr = arr.astype(np.float64) - (info.max + 1) / 2.0
            scale = float((info.max + 1) / 2.0)
        arr = arr.astype(np.float64) / max(scale, 1.0)
    else:
        arr = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("samples must contain only finite values")
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Polyphase resample a mono float32 array to ``target_rate``."""
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate:
        return np.ascontiguousarray(samples, dtype=np.float32)
    divisor = math.gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    resampled = signal.resample_poly(
        np.asarray(samples, dtype=np.float64),
        up,
        down,
    )
    return np.ascontiguousarray(resampled, dtype=np.float32)


class RingBuffer:
    """Thread-safe rolling audio buffer yielding overlapping ``AudioChunk`` windows.

    Parameters
    ----------
    sample_rate:
        Internal stream sample rate; windows are always emitted at this rate
        (default 16 kHz).  Inputs supplied at another rate are resampled.
    window_s:
        Window length in seconds (default 8.0 s).
    hop_s:
        Advance between consecutive window starts in seconds (default 2.0 s).
    mode:
        Capture mode recorded on emitted chunks (default ``"telephony"``).
    source_id:
        Identifier recorded on emitted chunks.
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        window_s: float = DEFAULT_WINDOW_S,
        hop_s: float = DEFAULT_HOP_S,
        *,
        mode: AudioMode = "telephony",
        source_id: str = "stream",
        window_seconds: float | None = None,
        hop_seconds: float | None = None,
        timestamp_utc: datetime | str | None = None,
    ) -> None:
        sample_rate = int(sample_rate)
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if window_seconds is not None:
            window_s = window_seconds
        if hop_seconds is not None:
            hop_s = hop_seconds
        window_s = float(window_s)
        hop_s = float(hop_s)
        if not math.isfinite(window_s) or window_s <= 0.0:
            raise ValueError("window_s must be finite and positive")
        if not math.isfinite(hop_s) or hop_s <= 0.0:
            raise ValueError("hop_s must be finite and positive")
        if hop_s > window_s:
            raise ValueError("hop_s must not exceed window_s")
        if mode not in ("wideband", "telephony"):
            raise ValueError(f"unsupported audio mode: {mode!r}")
        cleaned_source = str(source_id).strip()
        if not cleaned_source:
            raise ValueError("source_id must not be blank")

        self.sample_rate = sample_rate
        self.window_s = window_s
        self.hop_s = hop_s
        self.mode: AudioMode = mode
        self.source_id = cleaned_source

        self._window_samples = int(round(window_s * sample_rate))
        self._hop_samples = int(round(hop_s * sample_rate))
        if self._window_samples <= 0 or self._hop_samples <= 0:
            raise ValueError("window_s and hop_s must span at least one sample")

        self._lock = threading.RLock()
        self._samples = np.empty(0, dtype=np.float32)
        self._buffer_start_index = 0
        self._total_received = 0
        self._next_window_start = 0
        self._window_index = 0
        self._stream_start_utc: datetime | None = (
            _coerce_timestamp(timestamp_utc) if timestamp_utc is not None else None
        )

    # -- public state ------------------------------------------------------
    @property
    def window_samples(self) -> int:
        """Number of samples in one emitted window."""
        return self._window_samples

    @property
    def hop_samples(self) -> int:
        """Number of samples between consecutive window starts."""
        return self._hop_samples

    @property
    def total_samples_received(self) -> int:
        """Total number of resampled samples pushed into the buffer."""
        with self._lock:
            return self._total_received

    @property
    def buffered_samples(self) -> int:
        """Samples currently retained in memory."""
        with self._lock:
            return int(self._samples.shape[0])

    @property
    def total_duration_s(self) -> float:
        """Duration of all audio pushed into the buffer."""
        with self._lock:
            return self._total_received / float(self.sample_rate)

    @property
    def buffered_duration_s(self) -> float:
        """Duration of audio currently retained in the buffer."""
        with self._lock:
            return self._samples.shape[0] / float(self.sample_rate)

    @property
    def stream_start_utc(self) -> datetime | None:
        """UTC timestamp anchored to the first sample pushed, if any."""
        with self._lock:
            return self._stream_start_utc

    @property
    def window_index(self) -> int:
        """Number of windows emitted so far."""
        with self._lock:
            return self._window_index

    @property
    def next_window_start_s(self) -> float:
        """Start time of the next window relative to the stream start."""
        with self._lock:
            return self._next_window_start / float(self.sample_rate)

    @property
    def windows_ready(self) -> int:
        """How many complete windows could be emitted from buffered samples."""
        with self._lock:
            if self._total_received < self._window_samples:
                return 0
            remaining = self._total_received - self._next_window_start
            if remaining < self._window_samples:
                return 0
            return 1 + (remaining - self._window_samples) // self._hop_samples

    # -- mutation ----------------------------------------------------------
    def push(
        self,
        samples: Any,
        *,
        sample_rate: int | None = None,
        timestamp_utc: datetime | str | None = None,
        mode: AudioMode | None = None,
        source_id: str | None = None,
    ) -> list[AudioChunk]:
        """Append samples and return any newly completed ``AudioChunk`` windows.

        ``samples`` may be float (nominally ``[-1, 1]``) or integer PCM.  If
        ``sample_rate`` is omitted the buffer's internal rate is assumed.
        The first push anchors the stream start time used for all emitted
        window timestamps; without an explicit timestamp the current UTC time
        is used.
        """
        if isinstance(samples, AudioChunk):
            if sample_rate is None:
                sample_rate = samples.sample_rate
            if timestamp_utc is None:
                timestamp_utc = samples.timestamp_utc
            if mode is None:
                mode = samples.mode
            if source_id is None:
                source_id = samples.source_id
            samples = samples.samples
        source_rate = self.sample_rate if sample_rate is None else int(sample_rate)
        if source_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if mode is not None and mode not in ("wideband", "telephony"):
            raise ValueError(f"unsupported audio mode: {mode!r}")
        if source_id is not None and not str(source_id).strip():
            raise ValueError("source_id must not be blank")

        mono = _to_float32_mono(samples)
        if mono.size and source_rate != self.sample_rate:
            mono = _resample(mono, source_rate, self.sample_rate)

        with self._lock:
            if self._stream_start_utc is None:
                self._stream_start_utc = _coerce_timestamp(timestamp_utc)
            if mono.size == 0:
                return []

            if self._samples.size == 0:
                self._samples = mono.copy()
            else:
                self._samples = np.concatenate((self._samples, mono))
            self._total_received += int(mono.size)

            chunk_mode: AudioMode = mode if mode is not None else self.mode
            chunk_source = str(source_id).strip() if source_id is not None else self.source_id
            start_utc = self._stream_start_utc

            windows: list[AudioChunk] = []
            while self._next_window_start + self._window_samples <= self._total_received:
                offset = self._next_window_start - self._buffer_start_index
                window_samples = self._samples[offset : offset + self._window_samples].copy()
                window_timestamp = start_utc + timedelta(
                    seconds=self._next_window_start / float(self.sample_rate)
                )
                windows.append(
                    AudioChunk(
                        samples=window_samples,
                        sample_rate=self.sample_rate,
                        timestamp_utc=window_timestamp,
                        mode=chunk_mode,
                        source_id=chunk_source,
                    )
                )
                self._next_window_start += self._hop_samples
                self._window_index += 1

            # Drop history that precedes the next window start.  This keeps
            # memory bounded by roughly one window plus a hop of slack.
            trim = self._next_window_start - self._buffer_start_index
            if trim > 0:
                trim = min(trim, self._samples.shape[0])
                self._samples = self._samples[trim:].copy()
                self._buffer_start_index += trim

            return windows

    # Convenient aliases used by callers.
    append = push
    write = push
    feed = push
    add_samples = push
    add_chunk = push
    push_chunk = push

    # -- read-only helpers -------------------------------------------------
    def snapshot(self) -> np.ndarray:
        """Return a copy of the currently buffered samples."""
        with self._lock:
            return self._samples.copy()

    def periodic_window_offsets(self) -> list[int]:
        """Return the sample offsets of all windows that would be emitted now."""
        with self._lock:
            if self._total_received < self._window_samples:
                return []
            last_start = self._total_received - self._window_samples
            return list(range(self._next_window_start, last_start + 1, self._hop_samples))

    def clear(self) -> None:
        """Reset the buffer and stream timeline."""
        with self._lock:
            self._samples = np.empty(0, dtype=np.float32)
            self._buffer_start_index = 0
            self._total_received = 0
            self._next_window_start = 0
            self._window_index = 0
            self._stream_start_utc = None


RollingAudioBuffer = RingBuffer
AudioRingBuffer = RingBuffer

__all__ = [
    "AudioRingBuffer",
    "DEFAULT_HOP_S",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_WINDOW_S",
    "HOP_SECONDS",
    "RingBuffer",
    "RollingAudioBuffer",
    "TARGET_SAMPLE_RATE",
    "WINDOW_SECONDS",
]
