"""Load recorded mono audio files into :class:`AudioChunk` frames.

This module is the filesystem boundary of the ingest stage: it reads a WAV (or
any other libsndfile-supported) recording, downmixes multi-channel files to
mono, normalises the capture timestamp to UTC, and hands an immutable
:class:`AudioChunk` to the DSP pipeline.  All later stages remain strictly
in-memory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from skytrace.models import AudioChunk, AudioMode, utc_now

__all__ = [
    "load_audio",
    "load_audio_chunk",
    "load_audio_file",
    "load_file",
    "load_wav",
    "parse_timestamp",
    "parse_utc_timestamp",
    "read_audio_file",
]


def parse_utc_timestamp(value: str | datetime) -> datetime:
    """Parse an ISO-8601 UTC timestamp into an aware UTC ``datetime``.

    Strings may use a trailing ``Z`` or an explicit offset such as
    ``+00:00``.  Naive datetimes are rejected because every pipeline frame
    carries timezone-aware UTC times.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("timestamp must not be blank")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(
                f"invalid ISO-8601 UTC timestamp: {value!r}"
            ) from exc
    else:
        raise TypeError("timestamp must be an ISO-8601 string or datetime")

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    return parsed.astimezone(timezone.utc)


# Short alias used by callers that only work with UTC timestamps.
parse_timestamp = parse_utc_timestamp


def _read_mono_samples(
    file_path: Path,
    *,
    dtype: np.dtype[np.float32] = np.dtype(np.float32),
) -> tuple[np.ndarray, int]:
    """Read an audio file as a contiguous mono float32 sample array."""
    try:
        data, sample_rate = sf.read(
            str(file_path),
            dtype="float32",
            always_2d=True,
        )
    except (sf.SoundFileError, RuntimeError, OSError) as exc:
        raise ValueError(f"could not read audio file {file_path}: {exc}") from exc

    if sample_rate <= 0:
        raise ValueError(f"audio file {file_path} has invalid sample rate {sample_rate}")
    if data.size == 0 or data.shape[0] == 0:
        raise ValueError(f"audio file {file_path} contains no samples")

    if data.shape[1] == 1:
        mono = data[:, 0]
    else:
        mono = data.astype(np.float64, copy=False).mean(axis=1)

    mono = np.ascontiguousarray(mono, dtype=dtype)
    if not np.all(np.isfinite(mono)):
        raise ValueError(f"audio file {file_path} contains non-finite samples")
    return mono, int(sample_rate)


def load_audio_file(
    path: Path | str,
    timestamp_utc: datetime | str | None = None,
    *,
    mode: AudioMode = "wideband",
    source_id: str | None = None,
    timestamp: datetime | str | None = None,
) -> AudioChunk:
    """Load ``path`` into an :class:`AudioChunk`.

    Parameters
    ----------
    path:
        Path to a mono or multi-channel audio file readable by ``soundfile``.
        Multi-channel input is averaged to mono.
    timestamp_utc:
        Timezone-aware UTC capture start time, or an ISO-8601 string with an
        explicit offset/``Z``.  Defaults to the current UTC time.
    mode:
        ``"wideband"`` (default) or ``"telephony"`` capture mode.
    source_id:
        Identifier recorded on the chunk; defaults to the file name.
    """
    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise FileNotFoundError(f"audio file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"audio path is not a regular file: {file_path}")

    if timestamp is not None:
        if timestamp_utc is not None:
            raise ValueError("pass only one of timestamp_utc or timestamp")
        timestamp_utc = timestamp

    timestamp = (
        utc_now()
        if timestamp_utc is None
        else parse_utc_timestamp(timestamp_utc)
    )
    samples, sample_rate = _read_mono_samples(file_path)
    resolved_source_id = source_id.strip() if source_id is not None else file_path.name
    if not resolved_source_id:
        raise ValueError("source_id must not be blank")

    return AudioChunk(
        samples=samples,
        sample_rate=sample_rate,
        timestamp_utc=timestamp,
        mode=mode,
        source_id=resolved_source_id,
    )


# Convenient aliases for the ingest boundary.
load_audio_chunk = load_audio_file
load_audio = load_audio_file
load_file = load_audio_file
load_wav = load_audio_file
read_audio_file = load_audio_file
