"""Core data frames shared across ingest, DSP, and matching stages.

All timestamps are timezone-aware UTC datetimes. NumPy arrays are stored as
immutable, contiguous, one-dimensional arrays to keep samples safe to share
between pipeline stages and threads.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AudioMode = Literal["wideband", "telephony"]
"""Capture mode: full-band audio or 300-3400 Hz telephony audio."""


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _require_utc(value: datetime) -> datetime:
    """Reject naive datetimes and normalise aware ones to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    return value.astimezone(timezone.utc)


def _freeze_1d_array(
    value: Any,
    *,
    name: str,
    dtype: np.dtype[Any],
    allow_empty: bool = False,
) -> np.ndarray:
    """Convert input to a read-only, contiguous 1-D array of the given dtype."""
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {arr.shape}")
    if arr.size == 0 and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values, got {arr.dtype}")
    arr = np.ascontiguousarray(arr, dtype=dtype)
    if arr.size and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    arr.setflags(write=False)
    return arr


class _Frame(BaseModel):
    """Shared configuration for domain frames."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )


class AudioChunk(_Frame):
    """A mono block of audio samples captured from a single source."""

    samples: np.ndarray = Field(
        description="Mono audio samples as a 1-D float32 array, nominally in [-1, 1].",
    )
    sample_rate: int = Field(gt=0, description="Sample rate in Hz.")
    timestamp_utc: datetime = Field(
        description="Capture start time as a timezone-aware UTC datetime.",
    )
    mode: AudioMode = Field(description="Capture bandwidth mode.")
    source_id: str = Field(
        min_length=1,
        description="Identifier of the receiver, file, or stream that produced the chunk.",
    )

    @field_validator("samples", mode="before")
    @classmethod
    def _validate_samples(cls, value: Any) -> np.ndarray:
        return _freeze_1d_array(value, name="samples", dtype=np.float32)

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_timestamp(cls, value: datetime) -> datetime:
        return _require_utc(value)

    @field_validator("source_id")
    @classmethod
    def _validate_source_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source_id must not be blank")
        return cleaned

    @property
    def num_samples(self) -> int:
        """Number of samples in the chunk."""
        return int(self.samples.shape[0])

    @property
    def duration_s(self) -> float:
        """Duration of the chunk in seconds."""
        return self.num_samples / self.sample_rate


class DopplerCurve(_Frame):
    """Observed Doppler shift trajectory for a single emitter mode."""

    times_s: np.ndarray = Field(description="Monotonically increasing sample times in seconds.")
    freqs_hz: np.ndarray = Field(description="Observed frequencies in Hz.")
    relative_shift: np.ndarray = Field(
        description="Dimensionless relative shift (f_observed / f_rest - 1).",
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Overall curve confidence in [0, 1].")
    mode: AudioMode = Field(description="Capture mode the curve was extracted from.")

    @field_validator("times_s", mode="before")
    @classmethod
    def _validate_times(cls, value: Any) -> np.ndarray:
        arr = _freeze_1d_array(value, name="times_s", dtype=np.float64)
        if arr.size < 2:
            raise ValueError("times_s must contain at least two samples")
        if np.any(np.diff(arr) <= 0):
            raise ValueError("times_s must be strictly increasing")
        return arr

    @field_validator("freqs_hz", mode="before")
    @classmethod
    def _validate_freqs(cls, value: Any) -> np.ndarray:
        arr = _freeze_1d_array(value, name="freqs_hz", dtype=np.float64)
        if np.any(arr <= 0):
            raise ValueError("freqs_hz must be strictly positive")
        return arr

    @field_validator("relative_shift", mode="before")
    @classmethod
    def _validate_shift(cls, value: Any) -> np.ndarray:
        return _freeze_1d_array(value, name="relative_shift", dtype=np.float64)

    @model_validator(mode="after")
    def _validate_lengths(self) -> DopplerCurve:
        lengths = {
            "times_s": self.times_s.shape[0],
            "freqs_hz": self.freqs_hz.shape[0],
            "relative_shift": self.relative_shift.shape[0],
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(f"curve arrays must have equal lengths, got {lengths}")
        return self

    @property
    def duration_s(self) -> float:
        """Span of the curve in seconds."""
        return float(self.times_s[-1] - self.times_s[0])

    @property
    def min_freq_hz(self) -> float:
        """Lowest observed frequency in Hz."""
        return float(np.min(self.freqs_hz))

    @property
    def max_freq_hz(self) -> float:
        """Highest observed frequency in Hz."""
        return float(np.max(self.freqs_hz))


class AircraftMatch(_Frame):
    """Association between an observed Doppler curve and an ADS-B aircraft track."""

    icao24: str = Field(description="Lowercase 24-bit ICAO transponder address (6 hex chars).")
    callsign: str | None = Field(default=None, description="Trimmed ADS-B callsign, if known.")
    timestamp_utc: datetime = Field(
        description="Reference time of the match as a timezone-aware UTC datetime.",
    )
    curve: DopplerCurve = Field(description="Doppler curve used for the match.")
    score: float = Field(ge=0.0, le=1.0, description="Match quality score in [0, 1].")

    latitude_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    altitude_m: float | None = Field(default=None, description="Barometric/geometric altitude in metres.")
    ground_speed_mps: float | None = Field(default=None, ge=0.0)
    track_deg: float | None = Field(default=None, ge=0.0, lt=360.0)
    distance_km: float | None = Field(
        default=None,
        ge=0.0,
        description="Estimated horizontal distance between receiver and aircraft at closest approach.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Free-form provenance (ADS-B source, estimator diagnostics, etc.).",
    )

    @field_validator("icao24")
    @classmethod
    def _validate_icao24(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if len(cleaned) != 6 or any(c not in "0123456789abcdef" for c in cleaned):
            raise ValueError("icao24 must be exactly 6 hexadecimal characters")
        return cleaned

    @field_validator("callsign")
    @classmethod
    def _validate_callsign(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_timestamp(cls, value: datetime) -> datetime:
        return _require_utc(value)

    @model_validator(mode="after")
    def _validate_position_pair(self) -> AircraftMatch:
        has_lat = self.latitude_deg is not None
        has_lon = self.longitude_deg is not None
        if has_lat != has_lon:
            raise ValueError("latitude_deg and longitude_deg must be provided together")
        return self
