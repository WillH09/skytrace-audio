"""Resolve ADS-B search bounding boxes from user priors or fallbacks.

Resolution order:

1. An explicit bounding box, or an explicit latitude/longitude/radius circle.
2. A phone area code or country code looked up in ``data/area_codes.json``.
3. A multi-region fallback list covering the major populated regions.

All coordinates are WGS-84 degrees.  Bounding boxes are represented as
``(south, west, north, east)`` and are always non-empty.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

EARTH_RADIUS_KM = 6371.0088
DEFAULT_RADIUS_KM = 100.0
MAX_LATITUDE_DEG = 90.0
MAX_LONGITUDE_DEG = 180.0

LookupKind = Literal["area_code", "country_code"]

DEFAULT_AREA_CODES_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "area_codes.json"
)

# Dialling prefixes mapped to the ISO country keys used in the lookup table.
COUNTRY_DIAL_ALIASES: dict[str, str] = {
    "+1": "US",
    "1": "US",
    "+44": "GB",
    "44": "GB",
    "+61": "AU",
    "61": "AU",
    "+49": "DE",
    "49": "DE",
    "+33": "FR",
    "33": "FR",
    "+81": "JP",
    "81": "JP",
}


def _require_finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """A geographic search box in degrees."""

    south: float
    west: float
    north: float
    east: float
    label: str | None = None
    source: str = "explicit"

    def __post_init__(self) -> None:
        south = _require_finite(self.south, "south")
        west = _require_finite(self.west, "west")
        north = _require_finite(self.north, "north")
        east = _require_finite(self.east, "east")
        if not -MAX_LATITUDE_DEG <= south < north <= MAX_LATITUDE_DEG:
            raise ValueError(
                f"invalid latitude bounds: south={south}, north={north} "
                "(require -90 <= south < north <= 90)"
            )
        if not -MAX_LONGITUDE_DEG <= west < east <= MAX_LONGITUDE_DEG:
            raise ValueError(
                f"invalid longitude bounds: west={west}, east={east} "
                "(require -180 <= west < east <= 180)"
            )
        object.__setattr__(self, "south", south)
        object.__setattr__(self, "west", west)
        object.__setattr__(self, "north", north)
        object.__setattr__(self, "east", east)

    @classmethod
    def from_center(
        cls,
        latitude: float,
        longitude: float,
        radius_km: float = DEFAULT_RADIUS_KM,
        *,
        label: str | None = None,
        source: str = "explicit",
    ) -> "BoundingBox":
        """Build a bounding box approximating a circle around a point."""
        latitude = _require_finite(latitude, "latitude")
        longitude = _require_finite(longitude, "longitude")
        radius_km = _require_finite(radius_km, "radius_km")
        if not -MAX_LATITUDE_DEG <= latitude <= MAX_LATITUDE_DEG:
            raise ValueError("latitude must be between -90 and 90 degrees")
        if not -MAX_LONGITUDE_DEG <= longitude <= MAX_LONGITUDE_DEG:
            raise ValueError("longitude must be between -180 and 180 degrees")
        if radius_km <= 0.0:
            raise ValueError("radius_km must be positive")

        d_lat = math.degrees(radius_km / EARTH_RADIUS_KM)
        cos_lat = max(math.cos(math.radians(latitude)), 1e-6)
        d_lon = math.degrees(radius_km / (EARTH_RADIUS_KM * cos_lat))

        south = max(-MAX_LATITUDE_DEG, latitude - d_lat)
        north = min(MAX_LATITUDE_DEG, latitude + d_lat)
        west = longitude - d_lon
        east = longitude + d_lon

        # A circle crossing the antimeridian cannot be represented by a single
        # non-wrapping box; widen it to the full longitude range rather than
        # silently clipping half of the search area.
        if west < -MAX_LONGITUDE_DEG or east > MAX_LONGITUDE_DEG:
            west = -MAX_LONGITUDE_DEG
            east = MAX_LONGITUDE_DEG
        else:
            west = max(-MAX_LONGITUDE_DEG, west)
            east = min(MAX_LONGITUDE_DEG, east)

        if not south < north:
            raise ValueError("radius_km is too small to produce a non-empty box")
        if not west < east:
            raise ValueError("radius_km is too small to produce a non-empty box")

        return cls(
            south=south,
            west=west,
            north=north,
            east=east,
            label=label,
            source=source,
        )

    @classmethod
    def from_sequence(
        cls,
        values: Sequence[float],
        *,
        label: str | None = None,
        source: str = "explicit",
    ) -> "BoundingBox":
        """Build a box from ``(south, west, north, east)`` or OpenSky keys."""
        if isinstance(values, Mapping):
            if all(key in values for key in ("south", "west", "north", "east")):
                return cls(
                    south=values["south"],
                    west=values["west"],
                    north=values["north"],
                    east=values["east"],
                    label=label,
                    source=source,
                )
            if all(key in values for key in ("lamin", "lomin", "lamax", "lomax")):
                return cls(
                    south=values["lamin"],
                    west=values["lomin"],
                    north=values["lamax"],
                    east=values["lomax"],
                    label=label,
                    source=source,
                )
            raise ValueError(
                "bbox mapping must contain south/west/north/east or "
                "lamin/lomin/lamax/lomax"
            )
        items = tuple(values)
        if len(items) != 4:
            raise ValueError("bbox must contain exactly four values (south, west, north, east)")
        return cls(
            south=items[0],
            west=items[1],
            north=items[2],
            east=items[3],
            label=label,
            source=source,
        )

    @property
    def min_lat(self) -> float:
        return self.south

    @property
    def min_lon(self) -> float:
        return self.west

    @property
    def max_lat(self) -> float:
        return self.north

    @property
    def max_lon(self) -> float:
        return self.east

    @property
    def center_lat(self) -> float:
        return 0.5 * (self.south + self.north)

    @property
    def center_lon(self) -> float:
        return 0.5 * (self.west + self.east)

    @property
    def height_deg(self) -> float:
        return self.north - self.south

    @property
    def width_deg(self) -> float:
        return self.east - self.west

    def contains(self, latitude: float, longitude: float) -> bool:
        """Return whether a coordinate lies inside the box (inclusive)."""
        return (
            self.south <= latitude <= self.north
            and self.west <= longitude <= self.east
        )

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.south, self.west, self.north, self.east)

    def to_opensky_params(self) -> dict[str, float]:
        """Return query parameters accepted by the OpenSky states endpoint."""
        return {
            "lamin": self.south,
            "lomin": self.west,
            "lamax": self.north,
            "lomax": self.east,
        }


# Coarse multi-region fallback used when no location prior is available.
FALLBACK_REGIONS: tuple[BoundingBox, ...] = (
    BoundingBox(
        south=24.0,
        west=-170.0,
        north=72.0,
        east=-50.0,
        label="North America",
        source="fallback",
    ),
    BoundingBox(
        south=34.0,
        west=-25.0,
        north=72.0,
        east=45.0,
        label="Europe",
        source="fallback",
    ),
    BoundingBox(
        south=-50.0,
        west=60.0,
        north=60.0,
        east=180.0,
        label="Asia-Pacific",
        source="fallback",
    ),
    BoundingBox(
        south=-56.0,
        west=-82.0,
        north=13.0,
        east=-34.0,
        label="South America",
        source="fallback",
    ),
    BoundingBox(
        south=-35.0,
        west=-20.0,
        north=38.0,
        east=55.0,
        label="Africa",
        source="fallback",
    ),
)


@dataclass(frozen=True, slots=True)
class AreaCodeEntry:
    """A lookup-table entry mapping a phone area/country code to a region."""

    code: str
    kind: LookupKind
    name: str
    latitude: float
    longitude: float
    radius_km: float = DEFAULT_RADIUS_KM

    def to_bbox(self) -> BoundingBox:
        return BoundingBox.from_center(
            self.latitude,
            self.longitude,
            self.radius_km,
            label=self.name,
            source=f"{self.kind}:{self.code}",
        )


@dataclass(frozen=True)
class AreaCodeTable:
    """Loaded phone area/country code lookup tables."""

    area_codes: Mapping[str, AreaCodeEntry]
    country_codes: Mapping[str, AreaCodeEntry]

    def lookup(self, code: str, *, kind: LookupKind | None = None) -> AreaCodeEntry | None:
        if kind == "area_code":
            key = _normalise_area_code(code)
            return self.area_codes.get(key)
        if kind == "country_code":
            key = _normalise_country_code(code)
            return self.country_codes.get(key)

        area_key = _normalise_area_code(code)
        if area_key in self.area_codes:
            return self.area_codes[area_key]
        country_key = _normalise_country_code(code)
        return self.country_codes.get(country_key)


def _normalise_area_code(code: str) -> str:
    cleaned = (
        str(code)
        .strip()
        .upper()
        .replace(" ", "")
        .replace("-", "")
        .replace("(", "")
        .replace(")", "")
    )
    return cleaned


def _normalise_country_code(code: str) -> str:
    cleaned = str(code).strip().upper().replace(" ", "")
    return COUNTRY_DIAL_ALIASES.get(cleaned, cleaned)


def resolve_lookup_path(path: Path | str | None = None) -> Path:
    """Locate the area-code JSON table, allowing explicit/env overrides."""
    if path is not None:
        candidate = Path(path).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"area code lookup table not found: {candidate}")
        return candidate

    env_path = os.environ.get("SKYTRACE_AREA_CODES_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend(
        [
            DEFAULT_AREA_CODES_PATH,
            Path.cwd() / "data" / "area_codes.json",
            Path(__file__).resolve().parent / "data" / "area_codes.json",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "could not locate data/area_codes.json; pass lookup_path explicitly "
        "or set SKYTRACE_AREA_CODES_PATH"
    )


def _parse_lookup_entry(
    code: str,
    raw: Mapping[str, Any],
    kind: LookupKind,
) -> AreaCodeEntry:
    latitude = raw.get("latitude", raw.get("lat", raw.get("center_lat")))
    longitude = raw.get("longitude", raw.get("lon", raw.get("lng", raw.get("center_lon"))))
    if latitude is None or longitude is None:
        raise ValueError(f"lookup entry {code!r} is missing latitude/longitude")
    radius = raw.get("radius_km", raw.get("radius", DEFAULT_RADIUS_KM))
    name = str(raw.get("name") or raw.get("label") or code)
    return AreaCodeEntry(
        code=code,
        kind=kind,
        name=name,
        latitude=_require_finite(latitude, "latitude"),
        longitude=_require_finite(longitude, "longitude"),
        radius_km=_require_finite(radius, "radius_km"),
    )


def load_area_code_table(path: Path | str | None = None) -> AreaCodeTable:
    """Load and normalise the phone area/country code JSON lookup table."""
    lookup_path = resolve_lookup_path(path)
    with lookup_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError("area code lookup table must be a JSON object")

    area_raw: Mapping[str, Any] = {}
    country_raw: Mapping[str, Any] = {}

    if "area_codes" in payload or "country_codes" in payload:
        area_section = payload.get("area_codes", {})
        country_section = payload.get("country_codes", {})
        if not isinstance(area_section, Mapping) or not isinstance(country_section, Mapping):
            raise ValueError("area_codes and country_codes sections must be JSON objects")
        area_raw = area_section
        country_raw = country_section
    else:
        # Also accept a flat mapping of code -> entry.
        for code, raw in payload.items():
            if not isinstance(raw, Mapping):
                raise ValueError(f"lookup entry {code!r} must be a JSON object")
            kind = raw.get("kind")
            if kind in ("area_code", "country_code"):
                target = area_raw if kind == "area_code" else country_raw
            elif str(code).strip().lstrip("+").isdigit() and not str(code).strip().startswith("+"):
                target = area_raw
            else:
                target = country_raw
            target[str(code)] = raw

    area_codes: dict[str, AreaCodeEntry] = {}
    for code, raw in area_raw.items():
        if not isinstance(raw, Mapping):
            raise ValueError(f"area code entry {code!r} must be a JSON object")
        entry = _parse_lookup_entry(str(code), raw, "area_code")
        area_codes[_normalise_area_code(code)] = entry

    country_codes: dict[str, AreaCodeEntry] = {}
    for code, raw in country_raw.items():
        if not isinstance(raw, Mapping):
            raise ValueError(f"country code entry {code!r} must be a JSON object")
        entry = _parse_lookup_entry(str(code), raw, "country_code")
        country_codes[_normalise_country_code(code)] = entry

    return AreaCodeTable(area_codes=area_codes, country_codes=country_codes)


def lookup_region(
    code: str,
    *,
    kind: LookupKind | None = None,
    lookup_path: Path | str | None = None,
) -> AreaCodeEntry | None:
    """Look up a single phone area code or country code."""
    return load_area_code_table(lookup_path).lookup(code, kind=kind)


def coerce_bbox(bbox: BoundingBox | Sequence[float] | Mapping[str, float]) -> BoundingBox:
    """Coerce a bounding box or four-element sequence/mapping into BoundingBox."""
    if isinstance(bbox, BoundingBox):
        return bbox
    return BoundingBox.from_sequence(bbox)


def resolve_search_bboxes(
    *,
    latitude: float | None = None,
    longitude: float | None = None,
    radius_km: float | None = None,
    bbox: BoundingBox | Sequence[float] | Mapping[str, float] | None = None,
    area_code: str | None = None,
    country_code: str | None = None,
    lookup_path: Path | str | None = None,
    fallback_regions: Iterable[BoundingBox] | None = None,
) -> list[BoundingBox]:
    """Resolve one or more search bounding boxes from available priors.

    ``bbox`` takes precedence over a lat/lon circle, which takes precedence
    over area/country lookup codes.  When no prior is supplied, the
    multi-region fallback list is returned.
    """
    if bbox is not None:
        return [coerce_bbox(bbox)]

    has_lat = latitude is not None
    has_lon = longitude is not None
    if has_lat != has_lon:
        raise ValueError("latitude and longitude must be provided together")
    if has_lat and has_lon:
        if radius_km is not None and radius_km <= 0.0:
            raise ValueError("radius_km must be positive")
        return [
            BoundingBox.from_center(
                latitude,
                longitude,
                DEFAULT_RADIUS_KM if radius_km is None else radius_km,
                source="explicit",
            )
        ]
    if radius_km is not None:
        raise ValueError("radius_km requires latitude and longitude")

    if area_code is not None or country_code is not None:
        table = load_area_code_table(lookup_path)
        entry: AreaCodeEntry | None = None
        if area_code is not None:
            entry = table.lookup(area_code, kind="area_code")
            if entry is None and country_code is None:
                # Be forgiving if a dialling prefix was passed as an area code.
                entry = table.lookup(area_code, kind="country_code")
            if entry is None and country_code is None:
                raise ValueError(f"unknown area code: {area_code!r}")
        if entry is None and country_code is not None:
            entry = table.lookup(country_code, kind="country_code")
            if entry is None:
                raise ValueError(f"unknown country code: {country_code!r}")
        assert entry is not None
        return [entry.to_bbox()]

    regions = tuple(fallback_regions) if fallback_regions is not None else FALLBACK_REGIONS
    if not regions:
        raise ValueError("fallback_regions must not be empty")
    return list(regions)


def resolve_search_bbox(
    *,
    latitude: float | None = None,
    longitude: float | None = None,
    radius_km: float | None = None,
    bbox: BoundingBox | Sequence[float] | Mapping[str, float] | None = None,
    area_code: str | None = None,
    country_code: str | None = None,
    lookup_path: Path | str | None = None,
    fallback_regions: Iterable[BoundingBox] | None = None,
) -> BoundingBox:
    """Resolve a single search box, merging the fallback list when needed."""
    boxes = resolve_search_bboxes(
        latitude=latitude,
        longitude=longitude,
        radius_km=radius_km,
        bbox=bbox,
        area_code=area_code,
        country_code=country_code,
        lookup_path=lookup_path,
        fallback_regions=fallback_regions,
    )
    if len(boxes) == 1:
        return boxes[0]
    return BoundingBox(
        south=min(box.south for box in boxes),
        west=min(box.west for box in boxes),
        north=max(box.north for box in boxes),
        east=max(box.east for box in boxes),
        label="fallback-union",
        source="fallback",
    )


# Convenience alias matching the module name.
resolve_bbox = resolve_search_bbox
resolve_bboxes = resolve_search_bboxes


__all__ = [
    "COUNTRY_DIAL_ALIASES",
    "DEFAULT_AREA_CODES_PATH",
    "DEFAULT_RADIUS_KM",
    "EARTH_RADIUS_KM",
    "FALLBACK_REGIONS",
    "AreaCodeEntry",
    "AreaCodeTable",
    "BoundingBox",
    "coerce_bbox",
    "load_area_code_table",
    "lookup_region",
    "resolve_bbox",
    "resolve_bboxes",
    "resolve_lookup_path",
    "resolve_search_bbox",
    "resolve_search_bboxes",
]
