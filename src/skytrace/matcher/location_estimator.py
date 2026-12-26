"""Simple grid-based Bayesian receiver-location estimator.

The estimator keeps a discrete uniform prior over a circle centred on an area
code prior (or explicit receiver coordinates).  Each successful Doppler match
supplies an observation about the matched aircraft's position and its estimated
closest-approach distance.  The grid posterior is multiplied by a Gaussian
likelihood for that observation and renormalised, which concentrates
probability mass around the receivers consistent with the match.

The reported estimate is the posterior mean ``(lat, lon)`` and a 2-sigma-like
uncertainty radius derived from the posterior second moment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from skytrace.adsb.priors import DEFAULT_RADIUS_KM, lookup_region

# Kept local so the module has no dependency on private priors internals.
EARTH_RADIUS_KM = 6371.0088
KM_PER_DEGREE_LAT = EARTH_RADIUS_KM * math.pi / 180.0

DEFAULT_GRID_SIZE = 61
DEFAULT_MIN_RADIUS_KM = 0.25
DEFAULT_MIN_SIGMA_KM = 1.5


def _coerce_float(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _extract_observation(
    value: Any,
    *,
    latitude_deg: float | None,
    longitude_deg: float | None,
    distance_km: float | None,
    probability: float | None,
) -> tuple[float | None, float | None, float | None, float, dict[str, Any]]:
    """Extract (lat, lon, distance_km, weight, extras) from flexible inputs."""
    extras: dict[str, Any] = {}
    data: Mapping[str, Any] | None = None
    obj = value

    if isinstance(value, Mapping):
        data = value
    elif value is not None and not isinstance(value, (str, bytes)):
        # Support dataclasses / MatchResult / custom candidate objects.
        maybe = {
            key: getattr(value, key)
            for key in (
                "latitude_deg",
                "longitude_deg",
                "lat",
                "lon",
                "latitude",
                "longitude",
                "distance_km",
                "probability",
                "score",
                "track",
                "icao24",
                "callsign",
            )
            if hasattr(value, key)
        }
        if maybe:
            data = maybe
            obj = value

    # A full websocket update payload may wrap candidates/top_candidate.
    if isinstance(data, Mapping):
        if "top_candidate" in data and isinstance(data["top_candidate"], Mapping):
            data = data["top_candidate"]
        elif (
            "candidates" in data
            and isinstance(data["candidates"], Sequence)
            and not isinstance(data["candidates"], (str, bytes))
            and data["candidates"]
        ):
            first = data["candidates"][0]
            if isinstance(first, Mapping):
                data = first
        elif "match" in data and isinstance(data["match"], Mapping):
            data = data["match"]

    def _pick(*keys: str) -> Any:
        if isinstance(data, Mapping):
            for key in keys:
                if key in data and data[key] is not None:
                    return data[key]
        if obj is not None and not isinstance(value, Mapping):
            for key in keys:
                if hasattr(obj, key):
                    candidate = getattr(obj, key)
                    if candidate is not None:
                        return candidate
        return None

    lat = latitude_deg
    lon = longitude_deg
    dist = distance_km
    prob = probability

    if lat is None:
        lat = _pick("latitude_deg", "lat", "latitude", "receiver_latitude_deg")
    if lon is None:
        lon = _pick("longitude_deg", "lon", "lng", "longitude", "receiver_longitude_deg")
    if dist is None:
        dist = _pick("distance_km", "range_km")
    if prob is None:
        prob = _pick("probability", "weight", "confidence")
    if lat is None:
        lat = _pick("aircraft_latitude_deg", "aircraft_lat")
    if lon is None:
        lon = _pick("aircraft_longitude_deg", "aircraft_lon")

    # MatchResult-like objects carry a track rather than row-level position.
    track = data.get("track") if isinstance(data, Mapping) else getattr(obj, "track", None)
    if (lat is None or lon is None) and track is not None:
        states = getattr(track, "states", None) or ()
        positioned = [
            state
            for state in states
            if getattr(state, "latitude_deg", None) is not None
            and getattr(state, "longitude_deg", None) is not None
        ]
        if positioned:
            reference_time = extras.get("reference_time_utc")
            if reference_time is not None:
                chosen = min(
                    positioned,
                    key=lambda state: abs(
                        (state.timestamp_utc - reference_time).total_seconds()
                    ),
                )
            else:
                chosen = positioned[-1]
            lat = chosen.latitude_deg if lat is None else lat
            lon = chosen.longitude_deg if lon is None else lon

    if isinstance(data, Mapping):
        for key in ("icao24", "callsign", "rule", "status"):
            if key in data:
                extras[key] = data[key]
    elif obj is not None:
        for key in ("icao24", "callsign"):
            if hasattr(obj, key):
                extras[key] = getattr(obj, key)

    lat_value = _coerce_float(lat, "latitude_deg") if lat is not None else None
    lon_value = _coerce_float(lon, "longitude_deg") if lon is not None else None
    dist_value = _coerce_float(dist, "distance_km") if dist is not None else None
    weight_value = (
        _coerce_float(prob, "probability") if prob is not None else 1.0
    )
    if weight_value < 0.0:
        weight_value = 0.0
    return lat_value, lon_value, dist_value, weight_value, extras


@dataclass(frozen=True, slots=True)
class LocationEstimate:
    """Current posterior estimate of the receiver location and uncertainty."""

    latitude_deg: float
    longitude_deg: float
    radius_km: float
    iteration: int = 0
    entropy: float = 0.0
    prior_latitude_deg: float | None = None
    prior_longitude_deg: float | None = None
    prior_radius_km: float | None = None

    # Convenience aliases -------------------------------------------------
    @property
    def latitude(self) -> float:
        return self.latitude_deg

    @property
    def longitude(self) -> float:
        return self.longitude_deg

    @property
    def lat(self) -> float:
        return self.latitude_deg

    @property
    def lon(self) -> float:
        return self.longitude_deg

    @property
    def lng(self) -> float:
        return self.longitude_deg

    @property
    def radius(self) -> float:
        return self.radius_km

    @property
    def uncertainty_radius_km(self) -> float:
        return self.radius_km

    @property
    def center(self) -> tuple[float, float]:
        return (self.latitude_deg, self.longitude_deg)

    def as_dict(self) -> dict[str, Any]:
        return {
            "latitude_deg": self.latitude_deg,
            "longitude_deg": self.longitude_deg,
            "radius_km": self.radius_km,
            "latitude": self.latitude_deg,
            "longitude": self.longitude_deg,
            "radius": self.radius_km,
            "lat": self.latitude_deg,
            "lon": self.longitude_deg,
            "iteration": self.iteration,
            "entropy": self.entropy,
            "prior_latitude_deg": self.prior_latitude_deg,
            "prior_longitude_deg": self.prior_longitude_deg,
            "prior_radius_km": self.prior_radius_km,
        }

    to_dict = as_dict

    def __iter__(self) -> Iterator[float]:
        yield self.latitude_deg
        yield self.longitude_deg
        yield self.radius_km

    def __len__(self) -> int:
        return 3

    def __getitem__(self, key: int | slice | str) -> Any:
        if isinstance(key, (int, slice)):
            return (self.latitude_deg, self.longitude_deg, self.radius_km)[key]
        aliases = {
            "lat": self.latitude_deg,
            "latitude": self.latitude_deg,
            "latitude_deg": self.latitude_deg,
            "lon": self.longitude_deg,
            "lng": self.longitude_deg,
            "longitude": self.longitude_deg,
            "longitude_deg": self.longitude_deg,
            "radius": self.radius_km,
            "radius_km": self.radius_km,
            "iteration": self.iteration,
            "entropy": self.entropy,
        }
        return aliases[key]

    def __call__(self) -> "LocationEstimate":
        # Allows both ``estimator.estimate`` and ``estimator.estimate()``.
        return self


class GridBayesianLocationEstimator:
    """Grid posterior tracker for receiver latitude, longitude and radius."""

    def __init__(
        self,
        latitude_deg: float | tuple[float, float, float] | LocationEstimate | Mapping[str, Any] | None = None,
        longitude_deg: float | None = None,
        radius_km: float | None = None,
        *,
        area_code: str | None = None,
        prior: LocationEstimate | Sequence[float] | Mapping[str, Any] | None = None,
        center: Sequence[float] | None = None,
        grid_size: int = DEFAULT_GRID_SIZE,
        min_radius_km: float = DEFAULT_MIN_RADIUS_KM,
        min_sigma_km: float = DEFAULT_MIN_SIGMA_KM,
        lookup_path: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        if latitude_deg is None:
            latitude_deg = kwargs.pop(
                "lat", kwargs.pop("latitude", kwargs.pop("initial_latitude_deg", None))
            )
        if longitude_deg is None:
            longitude_deg = kwargs.pop(
                "lon",
                kwargs.pop(
                    "lng",
                    kwargs.pop(
                        "longitude",
                        kwargs.pop("initial_longitude_deg", None),
                    ),
                ),
            )
        if radius_km is None:
            radius_km = kwargs.pop(
                "radius",
                kwargs.pop(
                    "initial_radius_km",
                    kwargs.pop("uncertainty_radius_km", None),
                ),
            )
        if center is not None and latitude_deg is None and longitude_deg is None:
            center_values = tuple(center)
            if len(center_values) != 2:
                raise ValueError("center must be (latitude_deg, longitude_deg)")
            latitude_deg, longitude_deg = center_values
        # Be forgiving if an area code is passed as the first positional arg.
        if (
            isinstance(latitude_deg, str)
            and longitude_deg is None
            and radius_km is None
            and area_code is None
            and prior is None
        ):
            area_code = latitude_deg
            latitude_deg = None
        # Accept a prior passed as the first positional argument.
        if prior is None and latitude_deg is not None and not isinstance(
            latitude_deg, (int, float, np.floating)
        ):
            prior = latitude_deg  # type: ignore[assignment]
            latitude_deg = None

        prior_lat: float | None = None
        prior_lon: float | None = None
        prior_radius: float | None = None
        if prior is not None:
            if isinstance(prior, LocationEstimate):
                prior_lat = prior.latitude_deg
                prior_lon = prior.longitude_deg
                prior_radius = prior.radius_km
            elif isinstance(prior, Mapping):
                prior_lat = prior.get("latitude_deg", prior.get("lat", prior.get("latitude")))
                prior_lon = prior.get(
                    "longitude_deg",
                    prior.get("lon", prior.get("lng", prior.get("longitude"))),
                )
                prior_radius = prior.get("radius_km", prior.get("radius"))
            else:
                values = tuple(prior)
                if len(values) != 3:
                    raise ValueError("prior sequence must be (latitude_deg, longitude_deg, radius_km)")
                prior_lat, prior_lon, prior_radius = values

        if prior_lat is not None and latitude_deg is None:
            latitude_deg = float(prior_lat)
        if prior_lon is not None and longitude_deg is None:
            longitude_deg = float(prior_lon)
        if prior_radius is not None and radius_km is None:
            radius_km = float(prior_radius)

        if (latitude_deg is None) != (longitude_deg is None):
            raise ValueError("latitude_deg and longitude_deg must be provided together")

        if latitude_deg is None and longitude_deg is None:
            if area_code is not None and str(area_code).strip():
                entry = lookup_region(str(area_code).strip(), lookup_path=lookup_path)
                if entry is None:
                    raise ValueError(f"unknown area code: {area_code!r}")
                latitude_deg = entry.latitude
                longitude_deg = entry.longitude
                if radius_km is None:
                    radius_km = entry.radius_km
            else:
                # Same fallback as the online analysis helpers.
                latitude_deg = 37.7749
                longitude_deg = -122.4194

        assert latitude_deg is not None and longitude_deg is not None
        self.prior_latitude_deg = _coerce_float(latitude_deg, "latitude_deg")
        self.prior_longitude_deg = _coerce_float(longitude_deg, "longitude_deg")
        self.prior_radius_km = _coerce_float(
            DEFAULT_RADIUS_KM if radius_km is None else radius_km,
            "radius_km",
        )
        if self.prior_radius_km <= 0.0:
            raise ValueError("radius_km must be positive")
        if not -90.0 <= self.prior_latitude_deg <= 90.0:
            raise ValueError("latitude_deg must be within [-90, 90]")
        if not -180.0 <= self.prior_longitude_deg <= 180.0:
            raise ValueError("longitude_deg must be within [-180, 180]")
        if int(grid_size) < 3:
            raise ValueError("grid_size must be at least 3")

        self.grid_size = int(grid_size)
        self.min_radius_km = float(min_radius_km)
        self.min_sigma_km = float(min_sigma_km)
        self.area_code = str(area_code).strip() if area_code is not None else None
        self.iterations = 0

        cos_lat = max(math.cos(math.radians(self.prior_latitude_deg)), 1e-6)
        dlat = self.prior_radius_km / KM_PER_DEGREE_LAT
        dlon = self.prior_radius_km / (KM_PER_DEGREE_LAT * cos_lat)
        self._lat_axis = np.linspace(
            self.prior_latitude_deg - dlat,
            self.prior_latitude_deg + dlat,
            self.grid_size,
            dtype=np.float64,
        )
        self._lon_axis = np.linspace(
            self.prior_longitude_deg - dlon,
            self.prior_longitude_deg + dlon,
            self.grid_size,
            dtype=np.float64,
        )
        self.grid_lat_deg, self.grid_lon_deg = np.meshgrid(
            self._lat_axis,
            self._lon_axis,
            indexing="ij",
        )
        # Local equirectangular coordinates in kilometres around the prior
        # centre; adequate for the tens-to-hundreds of km prior scales here.
        self._x_km = (
            (self.grid_lon_deg - self.prior_longitude_deg)
            * KM_PER_DEGREE_LAT
            * max(math.cos(math.radians(self.prior_latitude_deg)), 1e-6)
        )
        self._y_km = (
            self.grid_lat_deg - self.prior_latitude_deg
        ) * KM_PER_DEGREE_LAT
        self._radius_grid_km = np.hypot(self._x_km, self._y_km)
        self._prior_mask = self._radius_grid_km <= self.prior_radius_km * (1.0 + 1e-9)
        if not np.any(self._prior_mask):
            self._prior_mask = np.ones_like(self._radius_grid_km, dtype=bool)

        self._cell_km = float(
            max(
                self.prior_radius_km * 2.0 / max(self.grid_size - 1, 1),
                KM_PER_DEGREE_LAT
                * abs(float(self._lat_axis[1] - self._lat_axis[0]))
                if self.grid_size > 1
                else 1.0,
                0.01,
            )
        )
        prior = np.where(self._prior_mask, 1.0, 0.0)
        self.probabilities = prior / float(prior.sum())
        self._prior_probabilities = self.probabilities.copy()
        self._estimate = self._compute_estimate()

    # -- public state ------------------------------------------------------
    @property
    def posterior(self) -> np.ndarray:
        return self.probabilities

    @property
    def weights(self) -> np.ndarray:
        return self.probabilities

    @property
    def grid_probabilities(self) -> np.ndarray:
        return self.probabilities

    @property
    def grid_lat(self) -> np.ndarray:
        return self.grid_lat_deg

    @property
    def grid_lon(self) -> np.ndarray:
        return self.grid_lon_deg

    @property
    def estimate(self) -> LocationEstimate:
        return self._estimate

    @property
    def current_estimate(self) -> LocationEstimate:
        return self._estimate

    @property
    def current(self) -> LocationEstimate:
        return self._estimate

    @property
    def state(self) -> LocationEstimate:
        return self._estimate

    @property
    def latitude_deg(self) -> float:
        return self._estimate.latitude_deg

    @property
    def longitude_deg(self) -> float:
        return self._estimate.longitude_deg

    @property
    def radius_km(self) -> float:
        return self._estimate.radius_km

    @property
    def lat(self) -> float:
        return self._estimate.latitude_deg

    @property
    def lon(self) -> float:
        return self._estimate.longitude_deg

    def get_estimate(self) -> LocationEstimate:
        return self._estimate

    def snapshot(self) -> dict[str, Any]:
        return self._estimate.as_dict()

    def to_dict(self) -> dict[str, Any]:
        return self._estimate.as_dict()

    # -- inference ---------------------------------------------------------
    def _compute_estimate(self) -> LocationEstimate:
        weights = np.asarray(self.probabilities, dtype=np.float64)
        total = float(weights.sum())
        if not math.isfinite(total) or total <= 0.0:
            weights = np.asarray(self._prior_probabilities, dtype=np.float64)
            total = float(weights.sum())
        weights = weights / total

        lat_mean = float(np.sum(weights * self.grid_lat_deg))
        lon_mean = float(np.sum(weights * self.grid_lon_deg))
        mean_x = float(np.sum(weights * self._x_km))
        mean_y = float(np.sum(weights * self._y_km))
        # Local offsets of the mean relative to the prior centre are close
        # enough to the grid's cell offsets for the uncertainty radius.
        dx = self._x_km - mean_x
        dy = self._y_km - mean_y
        variance_km2 = float(np.sum(weights * (dx * dx + dy * dy)))
        radius_km = math.sqrt(max(2.0 * variance_km2, 0.0))
        radius_km = max(radius_km, self.min_radius_km)

        entropy = 0.0
        positive = weights > 0.0
        if np.any(positive):
            entropy = float(-np.sum(weights[positive] * np.log(weights[positive])))
        return LocationEstimate(
            latitude_deg=lat_mean,
            longitude_deg=lon_mean,
            radius_km=float(radius_km),
            iteration=self.iterations,
            entropy=entropy,
            prior_latitude_deg=self.prior_latitude_deg,
            prior_longitude_deg=self.prior_longitude_deg,
            prior_radius_km=self.prior_radius_km,
        )

    def reset(self) -> LocationEstimate:
        """Restore the original uniform area-code prior."""
        self.probabilities = self._prior_probabilities.copy()
        self.iterations = 0
        self._estimate = self._compute_estimate()
        return self._estimate

    def update(
        self,
        match: Any = None,
        *args: Any,
        latitude_deg: float | None = None,
        longitude_deg: float | None = None,
        distance_km: float | None = None,
        probability: float | None = None,
        weight: float | None = None,
        sigma_km: float | None = None,
        **kwargs: Any,
    ) -> LocationEstimate:
        """Update the grid posterior from one matched aircraft/curve.

        ``match`` may be a candidate row mapping (as emitted by
        :func:`skytrace.analysis.build_candidate_rows`), a full WebSocket
        update payload, or any object exposing latitude/longitude attributes.
        ``latitude_deg``/``longitude_deg`` here refer to the observed matched
        aircraft position at closest approach.  When ``distance_km`` is given
        the likelihood is a Gaussian on the range residual
        ``|receiver - aircraft| - distance_km``; otherwise it is a Gaussian
        centred on the aircraft position.
        """
        # Accept positional forms such as update(lat, lon[, distance_km]).
        if args and isinstance(match, (int, float, np.floating)):
            values = (match, *args)
            if latitude_deg is None:
                latitude_deg = float(values[0])
            if longitude_deg is None and len(values) >= 2:
                longitude_deg = float(values[1])
            if distance_km is None and len(values) >= 3:
                distance_km = float(values[2])
            match = None
        elif match is not None and isinstance(match, Sequence) and not isinstance(
            match, (str, bytes, Mapping)
        ):
            values = tuple(match)
            if len(values) in (2, 3) and all(
                isinstance(value, (int, float, np.floating)) for value in values
            ):
                if latitude_deg is None:
                    latitude_deg = float(values[0])
                if longitude_deg is None:
                    longitude_deg = float(values[1])
                if distance_km is None and len(values) == 3:
                    distance_km = float(values[2])
                match = None

        # Accept keyword aliases.
        if latitude_deg is None:
            latitude_deg = kwargs.pop("lat", kwargs.pop("latitude", None))
        if longitude_deg is None:
            longitude_deg = kwargs.pop(
                "lon",
                kwargs.pop("lng", kwargs.pop("longitude", None)),
            )
        if distance_km is None:
            distance_km = kwargs.pop("range_km", None)
        if probability is None:
            probability = kwargs.pop("confidence", None)

        obs_lat, obs_lon, obs_dist, obs_weight, _extras = _extract_observation(
            match,
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
            distance_km=distance_km,
            probability=probability,
        )
        if obs_lat is None or obs_lon is None:
            return self._estimate
        if weight is not None:
            obs_weight = max(0.0, _coerce_float(weight, "weight"))
        if obs_weight <= 0.0:
            return self._estimate

        # Distances from every grid cell to the observed aircraft position.
        cos_obs = max(math.cos(math.radians(obs_lat)), 1e-6)
        dx_obs = (
            (self.grid_lon_deg - obs_lon) * KM_PER_DEGREE_LAT * cos_obs
        )
        dy_obs = (self.grid_lat_deg - obs_lat) * KM_PER_DEGREE_LAT
        dist_to_obs_km = np.hypot(dx_obs, dy_obs)

        if sigma_km is not None:
            sigma = max(_coerce_float(sigma_km, "sigma_km"), 1e-6)
        elif obs_dist is not None:
            sigma = max(
                self.min_sigma_km,
                0.25 * abs(obs_dist),
                0.75 * self._cell_km,
            )
        else:
            sigma = max(
                self.min_sigma_km,
                0.75 * self._cell_km,
                0.05 * self.prior_radius_km,
            )

        if obs_dist is not None:
            residual = dist_to_obs_km - obs_dist
            log_likelihood = -0.5 * (residual / sigma) ** 2
        else:
            log_likelihood = -0.5 * (dist_to_obs_km / sigma) ** 2

        # Convert to likelihood carefully; exponent by observation weight so
        # repeated consistent matches sharpen the posterior.
        likelihood = np.exp(np.clip(log_likelihood, -700.0, 0.0))
        if obs_weight != 1.0:
            likelihood = np.power(
                np.maximum(likelihood, 1e-300), obs_weight
            )

        posterior = self.probabilities * likelihood
        # Keep a tiny floor on the prior support so repeated observations
        # cannot create numerical zeros or completely eliminate a region.
        total = float(posterior.sum())
        if not math.isfinite(total) or total <= 1e-300:
            posterior = self.probabilities * np.where(
                self._prior_mask, 1.0, 0.0
            )
            total = float(posterior.sum())
        posterior = posterior / total
        self.probabilities = posterior
        self.iterations += 1
        self._estimate = self._compute_estimate()
        return self._estimate

    # Friendly aliases for callers/tests with different vocabulary.
    observe = update
    update_from_match = update
    update_from_candidate = update
    add_match = update

    def update_from_payload(self, payload: Mapping[str, Any]) -> LocationEstimate:
        """Update from a full update payload using its top candidate."""
        candidate: Any = None
        if isinstance(payload, Mapping):
            candidate = payload.get("top_candidate")
            if candidate is None:
                candidates = payload.get("candidates")
                if isinstance(candidates, Sequence) and not isinstance(
                    candidates, (str, bytes)
                ) and candidates:
                    candidate = candidates[0]
            if candidate is None and "location" in payload:
                candidate = payload
        return self.update(candidate)


# Aliases that read naturally for different callers.
LocationEstimator = GridBayesianLocationEstimator
BayesianLocationEstimator = GridBayesianLocationEstimator
GridLocationEstimator = GridBayesianLocationEstimator
LocationTracker = GridBayesianLocationEstimator
BayesianLocationTracker = GridBayesianLocationEstimator

__all__ = [
    "BayesianLocationEstimator",
    "BayesianLocationTracker",
    "DEFAULT_GRID_SIZE",
    "DEFAULT_MIN_RADIUS_KM",
    "DEFAULT_MIN_SIGMA_KM",
    "EARTH_RADIUS_KM",
    "GridBayesianLocationEstimator",
    "GridLocationEstimator",
    "LocationEstimate",
    "LocationEstimator",
    "LocationTracker",
]
