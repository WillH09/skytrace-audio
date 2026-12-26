"""Doppler-curve matching against ADS-B aircraft trajectories."""

from skytrace.matcher.doppler_matcher import (
    DEFAULT_CORRELATION_WEIGHT,
    DEFAULT_PROBABILITY_TEMPERATURE,
    DEFAULT_RMSE_WEIGHT,
    SPEED_OF_SOUND_MPS,
    MatchResult,
    match_candidates,
    match_curve,
    predicted_doppler_ratio,
    predicted_radial_velocity,
    rank_candidates,
)
from skytrace.matcher.location_estimator import (
    BayesianLocationEstimator,
    BayesianLocationTracker,
    GridBayesianLocationEstimator,
    GridLocationEstimator,
    LocationEstimate,
    LocationEstimator,
    LocationTracker,
)

__all__ = [
    "BayesianLocationEstimator",
    "BayesianLocationTracker",
    "DEFAULT_CORRELATION_WEIGHT",
    "DEFAULT_PROBABILITY_TEMPERATURE",
    "DEFAULT_RMSE_WEIGHT",
    "GridBayesianLocationEstimator",
    "GridLocationEstimator",
    "LocationEstimate",
    "LocationEstimator",
    "LocationTracker",
    "SPEED_OF_SOUND_MPS",
    "MatchResult",
    "match_candidates",
    "match_curve",
    "predicted_doppler_ratio",
    "predicted_radial_velocity",
    "rank_candidates",
]
