"""Classical trajectory-prediction baselines for Arctic ship reconstruction.

Phase 7f.3a baselines exist so reviewers can compare our deep-learning
model against established, simple, "what would a 2010-era pipeline have
done" alternatives. In particular the **least-cost-path** baseline is the
algorithm a previous student used on this exact Arctic AIS reconstruction
problem; we report against it head-to-head in the headline paper.

Common interface
----------------
All baselines subclass ``TrajectoryBaseline`` and expose:

    .name : str                      # short identifier
    .fit(train_voyages) -> None      # estimate per-baseline statistics
                                     # (noise covariance, bridge variance,
                                     #  median voyage endpoint, ...)
    .predict(encoder_input,          # [enc_len, 4]: y_km, x_km, sog, cog_deg
             encoder_ts,             # [enc_len]:   minutes from voyage start
             decoder_ts,             # [dec_len]:   minutes from voyage start
             start_lat, start_lon)   # voyage start (for km <-> latlon)
        -> np.ndarray[dec_len, 2]    # (lat_deg, lon_deg) at decoder_ts

The (y_km, x_km) frame is the same one used by ``VoyageDataset`` when
``normalize='relative_to_start'`` — i.e. small-displacement equirectangular
km north / km east from ``(start_lat, start_lon)``.

VoyageData
----------
A light dataclass used by ``.fit(...)``. The harness builds a list of
these from real voyages and hands them to the baseline. We keep this
deliberately minimal — fitting routines only need encoder/decoder
positions in the same km frame as predict.

Factory
-------
    >>> from arctic_ais.baselines import make_baseline
    >>> kf = make_baseline("kalman")
    >>> lcp = make_baseline("least_cost_path")
    >>> bb = make_baseline("brownian_bridge")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np


# ---------------------------------------------------------------------------
# Shared data type & interface
# ---------------------------------------------------------------------------

@dataclass
class VoyageData:
    """Minimal per-voyage payload used by baseline ``.fit(...)``.

    All arrays are NumPy (not torch). The km frame is relative to
    ``(start_lat, start_lon)`` exactly as ``VoyageDataset`` produces with
    ``normalize='relative_to_start'``.

    Attributes
    ----------
    encoder_input : np.ndarray, shape [enc_len, 4]
        Columns: y_km (north), x_km (east), sog (knots), cog (degrees).
        Note: the live ``VoyageDataset`` stores COG as sin/cos pair (5
        channels). The baselines want raw degrees, so the harness must
        atan2-decode before constructing ``VoyageData``.
    encoder_ts : np.ndarray, shape [enc_len]
        Minutes since voyage start.
    decoder_target : np.ndarray, shape [dec_len, 2]
        Truth (y_km, x_km) at each decoder step. Optional but useful for
        residual-based fitting (Brownian bridge variance, EKF noise).
    decoder_ts : np.ndarray, shape [dec_len]
        Minutes since voyage start.
    start_lat, start_lon : float
        Geographic anchor used to convert km <-> lat/lon.
    end_lat, end_lon : float | None
        True final position in degrees. None for an unfinished voyage.
    """
    encoder_input: np.ndarray
    encoder_ts: np.ndarray
    decoder_target: np.ndarray
    decoder_ts: np.ndarray
    start_lat: float
    start_lon: float
    end_lat: Optional[float] = None
    end_lon: Optional[float] = None


class TrajectoryBaseline(Protocol):
    """Structural type that all classical baselines satisfy."""
    name: str

    def fit(self, train_voyages: list[VoyageData]) -> None: ...

    def predict(
        self,
        encoder_input: np.ndarray,
        encoder_ts: np.ndarray,
        decoder_ts: np.ndarray,
        start_lat: float,
        start_lon: float,
    ) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Small numeric helpers shared by every baseline
# ---------------------------------------------------------------------------

def km_to_latlon(
    y_km: np.ndarray, x_km: np.ndarray, lat0: float, lon0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of the dataset's ``_relative_to_start_km``.

    Small-displacement equirectangular. Pairs with ``latlon_to_km`` so
    that ``km_to_latlon(*latlon_to_km(lat, lon, lat0, lon0), lat0, lon0)``
    round-trips to ~mm precision for Arctic-scale displacements.
    """
    k_lat = 111.0
    k_lon = 111.0 * np.cos(np.radians(lat0))
    lat = lat0 + np.asarray(y_km) / k_lat
    lon = lon0 + np.asarray(x_km) / max(k_lon, 1e-6)
    return lat, lon


def latlon_to_km(
    lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Same convention as ``VoyageDataset._relative_to_start_km``."""
    k_lat = 111.0
    k_lon = 111.0 * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * k_lat
    x = (np.asarray(lon) - lon0) * k_lon
    return y, x


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, type] = {}


def register_baseline(cls: type) -> type:
    """Decorator: register a baseline class by its ``name`` attribute."""
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not name:
        raise TypeError(
            f"{cls!r} must define a non-empty ``name`` class attribute"
        )
    _REGISTRY[name] = cls
    return cls


def make_baseline(name: str, **kwargs) -> TrajectoryBaseline:
    """Instantiate a baseline by name.

    Known names: 'kalman', 'least_cost_path', 'brownian_bridge'.
    Extra kwargs are forwarded to the class constructor.
    """
    # Import the three modules so their @register_baseline decorators run.
    # We do this lazily inside the factory to avoid a circular-import knot
    # if a baseline ever wants to import from arctic_ais.baselines for the
    # shared helpers above.
    from arctic_ais.baselines import kalman as _kf  # noqa: F401
    from arctic_ais.baselines import least_cost_path as _lcp  # noqa: F401
    from arctic_ais.baselines import brownian_bridge as _bb  # noqa: F401

    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown baseline {name!r}. Known: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[name](**kwargs)


def list_baselines() -> list[str]:
    """Return all registered baseline names (after lazily importing them)."""
    # Trigger lazy imports so the registry is complete.
    make_baseline.__wrapped__ if False else None  # no-op
    from arctic_ais.baselines import kalman as _kf  # noqa: F401
    from arctic_ais.baselines import least_cost_path as _lcp  # noqa: F401
    from arctic_ais.baselines import brownian_bridge as _bb  # noqa: F401
    return sorted(_REGISTRY.keys())


__all__ = [
    "VoyageData",
    "TrajectoryBaseline",
    "make_baseline",
    "list_baselines",
    "register_baseline",
    "km_to_latlon",
    "latlon_to_km",
]
