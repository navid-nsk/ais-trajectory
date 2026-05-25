"""Local-frame -> geographic back-projection.

Trajectory models in this repo predict (y_km, x_km) offsets in the local
tangent plane anchored at each voyage's encoder-window first point
(``lat0``, ``lon0``). For evaluation, plotting, or any geographic post-
processing, those offsets must be converted back to (lat, lon).

Two implementations live here:

* :func:`back_project_small_displacement`
    The equirectangular local-tangent-plane approximation already used in
    the existing GRU and Transformer training loops.  Pure tensor ops, so
    it runs on GPU; ~1 km positional error at 100 km displacement at lat
    70; breaks at antimeridian crossings (longitude wraps to >180 or
    <-180 without normalisation).  Use this for **in-loop training loss
    computation** — it's fast, differentiable, and the small-displacement
    bias is negligible compared to model error.

* :func:`back_project_geodesic`
    A geodesic back-projection via the WGS84 ellipsoid using
    ``pyproj.Geod``.  Pure CPU (pyproj is not GPU-aware); accurate to
    sub-metre level over arbitrary displacements; **handles antimeridian
    crossings correctly** (the returned longitude is wrapped into
    ``(-180, 180]``).  Use this for **evaluation / final outputs** where
    longitude wrap matters (e.g. trajectories near 180 E).

    Falls back to :func:`back_project_small_displacement` if pyproj is not
    available, so importing this module never errors on a stripped-down
    environment.

Both functions accept torch tensors and return torch tensors, so they are
drop-in compatible with the existing model output projection step.

API contract::

    y_km, x_km :   (..., N) float tensors with km offsets from the anchor
    lat0, lon0 :   (...,)   float tensors of anchor latitude/longitude in
                            degrees. Trailing dims broadcast over N.
    returns    :   (lat, lon) tensors of shape (..., N) in degrees.
"""
from __future__ import annotations

from typing import Tuple

import torch

# ---------------------------------------------------------------------------
# small-displacement / local-tangent-plane
# ---------------------------------------------------------------------------

# Earth radius constants. We use the same value that the dataset and
# existing training scripts use (km per degree of latitude ~= 111).
_KM_PER_DEG_LAT = 111.0


def back_project_small_displacement(
    y_km: torch.Tensor,
    x_km: torch.Tensor,
    lat0: torch.Tensor,
    lon0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Equirectangular local-tangent-plane back-projection.

    Fast and differentiable; numerical error grows roughly as
    ``(displacement_km / 111)^2`` and is below 1 km for the 100 km
    displacements we typically see in a 6-24 h window at high latitude.
    Does **not** wrap longitude around the antimeridian: if a voyage
    crosses 180 E -> 180 W, the returned longitude will be >180 or <-180
    and downstream consumers must normalise (or use
    :func:`back_project_geodesic`).

    All ops are pure torch, so the call participates in autograd and runs
    on whatever device the inputs live on.

    Parameters
    ----------
    y_km, x_km : torch.Tensor, shape (..., N)
        Km offsets north and east from the anchor.
    lat0, lon0 : torch.Tensor, shape (...)
        Anchor latitude/longitude in degrees. Must broadcast against the
        leading dims of ``y_km`` / ``x_km`` (i.e. add a trailing 1 if
        needed; this function does it for you).

    Returns
    -------
    lat, lon : torch.Tensor, shape (..., N)
        Geographic coordinates in degrees.
    """
    # Add a trailing dim so per-voyage anchors broadcast over the N step
    # dimension. We don't reshape destructively — caller's shape stays
    # untouched.
    lat0_b = lat0.unsqueeze(-1)
    lon0_b = lon0.unsqueeze(-1)
    cos_lat0 = torch.cos(torch.deg2rad(lat0_b))
    lat = lat0_b + y_km / _KM_PER_DEG_LAT
    # Clamp cos to avoid div-by-zero very near the pole. 1e-3 corresponds
    # to ~89.94 N — well outside our Arctic data range, but the guard is
    # cheap.
    lon = lon0_b + x_km / (_KM_PER_DEG_LAT * cos_lat0.clamp_min(1e-3))
    return lat, lon


# ---------------------------------------------------------------------------
# geodesic / WGS84
# ---------------------------------------------------------------------------

# pyproj is the heavy dependency; import it lazily so this module is still
# importable in stripped environments (Sphinx builds, CI, fresh installs).
try:
    from pyproj import Geod as _Geod  # type: ignore

    _GEOD = _Geod(ellps="WGS84")
    _HAS_PYPROJ = True
except Exception:  # pragma: no cover - optional dep
    _GEOD = None
    _HAS_PYPROJ = False


def _wrap_lon_deg(lon: torch.Tensor) -> torch.Tensor:
    """Wrap longitude into ``(-180, 180]`` without breaking autograd shape."""
    # ``((lon + 180) mod 360) - 180`` -> (-180, 180]
    return ((lon + 180.0) % 360.0) - 180.0


def back_project_geodesic(
    y_km: torch.Tensor,
    x_km: torch.Tensor,
    lat0: torch.Tensor,
    lon0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Geodesic back-projection on the WGS84 ellipsoid.

    Slower than :func:`back_project_small_displacement` (CPU-only, falls
    out of autograd because ``pyproj.Geod.fwd`` is a numpy routine) but
    correct to sub-metre precision over arbitrary displacements and
    **handles antimeridian crossings** by wrapping the output longitude
    into ``(-180, 180]``.

    Implementation
    --------------
    For each point we convert the local (y_km, x_km) offset to a
    (distance, azimuth) pair, then call ``Geod.fwd`` for the great-circle
    forward solution.  Distance is computed as the straight-line distance
    ``sqrt(y^2 + x^2) * 1000`` (in metres) and azimuth is
    ``atan2(x, y)`` in degrees clockwise from north — exactly the
    convention pyproj expects.

    If pyproj is not installed we fall back transparently to
    :func:`back_project_small_displacement` and emit no warning (the
    caller can detect the fallback by checking the
    :data:`HAS_PYPROJ` flag).

    Parameters
    ----------
    y_km, x_km, lat0, lon0
        Same as :func:`back_project_small_displacement`.

    Returns
    -------
    lat, lon : torch.Tensor, shape (..., N)
        Geographic coordinates in degrees. Longitude is normalised to
        ``(-180, 180]``.
    """
    if not _HAS_PYPROJ or _GEOD is None:
        # Stay graceful; user can branch off ``HAS_PYPROJ`` if they need to
        # know.
        lat, lon = back_project_small_displacement(y_km, x_km, lat0, lon0)
        return lat, _wrap_lon_deg(lon)

    # Broadcast anchors against (y_km, x_km).
    lat0_b = lat0.unsqueeze(-1).expand_as(y_km)
    lon0_b = lon0.unsqueeze(-1).expand_as(x_km)

    # Move to CPU + numpy for pyproj. We preserve dtype on the way back.
    orig_device = y_km.device
    orig_dtype = y_km.dtype

    y_np = y_km.detach().to("cpu").to(torch.float64).numpy()
    x_np = x_km.detach().to("cpu").to(torch.float64).numpy()
    lat0_np = lat0_b.detach().to("cpu").to(torch.float64).numpy()
    lon0_np = lon0_b.detach().to("cpu").to(torch.float64).numpy()

    # Distance (m) and azimuth (deg clockwise from north).
    import numpy as _np

    dist_m = _np.sqrt(y_np * y_np + x_np * x_np) * 1000.0
    # Note: pyproj uses azimuth = clockwise from north -> atan2(east, north).
    az_deg = _np.degrees(_np.arctan2(x_np, y_np))

    # Geod.fwd vectorises naturally over arrays.
    lon_np, lat_np, _back_az = _GEOD.fwd(lon0_np, lat0_np, az_deg, dist_m)

    lat_t = torch.from_numpy(lat_np).to(device=orig_device, dtype=orig_dtype)
    lon_t = torch.from_numpy(lon_np).to(device=orig_device, dtype=orig_dtype)
    # pyproj already returns longitudes in (-180, 180] but a defensive
    # wrap costs nothing and protects against future-version changes.
    lon_t = _wrap_lon_deg(lon_t)
    return lat_t, lon_t


# Public sentinel so callers can branch on availability without exception
# handling.
HAS_PYPROJ: bool = _HAS_PYPROJ


__all__ = [
    "back_project_small_displacement",
    "back_project_geodesic",
    "HAS_PYPROJ",
]
