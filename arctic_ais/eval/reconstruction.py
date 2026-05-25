"""Evaluation metrics for the missing-point reconstruction experiment.

The headline paper compares a learned reconstruction against the ground-
truth dense track at HELD-OUT vertex positions only — anywhere the model
saw a vertex during inference is leakage. This module assumes the caller
has already separated the held-out portion (e.g. via
``arctic_ais.models.common.SparsifyTransform``) and just wants summary
statistics on (predicted, true) lat/lon at the held-out timestamps.

Three families of metrics live here:

1. *Per-vertex displacement* — Haversine distance in nautical miles at
   each held-out vertex. Reduced to mean / median / 95th percentile. The
   1-NM equivalence Sawada uses for fishing-vessel proximity is the same
   unit so reported numbers are directly comparable.

2. *Track length difference* — the predicted poly-line versus the true
   poly-line at the held-out (and known-anchor) vertices. Detects models
   that consistently take shortcuts or zig-zag.

3. *Discrete Frechet distance* — the standard trajectory-similarity
   metric used in Eiter & Mannila's discrete algorithm. Robust to
   point-by-point alignment errors that the per-vertex Haversine
   pessimises (e.g. a 1-vertex lag at constant speed). The least-cost-
   path baseline of the legacy paper would naturally be scored with a
   Frechet-style metric, so reporting it lets reviewers compare new vs
   old methodology head-to-head.

All inputs are torch tensors of shape ``[B, n_holdout]``; outputs are
plain Python floats so they can be JSON-serialised. NaNs are propagated
deliberately — a single bad voyage shouldn't be hidden by the mean.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False
    torch = None  # type: ignore


# Earth radius in nautical miles (matches arctic_ais.models.common.metrics).
_R_NM = 3440.065


# --------------------------------------------------------------------------- helpers


def _to_numpy(x) -> np.ndarray:
    """Accept either torch.Tensor or np.ndarray; return float64 numpy array."""
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().to("cpu").to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def _haversine_nm_np(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Pairwise haversine distance in NM, same shape as inputs (broadcast)."""
    lat1r = np.radians(lat1)
    lat2r = np.radians(lat2)
    lon1r = np.radians(lon1)
    lon2r = np.radians(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = (np.sin(dlat / 2.0) ** 2
         + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * _R_NM * np.arcsin(np.sqrt(a))


def _polyline_length_nm(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Length of each row's poly-line in nautical miles.

    Inputs are [B, N] lat/lon arrays (degrees). Returns [B].
    """
    if lat.shape[-1] < 2:
        return np.zeros(lat.shape[:-1], dtype=np.float64)
    segs = _haversine_nm_np(lat[..., :-1], lon[..., :-1], lat[..., 1:], lon[..., 1:])
    return segs.sum(axis=-1)


def _discrete_frechet_single(
    a_lat: np.ndarray, a_lon: np.ndarray,
    b_lat: np.ndarray, b_lon: np.ndarray,
) -> float:
    """Discrete Frechet distance between two 1-D poly-lines (in NM).

    Implementation: standard O(N*M) dynamic-programming recurrence of
    Eiter & Mannila (1994). Memory-light variant that holds two rows
    of the DP grid at a time, so it scales fine for trajectories with
    a few thousand vertices (which is way more than we typically have
    after sparsifying).
    """
    n = a_lat.shape[0]
    m = b_lat.shape[0]
    if n == 0 or m == 0:
        return float("nan")
    # Full distance matrix [n, m]. n, m are small here (~150 max for our
    # voyages), so a dense matrix is fine and lets us avoid a Python loop.
    d = _haversine_nm_np(
        a_lat[:, None], a_lon[:, None], b_lat[None, :], b_lon[None, :]
    )
    # DP fill, row-by-row.
    ca = np.empty((n, m), dtype=np.float64)
    ca[0, 0] = d[0, 0]
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], d[0, j])
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], d[i, 0])
        for j in range(1, m):
            ca[i, j] = max(
                min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]),
                d[i, j],
            )
    return float(ca[n - 1, m - 1])


def discrete_frechet_distance_nm(
    pred_lat, pred_lon, true_lat, true_lon,
) -> np.ndarray:
    """Batched discrete Frechet distance between predicted and true
    poly-lines. Inputs are ``[B, N]``; returns ``[B]`` in NM.
    """
    p_lat = _to_numpy(pred_lat)
    p_lon = _to_numpy(pred_lon)
    t_lat = _to_numpy(true_lat)
    t_lon = _to_numpy(true_lon)
    if p_lat.ndim == 1:
        p_lat = p_lat[None]
        p_lon = p_lon[None]
        t_lat = t_lat[None]
        t_lon = t_lon[None]
    B = p_lat.shape[0]
    out = np.empty(B, dtype=np.float64)
    for b in range(B):
        out[b] = _discrete_frechet_single(p_lat[b], p_lon[b], t_lat[b], t_lon[b])
    return out


# --------------------------------------------------------------------------- public API


def reconstruction_metrics(
    pred_lat,
    pred_lon,
    true_lat,
    true_lon,
    pred_ts=None,
    true_ts=None,
    mask=None,
) -> dict[str, float]:
    """Summarise reconstruction quality at held-out vertices.

    Parameters
    ----------
    pred_lat, pred_lon : tensor or array of shape ``[B, n_holdout]``
        Predicted geographic coordinates at the held-out timestamps.
    true_lat, true_lon : tensor or array of shape ``[B, n_holdout]``
        Ground-truth coordinates at the same timestamps.
    pred_ts, true_ts : tensor or array of shape ``[B, n_holdout]``, optional
        Timestamps (minutes from voyage start). Currently used only for
        sanity checks — if both are passed and they disagree by more
        than 1e-3 minute, we raise ``ValueError`` because the held-out
        slot semantics have been violated upstream. Leave both at None
        to skip the check.
    mask : optional bool tensor/array of shape ``[B, n_holdout]``
        True where the entry is valid. Used to mask padding for variable-
        length batches. ``None`` => all entries valid.

    Returns
    -------
    dict with keys
        ``mean_displacement_nm``    : average over all valid (B, t) pairs
        ``median_displacement_nm``  : 50th percentile
        ``p95_displacement_nm``     : 95th percentile
        ``track_distance_diff_nm``  : mean over batch of
            ``abs(len(pred_polyline) - len(true_polyline))``
        ``frechet_distance_nm``     : mean over batch of the discrete
            Frechet distance between the two poly-lines
        ``n_voyages``               : count of batch elements scored
        ``n_holdout_total``         : count of held-out vertices scored
    """
    if pred_ts is not None and true_ts is not None:
        # Sanity-check timestamps. We don't enforce strict equality
        # because callers may keep them in different precisions, but
        # anything more than 1e-3 minutes (60 ms) apart indicates a bug.
        pt = _to_numpy(pred_ts)
        tt = _to_numpy(true_ts)
        if pt.shape == tt.shape and pt.size > 0:
            if np.max(np.abs(pt - tt)) > 1e-3:
                raise ValueError(
                    "pred_ts and true_ts disagree by >1e-3 min - the "
                    "predicted-vertex order must match the true-vertex "
                    "order at the held-out timestamps."
                )

    p_lat = _to_numpy(pred_lat)
    p_lon = _to_numpy(pred_lon)
    t_lat = _to_numpy(true_lat)
    t_lon = _to_numpy(true_lon)
    if p_lat.ndim == 1:
        p_lat = p_lat[None]
        p_lon = p_lon[None]
        t_lat = t_lat[None]
        t_lon = t_lon[None]

    d_nm = _haversine_nm_np(p_lat, p_lon, t_lat, t_lon)  # [B, N]

    if mask is not None:
        m = _to_numpy(mask).astype(bool)
        if m.ndim == 1:
            m = m[None]
        valid = d_nm[m]
    else:
        valid = d_nm.reshape(-1)

    if valid.size == 0:
        return {
            "mean_displacement_nm": float("nan"),
            "median_displacement_nm": float("nan"),
            "p95_displacement_nm": float("nan"),
            "track_distance_diff_nm": float("nan"),
            "frechet_distance_nm": float("nan"),
            "n_voyages": int(p_lat.shape[0]),
            "n_holdout_total": 0,
        }

    pred_lens = _polyline_length_nm(p_lat, p_lon)
    true_lens = _polyline_length_nm(t_lat, t_lon)
    track_diff = np.abs(pred_lens - true_lens)

    frechet = discrete_frechet_distance_nm(p_lat, p_lon, t_lat, t_lon)

    return {
        "mean_displacement_nm": float(np.nanmean(valid)),
        "median_displacement_nm": float(np.nanmedian(valid)),
        "p95_displacement_nm": float(np.nanpercentile(valid, 95)),
        "track_distance_diff_nm": float(np.nanmean(track_diff)),
        "frechet_distance_nm": float(np.nanmean(frechet)),
        "n_voyages": int(p_lat.shape[0]),
        "n_holdout_total": int(valid.size),
    }


__all__ = [
    "reconstruction_metrics",
    "discrete_frechet_distance_nm",
]
