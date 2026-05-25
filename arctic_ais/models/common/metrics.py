"""Trajectory and destination evaluation metrics.

Designed to work on either NumPy arrays or PyTorch tensors. Spatial metrics
return nautical miles (the AIS-standard unit). Inputs are batched:

    pred_lat, pred_lon, true_lat, true_lon: shape [batch, T] (degrees)

Functions
---------
ade(pred_lat, pred_lon, true_lat, true_lon, mask=None) -> Tensor [batch]
    Average Displacement Error in nautical miles, averaged over time per
    voyage. Mask is optional (True/1 = valid step).

fde(pred_lat, pred_lon, true_lat, true_lon, mask=None) -> Tensor [batch]
    Final Displacement Error in NM — distance at the last valid step.

destination_top_k_accuracy(pred_logits, true_cluster_id, k) -> float
    Fraction of samples where true_cluster_id is in the top-k of
    pred_logits. Samples with true_cluster_id == -1 are ignored.
"""
from __future__ import annotations

from typing import Optional, Union

import numpy as np

try:
    import torch
    from torch import Tensor
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    Tensor = None  # type: ignore

ArrayLike = Union["Tensor", np.ndarray]

# Earth radius, nautical miles. 1 NM = 1852 m, R = 6371 km / 1.852.
_R_NM = 3440.065


# ---- helpers --------------------------------------------------------------

def _is_torch(x) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _haversine_nm(
    lat1: ArrayLike, lon1: ArrayLike, lat2: ArrayLike, lon2: ArrayLike
) -> ArrayLike:
    """Pointwise haversine distance in nautical miles.

    Works on numpy arrays OR torch tensors and returns the same type.
    """
    if _is_torch(lat1):
        lat1r = torch.deg2rad(lat1.to(torch.float64))
        lon1r = torch.deg2rad(lon1.to(torch.float64))
        lat2r = torch.deg2rad(lat2.to(torch.float64))
        lon2r = torch.deg2rad(lon2.to(torch.float64))
        dlat = lat2r - lat1r
        dlon = lon2r - lon1r
        a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1r) * torch.cos(lat2r) * torch.sin(dlon / 2) ** 2
        a = torch.clamp(a, 0.0, 1.0)
        return (2 * _R_NM * torch.asin(torch.sqrt(a))).to(lat1.dtype)
    lat1r = np.radians(np.asarray(lat1, dtype=np.float64))
    lon1r = np.radians(np.asarray(lon1, dtype=np.float64))
    lat2r = np.radians(np.asarray(lat2, dtype=np.float64))
    lon2r = np.radians(np.asarray(lon2, dtype=np.float64))
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 2 * _R_NM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# ---- public API -----------------------------------------------------------

def ade(
    pred_lat: ArrayLike,
    pred_lon: ArrayLike,
    true_lat: ArrayLike,
    true_lon: ArrayLike,
    mask: Optional[ArrayLike] = None,
) -> ArrayLike:
    """Average Displacement Error in nautical miles, per batch element.

    Inputs are [batch, T] arrays. Returns [batch] in NM.

    If ``mask`` is given (same shape, 1 = valid), invalid steps are
    excluded from the per-row average. Rows with no valid steps produce
    NaN.
    """
    d = _haversine_nm(pred_lat, pred_lon, true_lat, true_lon)
    if _is_torch(d):
        if mask is None:
            return d.mean(dim=-1)
        m = mask.to(d.dtype)
        denom = m.sum(dim=-1).clamp_min(1e-9)
        return (d * m).sum(dim=-1) / denom
    if mask is None:
        return d.mean(axis=-1)
    m = np.asarray(mask, dtype=d.dtype)
    denom = np.maximum(m.sum(axis=-1), 1e-9)
    return (d * m).sum(axis=-1) / denom


def fde(
    pred_lat: ArrayLike,
    pred_lon: ArrayLike,
    true_lat: ArrayLike,
    true_lon: ArrayLike,
    mask: Optional[ArrayLike] = None,
) -> ArrayLike:
    """Final Displacement Error in nautical miles.

    With ``mask=None``, this is the distance at the last column.
    With ``mask`` given, it's the distance at the *last valid* column per
    row.
    """
    if mask is None:
        return _haversine_nm(
            pred_lat[..., -1], pred_lon[..., -1],
            true_lat[..., -1], true_lon[..., -1],
        )
    # Find the index of the last valid step per row.
    if _is_torch(mask):
        idx = (mask.to(torch.int64).cumsum(dim=-1) * mask.to(torch.int64)).argmax(dim=-1)
        gather = lambda x: torch.gather(x, -1, idx.unsqueeze(-1)).squeeze(-1)
        return _haversine_nm(
            gather(pred_lat), gather(pred_lon), gather(true_lat), gather(true_lon)
        )
    m_int = np.asarray(mask, dtype=np.int64)
    idx = (np.cumsum(m_int, axis=-1) * m_int).argmax(axis=-1)
    take = lambda x: np.take_along_axis(np.asarray(x), idx[..., None], axis=-1).squeeze(-1)
    return _haversine_nm(take(pred_lat), take(pred_lon), take(true_lat), take(true_lon))


def destination_top_k_accuracy(
    pred_logits: ArrayLike,
    true_cluster_id: ArrayLike,
    k: int = 1,
) -> float:
    """Top-k cluster classification accuracy.

    pred_logits : [batch, n_clusters] — higher = more likely.
    true_cluster_id : [batch] — Int64. Samples with id == -1 are skipped
        (they're UNK / out-of-vocabulary and shouldn't count for accuracy).

    Returns a Python float in [0, 1].
    """
    if _is_torch(pred_logits):
        true_ids = true_cluster_id.to(torch.int64)
        keep = true_ids >= 0
        if keep.sum().item() == 0:
            return float("nan")
        logits = pred_logits[keep]
        ids = true_ids[keep]
        topk = logits.topk(k=min(k, logits.shape[-1]), dim=-1).indices  # [N, k]
        hits = (topk == ids.unsqueeze(-1)).any(dim=-1)
        return hits.float().mean().item()
    logits = np.asarray(pred_logits)
    true_ids = np.asarray(true_cluster_id, dtype=np.int64)
    keep = true_ids >= 0
    if not keep.any():
        return float("nan")
    logits = logits[keep]
    ids = true_ids[keep]
    k_eff = min(k, logits.shape[-1])
    # argpartition for top-k indices (unordered, but membership is all we need)
    topk_idx = np.argpartition(-logits, kth=k_eff - 1, axis=-1)[:, :k_eff]
    hits = (topk_idx == ids[:, None]).any(axis=-1)
    return float(hits.mean())
