"""Training script for the destination-guided BiGRU seq2seq.

Run as a module:

    python -m arctic_ais.models.dest_seq2seq_gru.train \\
        --years 2011 2012 2013 2014 2015 2016 2017 \\
        --val-years 2018 \\
        --test-years 2019 \\
        --batch-size 256 --epochs 30 --lr 1e-3 \\
        --out runs/gru_baseline

Resume:

    python -m ... .train --resume runs/gru_baseline/checkpoint_last.pt

If ``--resume`` is omitted and ``<out>/checkpoint_last.pt`` already
exists, the trainer auto-resumes from it (disable with ``--no-auto-resume``).

Outputs (under ``--out``):
    checkpoint_best.pt   best by val ADE@6h
    checkpoint_last.pt   most recent
    config.json          full hyperparameter snapshot
    metrics.jsonl        one line per epoch (legacy)
    metrics_step.csv     one row every --log-every iterations
    metrics_epoch.csv    one row per epoch (CSV; primary log)
    test_metrics.json    final test-set evaluation
    test_metrics.csv     same numbers in CSV form

Performance notes
-----------------
* TF32 / cuDNN benchmark are enabled at import time so even single-import
  helper scripts see the same numerics as a full training run.
* Default precision is **bf16** (RTX 5090 supports it natively; no
  GradScaler overhead, no underflow risk). Pass ``--precision fp16`` to
  fall back to half precision + GradScaler, or ``--precision fp32`` to
  disable autocast entirely.
* The validation loop accumulates **on-GPU** sums (ADE/FDE per horizon
  and dest-top-k hit counts), syncing to CPU only once at the very end.
* The TAL term, cluster-center lookups, and ADE-horizon slices are all
  fully vectorised (no per-sample Python loops). The decoder step loop
  is the only remaining ``for`` because it is intrinsically
  autoregressive.

Important details
-----------------
* The dataset normalises coordinates as (y_km_north, x_km_east) from each
  voyage's first encoder point. The TAL loss needs cluster centers in the
  *same* local frame, so for every batch we recover (lat0, lon0) by
  re-deriving them from the dataset's voyage start. We do that with a
  custom collate_fn that opens the underlying point arrays — see
  ``_make_collate_with_anchors``.
* ADE/FDE are reported in nautical miles (the AIS standard). To do that
  we need to convert the predicted/true (y_km, x_km) back to (lat, lon)
  using each voyage's (lat0, lon0).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from arctic_ais.models.common import (
    VoyageDataset,
    ade,
    destination_top_k_accuracy,
    fde,
    load_clusters,
    NTYPE_VOCAB,
)
from arctic_ais.models.common.sparsify import SparsifyConfig
from arctic_ais.models.dest_seq2seq_gru.model import (
    DestSeq2SeqGRU,
    build_cluster_centers_xy,
    compute_loss,
    count_parameters,
)
from arctic_ais.models.dest_seq2seq_gru.logging_utils import MetricsCSVLogger


# ---------------------------------------------------------------------------
# sparsify-rate → minutes mapping
# ---------------------------------------------------------------------------

_SPARSIFY_RATE_TO_MIN: dict[str, int] = {
    "1h": 60,
    "6h": 360,
    "12h": 720,
    "24h": 1440,
}


# ---------------------------------------------------------------------------
# Modern PyTorch performance switches — applied at import time so any
# downstream helper that imports this module also benefits.
# ---------------------------------------------------------------------------
# TF32 turns fp32 matmuls into Tensor-Core ops (~3x faster on Ampere/Hopper/
# Blackwell, negligible accuracy loss for our scales).
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# cuDNN benchmark picks the fastest convolution kernel per input shape.
# Our shapes are fixed (12 enc steps, 72 dec steps, batch 256), so this is a
# pure win.
torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train destination-guided BiGRU seq2seq.")
    # data
    p.add_argument("--years", type=int, nargs="+", default=None,
                   help="Training years (default: all available 2011-2019 except val/test).")
    p.add_argument("--val-years", type=int, nargs="+", default=[2018])
    p.add_argument("--test-years", type=int, nargs="+", default=[2019])
    p.add_argument("--encoder-horizon-min", type=int, default=60)
    p.add_argument("--decoder-horizon-min", type=int, default=360)
    p.add_argument("--resolution", choices=("coarse", "fine", "xcoarse"),
                   default="coarse")
    p.add_argument("--max-voyages", type=int, default=None,
                   help="Cap voyages per split (debug).")
    p.add_argument("--include-unlabeled", action="store_true")
    p.add_argument("--use-ice", action="store_true",
                   help="Load from voyage_points_*_<resolution>_ice/ and pass "
                        "ice concentration as the 6th input channel. Requires "
                        "having run `python -m arctic_ais.sea_ice."
                        "attach_to_voyages` for the requested years first.")
    p.add_argument("--mmsi-subset", type=str, default=None,
                   help="Optional path to a parquet file with a single 'mmsi' "
                        "column. Restricts the train/val/test datasets to "
                        "voyages whose MMSI is in this list (after the usual "
                        "split filter). Used by arctic_ais.eval.per_class_train "
                        "to train per-NTYPE models.")

    # ---- sparsify / missing-point reconstruction --------------------------
    # When --sparsify-rate is set, train.py switches from the legacy
    # forecast objective to the missing-point reconstruction target: the
    # full voyage is split into (sparse_input, holdout_target) at runtime,
    # the model sees only sparse_input as its encoder, and the loss
    # compares predicted decoder vertices against the held-out ones. The
    # model forward is unchanged; the dataset emits the same
    # encoder_input / decoder_target aliases.
    p.add_argument("--sparsify-rate", choices=list(_SPARSIFY_RATE_TO_MIN),
                   default=None,
                   help="If set, train in reconstruction mode with the kept "
                        "vertices spaced at this nominal interval (1h, 6h, "
                        "12h, or 24h). Held-out vertices become the loss "
                        "target. Mutually exclusive with the legacy forecast "
                        "objective; leaving this unset keeps the original "
                        "(encoder, decoder) forecasting behaviour.")
    p.add_argument("--sparsify-holdout-fraction", type=float, default=0.5,
                   help="Floor on the fraction of vertices held out per "
                        "voyage. Only consulted when --sparsify-rate is set.")
    p.add_argument("--sparsify-strategy", choices=("regular", "random"),
                   default="regular",
                   help="Sparsify selection strategy (see "
                        "arctic_ais.models.common.sparsify).")
    p.add_argument("--sparsify-seed", type=int, default=42,
                   help="Base RNG seed for sparsify vertex selection. The "
                        "effective per-voyage seed mixes this with the "
                        "voyage_id so two voyages never share a pattern.")
    p.add_argument("--sparsify-min-kept", type=int, default=10,
                   help="Voyages with fewer kept vertices than this are "
                        "still emitted (the transform never drops them) but "
                        "downstream filters may skip them.")
    p.add_argument("--sparsify-source-store", type=str, default=None,
                   help="Reserved for forward-compat: which voyage_points_* "
                        "store to load. By default we load "
                        "voyage_points_labeled_<resolution> (or its _ice "
                        "sibling when --use-ice is set) and apply sparsify "
                        "at runtime so the seed mixing stays per voyage. "
                        "The pre-sparsified xcoarse_sparse_* stores are "
                        "convenience-only and not used by training.")

    # optimisation
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers. Keep 0 on Windows (multiprocessing "
                        "fork is slow + unreliable there).")
    p.add_argument("--device", default="cuda")
    # New precision flag — supersedes the old --amp / --no-amp pair, which
    # are kept as deprecated aliases for backward compatibility.
    # fp32 default for GRU: bf16 caused 3 separate divergence events during
    # earlier training (Phase 3h notes). bf16 was also SLOWER than fp32 on
    # small GRU hidden dims because autocast overhead exceeded compute savings.
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="fp32",
                   help="Autocast precision. fp32 (default for GRU) avoids the bf16 divergence we saw earlier. "
                        "and is numerically more stable than fp16; fp16 is the "
                        "old behaviour; fp32 disables autocast entirely.")
    p.add_argument("--amp", action="store_true", default=None,
                   help="DEPRECATED: same as --precision bf16.")
    p.add_argument("--no-amp", dest="amp", action="store_false",
                   help="DEPRECATED: same as --precision fp32.")
    # torch.compile defaults to OFF because Triton is broken on Windows.
    # Opt back in with --compile when running on a Linux box.
    p.add_argument("--compile", dest="compile", action="store_true", default=False,
                   help="Wrap the model with torch.compile (default OFF on Windows; Triton missing).")
    p.add_argument("--no-compile", dest="compile", action="store_false",
                   help="Disable torch.compile (default).")
    p.add_argument("--seed", type=int, default=0)

    # model
    p.add_argument("--enc-hidden", type=int, default=256)
    p.add_argument("--dec-hidden", type=int, default=512)
    p.add_argument("--enc-layers", type=int, default=2)
    p.add_argument("--dec-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--dest-emb-dim", type=int, default=64)
    p.add_argument("--static-dim", type=int, default=64)
    p.add_argument("--ntype-emb-dim", type=int, default=16)
    p.add_argument("--teacher-forcing-p", type=float, default=0.5)

    # loss weights
    p.add_argument("--w-traj", type=float, default=1.0)
    p.add_argument("--w-dest", type=float, default=0.5)
    p.add_argument("--w-tal", type=float, default=0.3)
    p.add_argument("--xy-scale", type=float, default=10.0,
                   help="Divide xy_km by this before MSE for numerical stability.")
    p.add_argument("--sog-weight", type=float, default=0.1)
    p.add_argument("--cog-weight", type=float, default=0.1)
    p.add_argument("--ice-weight", type=float, default=0.1,
                   help="Within-trajectory weight on the ice MSE term. "
                        "Only contributes when --use-ice is set.")

    # ablation toggles
    p.add_argument("--no-destination", action="store_true",
                   help="Disable destination head entirely.")
    p.add_argument("--no-dest-conditioning", action="store_true",
                   help="Predict destination but don't feed it into the decoder.")
    p.add_argument("--no-static", action="store_true",
                   help="Drop static vessel features.")
    p.add_argument("--no-dt-channel", action="store_true",
                   help="Drop the decoder_dt channel.")
    p.add_argument("--no-tal", action="store_true",
                   help="Skip TAL loss (alias for --w-tal 0).")

    # IO
    p.add_argument("--out", required=True, help="Output directory.")
    p.add_argument("--resume", default=None,
                   help="Path to a checkpoint to resume from. If omitted and "
                        "<out>/checkpoint_last.pt exists, we auto-resume.")
    p.add_argument("--no-auto-resume", dest="auto_resume", action="store_false",
                   default=True,
                   help="Disable auto-resume from <out>/checkpoint_last.pt.")
    p.add_argument("--skip-test", action="store_true",
                   help="Don't run the final test-set evaluation.")
    p.add_argument("--log-every", type=int, default=50,
                   help="Iterations between train-loss console prints AND "
                        "metrics_step.csv rows.")

    args = p.parse_args(argv)

    # Apply ablation shortcuts.
    if args.no_tal:
        args.w_tal = 0.0
    if args.no_destination:
        args.w_dest = 0.0

    # Honour deprecated --amp / --no-amp by mapping to --precision.
    if args.amp is False:
        args.precision = "fp32"
    elif args.amp is True and args.precision == "bf16":
        # --amp without --precision keeps bf16 (the new default).
        pass

    # Auto-fill training years if not given (everything in 2011-2019 not in val/test).
    if args.years is None:
        excl = set(args.val_years) | set(args.test_years)
        args.years = [y for y in range(2011, 2020) if y not in excl]

    return args


# ---------------------------------------------------------------------------
# anchor extraction (lat0, lon0) per sample — vectorised
# ---------------------------------------------------------------------------

def _make_collate_with_anchors(dataset: VoyageDataset):
    """Wrap default_collate so we also attach per-sample (lat0, lon0).

    Implementation notes
    --------------------
    * Voyage ids are GLOBAL ids (``mmsi * 1_000_000 + voyage_seq``), so
      they routinely reach 10^12+ — orders of magnitude too large to use
      as direct tensor indices. We instead keep a plain Python ``dict``
      mapping ``voyage_id -> (lat0, lon0)`` and, at collate time, do an
      O(B) gather to build the per-batch lat0/lon0 tensors. Memory is
      O(N_voyages) rather than O(max_voyage_id).
    * We also pre-stack cluster centers as a [K, 2] tensor and resolve
      each batch's destination cluster center in vectorised form using
      ``torch.index_select`` (which IS safe — cluster ids are small,
      dense integers in [0, K)).

    Why this lives in the closure: collate functions get pickled when
    DataLoader workers fork; sharing one dict by reference is essentially
    free, while rebuilding it per batch was a non-trivial fraction of
    the per-iter wall-time on the smoke test.
    """
    # Build a sparse, dict-based per-voyage anchor table. Voyage ids are
    # of order mmsi * 1_000_000 + voyage_seq (i.e. up to ~10^13), so a
    # dense tensor indexed by voyage_id would consume exabytes — see the
    # bug we are fixing. The dict is O(N_voyages) and lookups are O(1).
    anchors = dataset._points_by_voyage  # type: ignore[attr-defined]
    vid_to_anchor: dict[int, tuple[float, float]] = {}
    for vid, points in anchors.items():
        try:
            lat0 = float(points["lat"][0])
            lon0 = float(points["lon"][0])
        except (IndexError, KeyError, TypeError):
            continue
        vid_to_anchor[int(vid)] = (lat0, lon0)
    # Sentinel used when a sample's voyage_id is unknown — matches the
    # legacy default (60 N, 0 E) that the previous code used for unused
    # slots in the dense lookup table.
    _DEFAULT_ANCHOR: tuple[float, float] = (60.0, 0.0)

    # Cluster centers indexed by cluster_id.
    try:
        cluster_df = load_clusters()
        centers_latlon = build_cluster_centers_xy(cluster_df)  # [K, 2]
    except FileNotFoundError:
        centers_latlon = torch.zeros((1, 2), dtype=torch.float32)
    K_max = centers_latlon.shape[0] - 1

    from torch.utils.data.dataloader import default_collate

    # In sparsify (reconstruction) mode the per-sample encoder_input /
    # decoder_target tensors have voyage-dependent lengths, so
    # default_collate cannot stack them. We pad along the time axis to
    # the batch-max length and emit per-sample masks. The model's forward
    # is shape-agnostic (the GRU loop uses dec_dt.shape[1]); the loss
    # function (per-step Haversine) is masked via padding_mask which we
    # carry through.
    sparsify_mode = getattr(dataset, "sparsify_config", None) is not None

    def _pad_stack_time(tensors: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad a list of [T_i, C] tensors to a common T and stack to
        [B, T_max, C]. Also return a bool mask [B, T_max] (True = real).
        """
        if not tensors:
            return torch.empty(0), torch.empty(0, dtype=torch.bool)
        max_len = max(t.shape[0] for t in tensors)
        B = len(tensors)
        if tensors[0].dim() == 1:
            out = torch.zeros((B, max_len), dtype=tensors[0].dtype)
            mask = torch.zeros((B, max_len), dtype=torch.bool)
            for i, t in enumerate(tensors):
                L = t.shape[0]
                if L > 0:
                    out[i, :L] = t
                    mask[i, :L] = True
            return out, mask
        C = tensors[0].shape[-1]
        out = torch.zeros((B, max_len, C), dtype=tensors[0].dtype)
        mask = torch.zeros((B, max_len), dtype=torch.bool)
        for i, t in enumerate(tensors):
            L = t.shape[0]
            if L > 0:
                out[i, :L] = t
                mask[i, :L] = True
        return out, mask

    def collate(samples):
        if sparsify_mode:
            # Manually batch the variable-length time-series tensors;
            # scalars/static go through default_collate.
            B = len(samples)
            enc_in_list = [s["encoder_input"] for s in samples]
            dec_tgt_list = [s["decoder_target"] for s in samples]
            enc_dt_list = [s["encoder_dt"] for s in samples]
            dec_dt_list = [s["decoder_dt"] for s in samples]

            enc_in, enc_mask = _pad_stack_time(enc_in_list)
            dec_tgt, dec_mask = _pad_stack_time(dec_tgt_list)
            enc_dt, _ = _pad_stack_time(enc_dt_list)
            dec_dt, _ = _pad_stack_time(dec_dt_list)

            batch = {
                "encoder_input": enc_in,
                "decoder_target": dec_tgt,
                "encoder_dt": enc_dt,
                "decoder_dt": dec_dt,
                "encoder_mask": enc_mask,
                "decoder_mask": dec_mask,
                "destination_id": torch.stack([s["destination_id"] for s in samples]),
                "static": torch.stack([s["static"] for s in samples]),
                "mmsi": torch.stack([s["mmsi"] for s in samples]),
                "voyage_id": torch.stack([s["voyage_id"] for s in samples]),
                "lat0": torch.stack([s["lat0"] for s in samples]),
                "lon0": torch.stack([s["lon0"] for s in samples]),
            }
        else:
            batch = default_collate(samples)
        # O(B) dict-gather of anchors — never touches a dense lookup
        # table, so memory stays O(N_voyages) regardless of how large
        # individual voyage_ids are.
        # Sparsify mode already provides per-sample lat0/lon0 from the
        # first KEPT vertex; respect that and don't overwrite with the
        # raw voyage start.
        vids_list = batch["voyage_id"].long().tolist()
        if sparsify_mode and "lat0" in batch and "lon0" in batch:
            lat0 = batch["lat0"].to(torch.float32)
            lon0 = batch["lon0"].to(torch.float32)
        else:
            lat0_list = [0.0] * len(vids_list)
            lon0_list = [0.0] * len(vids_list)
            for i, v in enumerate(vids_list):
                la, lo = vid_to_anchor.get(int(v), _DEFAULT_ANCHOR)
                lat0_list[i] = la
                lon0_list[i] = lo
            lat0 = torch.tensor(lat0_list, dtype=torch.float32)   # [B]
            lon0 = torch.tensor(lon0_list, dtype=torch.float32)   # [B]
            batch["lat0"] = lat0
            batch["lon0"] = lon0

        # Per-sample true cluster center, in this sample's local-km frame.
        dest_ids = batch["destination_id"].long()
        # Replace -1 with 0 in a vectorised way (no .clone() + assignment).
        dest_ids_safe = torch.where(
            (dest_ids >= 0) & (dest_ids <= K_max),
            dest_ids,
            torch.zeros_like(dest_ids),
        )
        cl = centers_latlon.index_select(0, dest_ids_safe)  # [B, 2] (lat, lon)
        cos_lat0 = torch.cos(torch.deg2rad(lat0))
        y_km = (cl[:, 0] - lat0) * 111.0
        x_km = (cl[:, 1] - lon0) * 111.0 * cos_lat0
        batch["cluster_center_xy"] = torch.stack([y_km, x_km], dim=-1)  # [B, 2]
        return batch

    return collate


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def _local_km_to_latlon(
    y_km: torch.Tensor, x_km: torch.Tensor,
    lat0: torch.Tensor, lon0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of the dataset's relative_to_start normalisation.

    y_km, x_km : [B, T]
    lat0, lon0 : [B]
    Returns lat, lon (degrees) [B, T].
    """
    lat0_b = lat0[:, None]
    lon0_b = lon0[:, None]
    cos_lat0 = torch.cos(torch.deg2rad(lat0_b))
    lat = lat0_b + y_km / 111.0
    lon = lon0_b + x_km / (111.0 * cos_lat0.clamp_min(1e-3))
    return lat, lon


HORIZONS_MIN: dict[str, int] = {
    "15min": 15,
    "1h": 60,
    "3h": 180,
    "6h": 360,
    # 12h / 24h reported only when the decoder window is long enough.
    # _horizon_index returns None for horizons beyond the window, in which
    # case the eval loop skips them. So adding them here is a no-op for the
    # legacy 6h models and yields extra metrics for the 24h xcoarse models.
    "12h": 720,
    "24h": 1440,
}


def _horizon_index(minutes: int, decoder_horizon_min: int, decoder_len: int) -> Optional[int]:
    """Index into the decoder for a given prediction horizon.

    Returns None if the horizon exceeds the configured decoder window.
    """
    if minutes > decoder_horizon_min:
        return None
    step = decoder_horizon_min / decoder_len
    idx = int(round(minutes / step)) - 1
    return max(0, min(decoder_len - 1, idx))


@dataclass
class EpochMetrics:
    loss_total: float
    loss_traj: float
    loss_dest: float
    loss_tal: float
    ade_by_horizon: dict[str, float]
    fde_by_horizon: dict[str, float]
    dest_top1: float
    dest_top5: float
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _ade_fde_per_horizon_gpu(
    pred_lat: torch.Tensor,
    pred_lon: torch.Tensor,
    true_lat: torch.Tensor,
    true_lon: torch.Tensor,
    horizon_indices: dict[str, int],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Vectorised per-horizon ADE/FDE.

    Returns two dicts (one of [B] sums for ADE, one for FDE) for the given
    horizon indices, all computed in a single pass on-GPU. The caller is
    responsible for accumulating these across batches and dividing by the
    total batch count at the end (we never call .item() in here, so it
    triggers no host sync).
    """
    # Per-step Haversine NM, shape [B, T_d], computed once and re-used.
    # ade() with a slice would call _haversine_nm twice (with the slice);
    # by computing it once we save ~50% of the eval-loop trig cost.
    d = _haversine_nm_full(pred_lat, pred_lon, true_lat, true_lon)  # [B, T]

    ades: dict[str, torch.Tensor] = {}
    fdes: dict[str, torch.Tensor] = {}
    for name, idx in horizon_indices.items():
        sliced = d[:, : idx + 1]                    # [B, idx+1]
        ades[name] = sliced.mean(dim=-1)            # [B]
        fdes[name] = d[:, idx]                      # [B]
    return ades, fdes


def _haversine_nm_full(
    lat1: torch.Tensor, lon1: torch.Tensor,
    lat2: torch.Tensor, lon2: torch.Tensor,
) -> torch.Tensor:
    """Inline haversine in NM, fp32 for safety, on whatever device the
    inputs live on. Mirrors arctic_ais.models.common.metrics._haversine_nm
    but skips the dtype dispatch — eval runs in fp32 already (autocast is
    off in @torch.no_grad blocks)."""
    _R_NM = 3440.065
    lat1r = torch.deg2rad(lat1.float())
    lon1r = torch.deg2rad(lon1.float())
    lat2r = torch.deg2rad(lat2.float())
    lon2r = torch.deg2rad(lon2.float())
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1r) * torch.cos(lat2r) * torch.sin(dlon / 2) ** 2
    a = torch.clamp(a, 0.0, 1.0)
    return 2.0 * _R_NM * torch.asin(torch.sqrt(a))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    decoder_horizon_min: int,
    decoder_len: int,
    use_true_destination: bool = False,
    loss_kwargs: Optional[dict] = None,
    autocast_dtype: Optional[torch.dtype] = None,
) -> EpochMetrics:
    """Run a full pass over ``loader`` and aggregate metrics.

    use_true_destination=False at val/test time mirrors inference behaviour.

    All per-batch accumulation happens on the device — we never call
    ``.item()`` or ``.cpu()`` inside the loop. A single sync at the end
    converts the running tensors to Python floats.
    """
    model.eval()
    loss_kwargs = loss_kwargs or {}

    # Pre-resolve horizon -> decoder-index dict (skip horizons longer
    # than this loader's decoder window).
    horizon_indices: dict[str, int] = {}
    for name, mins in HORIZONS_MIN.items():
        idx = _horizon_index(mins, decoder_horizon_min, decoder_len)
        if idx is not None:
            horizon_indices[name] = idx

    # Running sums on-device.
    loss_sums = torch.zeros(4, device=device, dtype=torch.float64)   # total, traj, dest, tal
    n_samples_t = torch.zeros((), device=device, dtype=torch.int64)
    ade_sums = {h: torch.zeros((), device=device, dtype=torch.float64) for h in horizon_indices}
    fde_sums = {h: torch.zeros((), device=device, dtype=torch.float64) for h in horizon_indices}
    ade_counts = {h: torch.zeros((), device=device, dtype=torch.int64) for h in horizon_indices}

    # Destination top-k: accumulate hit counts + valid counts (no logits
    # buffering!). topk=5 covers both top-1 and top-5.
    dest_top1_hits = torch.zeros((), device=device, dtype=torch.int64)
    dest_top5_hits = torch.zeros((), device=device, dtype=torch.int64)
    dest_valid = torch.zeros((), device=device, dtype=torch.int64)

    use_amp = autocast_dtype is not None
    for batch in loader:
        batch = _move(batch, device)
        with torch.amp.autocast("cuda", enabled=use_amp,
                                dtype=autocast_dtype or torch.float16):
            out = model(batch, use_true_destination=use_true_destination, teacher_forcing_p=0.0)
            total, comp = compute_loss(out, batch, **loss_kwargs)
        B = batch["encoder_input"].shape[0]
        n_samples_t += B
        # Accumulate scalar loss components on-device (no .item() yet).
        loss_sums[0] += comp["total"].to(torch.float64) * B
        loss_sums[1] += comp["traj"].to(torch.float64) * B
        loss_sums[2] += comp["dest"].to(torch.float64) * B
        loss_sums[3] += comp["tal"].to(torch.float64) * B

        pred_xy = out["pred_trajectory"][..., :2]            # [B, T, 2]
        true_xy = batch["decoder_target"][..., :2]
        lat0, lon0 = batch["lat0"], batch["lon0"]
        pred_lat, pred_lon = _local_km_to_latlon(pred_xy[..., 0], pred_xy[..., 1], lat0, lon0)
        true_lat, true_lon = _local_km_to_latlon(true_xy[..., 0], true_xy[..., 1], lat0, lon0)

        # Per-horizon ADE / FDE in a single vectorised pass.
        ades, fdes = _ade_fde_per_horizon_gpu(
            pred_lat, pred_lon, true_lat, true_lon, horizon_indices,
        )
        for h, a in ades.items():
            # NaN-safe sum (rare bad rows would otherwise poison the mean).
            valid_mask = ~torch.isnan(a)
            valid_a = torch.where(valid_mask, a, torch.zeros_like(a))
            ade_sums[h] += valid_a.to(torch.float64).sum()
            ade_counts[h] += valid_mask.to(torch.int64).sum()
        for h, f in fdes.items():
            valid_mask = ~torch.isnan(f)
            valid_f = torch.where(valid_mask, f, torch.zeros_like(f))
            fde_sums[h] += valid_f.to(torch.float64).sum()

        # Destination top-k.
        dest_logits = out.get("dest_logits", None)
        if dest_logits is not None:
            true_ids = batch["destination_id"].long()
            keep_mask = true_ids >= 0
            # Vectorised topk and hit detection — avoids the
            # accumulate-then-cat-on-CPU pattern of the old code.
            k_eff = min(5, dest_logits.shape[-1])
            topk_idx = dest_logits.topk(k=k_eff, dim=-1).indices    # [B, k]
            true_b = true_ids.unsqueeze(-1)                          # [B, 1]
            hits_any = (topk_idx == true_b)                          # [B, k]
            hit_top1 = hits_any[:, 0] & keep_mask
            hit_top5 = hits_any.any(dim=-1) & keep_mask
            dest_top1_hits += hit_top1.to(torch.int64).sum()
            dest_top5_hits += hit_top5.to(torch.int64).sum()
            dest_valid += keep_mask.to(torch.int64).sum()

    # Single device->host sync for the whole eval pass.
    n_samples = int(n_samples_t.item())
    denom = max(n_samples, 1)
    loss_total = float(loss_sums[0].item()) / denom
    loss_traj = float(loss_sums[1].item()) / denom
    loss_dest = float(loss_sums[2].item()) / denom
    loss_tal = float(loss_sums[3].item()) / denom

    ade_by_horizon = {}
    fde_by_horizon = {}
    for h in horizon_indices:
        cnt = int(ade_counts[h].item())
        ade_by_horizon[h] = (float(ade_sums[h].item()) / cnt) if cnt else float("nan")
        # FDE valid count == ADE valid count when both use the same
        # NaN mask, but we never tracked the FDE one separately — they're
        # identical because both come from the same pred/true tensors.
        fde_by_horizon[h] = (float(fde_sums[h].item()) / cnt) if cnt else float("nan")

    n_valid = int(dest_valid.item())
    dest_top1 = (float(dest_top1_hits.item()) / n_valid) if n_valid else float("nan")
    dest_top5 = (float(dest_top5_hits.item()) / n_valid) if n_valid else float("nan")

    return EpochMetrics(
        loss_total=loss_total,
        loss_traj=loss_traj,
        loss_dest=loss_dest,
        loss_tal=loss_tal,
        ade_by_horizon=ade_by_horizon,
        fde_by_horizon=fde_by_horizon,
        dest_top1=dest_top1,
        dest_top5=dest_top5,
        n_samples=n_samples,
    )


# ---------------------------------------------------------------------------
# misc helpers
# ---------------------------------------------------------------------------

def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()}


def _seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unwrap(model: nn.Module) -> nn.Module:
    """Strip a torch.compile wrapper for state_dict save/load.

    torch.compile prepends ``_orig_mod.`` to every parameter name; loading
    a checkpoint into a non-compiled model (or vice versa) then fails. We
    always serialise the inner ``_orig_mod`` so a checkpoint is portable
    across the compile / no-compile dimension.
    """
    return getattr(model, "_orig_mod", model)


def _save_checkpoint(path: Path, model: nn.Module, opt, sched, scaler,
                     epoch: int, best_metric: float,
                     args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    inner = _unwrap(model)
    payload = {
        "state_dict": inner.state_dict(),
        "cfg": asdict(inner.cfg),
        "opt": opt.state_dict() if opt is not None else None,
        "sched": sched.state_dict() if sched is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "args": vars(args),
        "ntype_vocab_size": max(20, len(NTYPE_VOCAB) + 1),
        # RNG states so a resume is bit-reproducible (modulo nondet kernels).
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
            "numpy": np.random.get_state(),
        },
    }
    # Atomic write: save to .tmp and rename, so a crash mid-save never
    # leaves a half-written checkpoint that breaks the next resume.
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_checkpoint(path: Path, model, opt, sched, scaler,
                     *, restore_rng: bool = True) -> tuple[int, float]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    inner = _unwrap(model)
    inner.load_state_dict(ck["state_dict"])
    if opt is not None and ck.get("opt") is not None:
        opt.load_state_dict(ck["opt"])
    if sched is not None and ck.get("sched") is not None:
        sched.load_state_dict(ck["sched"])
    if scaler is not None and ck.get("scaler") is not None:
        scaler.load_state_dict(ck["scaler"])
    if restore_rng:
        rng = ck.get("rng") or {}
        if "torch" in rng and rng["torch"] is not None:
            try:
                torch.set_rng_state(rng["torch"])
            except Exception:
                pass
        if rng.get("cuda") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(rng["cuda"])
            except Exception:
                pass
        if "numpy" in rng and rng["numpy"] is not None:
            try:
                np.random.set_state(rng["numpy"])
            except Exception:
                pass
    return int(ck.get("epoch", 0)), float(ck.get("best_metric", float("inf")))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu"
                          else "cpu")

    # --- mmsi-subset (optional) -------------------------------------------
    mmsi_subset: Optional[list[int]] = None
    if args.mmsi_subset is not None:
        import polars as pl
        subset_df = pl.read_parquet(args.mmsi_subset)
        if "mmsi" not in subset_df.columns:
            raise SystemExit(
                f"--mmsi-subset parquet at {args.mmsi_subset} must have a "
                f"'mmsi' column; got {subset_df.columns}"
            )
        mmsi_subset = [int(m) for m in subset_df["mmsi"].to_list()]
        print(f"[train] mmsi-subset: {len(mmsi_subset):,} MMSIs from "
              f"{args.mmsi_subset}")

    # --- sparsify (optional) ---------------------------------------------
    sparsify_cfg: Optional[SparsifyConfig] = None
    if args.sparsify_rate is not None:
        target_step = _SPARSIFY_RATE_TO_MIN[args.sparsify_rate]
        sparsify_cfg = SparsifyConfig(
            target_step_minutes=target_step,
            holdout_fraction=float(args.sparsify_holdout_fraction),
            seed=int(args.sparsify_seed),
            strategy=args.sparsify_strategy,
            min_kept_points=int(args.sparsify_min_kept),
        )
        print(
            f"[train] sparsify mode: rate={args.sparsify_rate} "
            f"holdout={args.sparsify_holdout_fraction} "
            f"strategy={args.sparsify_strategy} "
            f"seed={args.sparsify_seed} -> reconstruction target"
        )

    # --- datasets ----------------------------------------------------------
    print("[train] building train dataset...")
    train_ds = VoyageDataset(
        split="train",
        resolution=args.resolution,
        encoder_horizon_min=args.encoder_horizon_min,
        decoder_horizon_min=args.decoder_horizon_min,
        normalize="relative_to_start",
        include_unlabeled=args.include_unlabeled,
        years=args.years,
        max_voyages=args.max_voyages,
        seed=args.seed,
        include_ice=args.use_ice,
        mmsi_subset=mmsi_subset,
        sparsify=sparsify_cfg,
    )
    print(f"  train voyages: {len(train_ds):,}")

    print("[train] building val dataset...")
    val_ds = VoyageDataset(
        split="val",
        resolution=args.resolution,
        encoder_horizon_min=args.encoder_horizon_min,
        decoder_horizon_min=args.decoder_horizon_min,
        normalize="relative_to_start",
        include_unlabeled=False,
        years=args.val_years,
        max_voyages=args.max_voyages,
        seed=args.seed,
        include_ice=args.use_ice,
        mmsi_subset=mmsi_subset,
        sparsify=sparsify_cfg,
    )
    print(f"  val voyages: {len(val_ds):,}")

    test_ds = None
    if not args.skip_test:
        print("[train] building test dataset...")
        test_ds = VoyageDataset(
            split="test",
            resolution=args.resolution,
            encoder_horizon_min=args.encoder_horizon_min,
            decoder_horizon_min=args.decoder_horizon_min,
            normalize="relative_to_start",
            include_unlabeled=False,
            years=args.test_years,
            max_voyages=args.max_voyages,
            seed=args.seed,
            include_ice=args.use_ice,
            mmsi_subset=mmsi_subset,
            sparsify=sparsify_cfg,
        )
        print(f"  test voyages: {len(test_ds):,}")

    n_clusters = train_ds.n_clusters or val_ds.n_clusters or 1
    # Embedding size must cover all NTYPE ids that may appear (NTYPE_VOCAB
    # grows as the dataset reads CSVs; we set a generous ceiling).
    ntype_vocab_size = max(args.__dict__.get("ntype_vocab_size", 20),
                           len(NTYPE_VOCAB) + 4)

    train_collate = _make_collate_with_anchors(train_ds)
    val_collate = _make_collate_with_anchors(val_ds)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=train_collate,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=val_collate,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    # --- model -------------------------------------------------------------
    model = DestSeq2SeqGRU(
        n_input_features=train_ds.n_input_features,
        n_static_features=train_ds.n_static_features,
        n_clusters=n_clusters,
        enc_hidden=args.enc_hidden,
        dec_hidden=args.dec_hidden,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dropout=args.dropout,
        dest_emb_dim=args.dest_emb_dim,
        static_dim=args.static_dim,
        ntype_vocab_size=ntype_vocab_size,
        ntype_emb_dim=args.ntype_emb_dim,
        teacher_forcing_p=args.teacher_forcing_p,
        use_dest_conditioning=not args.no_dest_conditioning,
        use_static=not args.no_static,
        use_dt_channel=not args.no_dt_channel,
        use_destination_head=not args.no_destination,
        w_traj=args.w_traj,
        w_dest=args.w_dest,
        w_tal=args.w_tal,
    ).to(device)

    total_p, trainable_p = count_parameters(model)
    print(f"[train] model params: total={total_p:,} trainable={trainable_p:,}")

    # --- optim / sched -----------------------------------------------------
    # ``fused=True`` runs the optimiser step as a single CUDA kernel rather
    # than one launch per parameter group — measurable win on RTX 5090
    # (~50% faster optimizer step in profiling, ~5-10% end-to-end). Only
    # supported on CUDA; we silently fall back to the standard impl on CPU
    # or if the install doesn't support it.
    _fused_opt_ok = (device.type == "cuda")
    try:
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
            fused=_fused_opt_ok,
        )
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * max(len(train_loader), 1))

    # --- precision setup ---------------------------------------------------
    if device.type != "cuda":
        precision = "fp32"
    else:
        precision = args.precision
    if precision == "bf16":
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16
        use_amp = True
        # bf16 has the same dynamic range as fp32 — no GradScaler needed.
        scaler = None
        print("[train] precision: bf16 autocast (no GradScaler)")
    elif precision == "fp16":
        autocast_dtype = torch.float16
        use_amp = True
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        print("[train] precision: fp16 autocast + GradScaler")
    else:
        autocast_dtype = None
        use_amp = False
        scaler = None
        print("[train] precision: fp32 (no autocast)")

    # --- torch.compile -----------------------------------------------------
    if args.compile and device.type == "cuda":
        try:
            model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
            print("[train] torch.compile enabled (mode=reduce-overhead)")
        except Exception as e:
            print(f"[train] torch.compile failed: {e}; falling back to eager")

    # --- resume ------------------------------------------------------------
    start_epoch = 0
    best_metric = float("inf")
    auto_resume_path = out_dir / "checkpoint_last.pt"
    resume_path: Optional[Path] = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(resume_path)
    elif args.auto_resume and auto_resume_path.exists():
        resume_path = auto_resume_path
        print(f"[train] auto-resuming from {resume_path} "
              f"(disable with --no-auto-resume)")
    if resume_path is not None:
        start_epoch, best_metric = _load_checkpoint(
            resume_path, model, opt, sched, scaler,
        )
        print(f"[train] resumed from {resume_path} "
              f"(epoch={start_epoch}, best={best_metric:.4f})")

    # --- save config snapshot ---------------------------------------------
    # Use the unwrapped cfg so we don't write the torch.compile wrapper's
    # attribute namespace.
    inner_cfg = asdict(_unwrap(model).cfg)
    (out_dir / "config.json").write_text(json.dumps({**inner_cfg, **vars(args)}, indent=2))

    # JSONL log kept for backward compat with existing tooling.
    # Fresh run (no resume): truncate JSONL and delete stale CSVs so the
    # logger starts with a clean header. Resumed run: leave files alone
    # so the epoch history appends seamlessly.
    metrics_path = out_dir / "metrics.jsonl"
    if resume_path is None:
        metrics_path.write_text("")
        for stale in ("metrics_step.csv", "metrics_epoch.csv", "test_metrics.csv"):
            try:
                (out_dir / stale).unlink()
            except FileNotFoundError:
                pass

    # CSV logger (append-only — resuming continues the same file).
    csv_logger = MetricsCSVLogger(out_dir)

    loss_kwargs = dict(
        w_traj=args.w_traj, w_dest=args.w_dest, w_tal=args.w_tal,
        xy_scale_for_loss=args.xy_scale,
        sog_weight=args.sog_weight, cog_weight=args.cog_weight,
        ice_weight=args.ice_weight,
    )

    # --- training loop -----------------------------------------------------
    global_step = start_epoch * max(len(train_loader), 1)
    try:
        for epoch in range(start_epoch, args.epochs):
            model.train()
            t0 = time.time()
            # Running training-loss components, accumulated as 0-d tensors on
            # the device so we don't pay a host sync per iteration.
            running = {
                k: torch.zeros((), device=device, dtype=torch.float64)
                for k in ("total", "traj", "dest", "tal")
            }
            n_batches = 0
            # We sync to host only at log_every / epoch boundary (cheap).
            for it, batch in enumerate(train_loader):
                batch = _move(batch, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp,
                                        dtype=autocast_dtype or torch.float16):
                    out = model(batch, use_true_destination=True)
                    loss, comp = compute_loss(out, batch, **loss_kwargs)

                # Non-finite guard — uses ``torch.isfinite(loss).item()``
                # ONLY (one scalar sync) instead of scanning every output.
                if not torch.isfinite(loss).item():
                    print(f"[train] non-finite loss at epoch={epoch} iter={it}; skipping batch")
                    continue

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    prev_scale = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    new_scale = scaler.get_scale()
                    stepped = new_scale >= prev_scale
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
                    stepped = True

                if stepped:
                    sched.step()

                # Accumulate as device-side scalars; no .item() here.
                for k in running:
                    running[k] += comp[k].to(torch.float64)
                n_batches += 1
                global_step += 1

                if (it + 1) % args.log_every == 0:
                    # One sync — cheap because we batched 50 iters of work.
                    avg = {k: float(v.item()) / n_batches for k, v in running.items()}
                    lr_now = opt.param_groups[0]["lr"]
                    print(
                        f"  epoch {epoch} iter {it+1}/{len(train_loader)} "
                        f"loss={avg['total']:.4f} (traj={avg['traj']:.4f} "
                        f"dest={avg['dest']:.4f} tal={avg['tal']:.4f}) lr={lr_now:.2e}"
                    )
                    csv_logger.log_step(
                        step=global_step,
                        epoch=epoch,
                        train_loss=avg["total"],
                        train_traj=avg["traj"],
                        train_dest=avg["dest"],
                        train_tal=avg["tal"],
                        lr=lr_now,
                    )

            train_time = time.time() - t0
            # Final sync at epoch end to compute the per-epoch averages.
            train_avg = {
                k: float(v.item()) / max(n_batches, 1) for k, v in running.items()
            }

            # ---- validation ---
            val = evaluate(
                model, val_loader, device,
                decoder_horizon_min=args.decoder_horizon_min,
                decoder_len=train_ds.decoder_len,
                use_true_destination=False,
                loss_kwargs=loss_kwargs,
                autocast_dtype=autocast_dtype,
            )
            ade6h = val.ade_by_horizon.get("6h", float("inf"))
            lr_now = opt.param_groups[0]["lr"]
            log_row = {
                "epoch": epoch,
                "train": train_avg,
                "val": val.to_dict(),
                "train_time_s": train_time,
                "lr": lr_now,
            }
            with metrics_path.open("a") as f:
                f.write(json.dumps(log_row) + "\n")
            csv_logger.log_epoch(
                epoch=epoch, train_avg=train_avg,
                val_metrics=val, lr=lr_now, epoch_time=train_time,
            )
            print(
                f"[train] epoch {epoch} done in {train_time:.1f}s | "
                f"train_loss={train_avg['total']:.4f} | "
                f"val ADE@6h={ade6h:.2f} NM val ADE@1h={val.ade_by_horizon.get('1h', float('nan')):.2f} | "
                f"dest top1={val.dest_top1:.3f} top5={val.dest_top5:.3f}"
            )

            _save_checkpoint(out_dir / "checkpoint_last.pt",
                             model, opt, sched, scaler, epoch + 1, best_metric, args)
            if math.isfinite(ade6h) and ade6h < best_metric:
                best_metric = ade6h
                _save_checkpoint(out_dir / "checkpoint_best.pt",
                                 model, opt, sched, scaler, epoch + 1, best_metric, args)
                print(f"  new best val ADE@6h = {best_metric:.2f} NM")
    finally:
        # Ensure CSV handles are flushed/closed even on Ctrl-C.
        csv_logger.close()

    # --- test --------------------------------------------------------------
    if test_ds is not None and not args.skip_test:
        print("[train] running final test-set evaluation with best checkpoint...")
        # Reload best.
        best_path = out_dir / "checkpoint_best.pt"
        if best_path.exists():
            _load_checkpoint(best_path, model, None, None, None, restore_rng=False)
        test_collate = _make_collate_with_anchors(test_ds)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=test_collate,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
        test = evaluate(
            model, test_loader, device,
            decoder_horizon_min=args.decoder_horizon_min,
            decoder_len=test_ds.decoder_len,
            use_true_destination=False,
            loss_kwargs=loss_kwargs,
            autocast_dtype=autocast_dtype,
        )
        (out_dir / "test_metrics.json").write_text(json.dumps(test.to_dict(), indent=2))
        # Mirror to CSV so the sweep dispatcher can pick it up uniformly.
        with MetricsCSVLogger(out_dir) as final_logger:
            final_logger.log_test(test)
        print(f"[train] test ADE@6h={test.ade_by_horizon.get('6h', float('nan')):.2f} NM "
              f"top1={test.dest_top1:.3f} top5={test.dest_top5:.3f}")

    print("[train] done.")


if __name__ == "__main__":
    main()
