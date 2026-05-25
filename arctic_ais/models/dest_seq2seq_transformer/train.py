"""Training script for the destination-guided Transformer (Model D).

Usage
-----

    python -m arctic_ais.models.dest_seq2seq_transformer.train \
        --years 2011 2012 2013 2014 2015 2016 2017 \
        --val-years 2018 \
        --test-years 2019 \
        --batch-size 128 --epochs 30 --lr 2e-4 --warmup-steps 4000 \
        --d-model 256 --nhead 8 --enc-layers 4 --dec-layers 4 \
        --w-traj 1.0 --w-dest 0.5 --w-endpoint 0.3 \
        --out runs/transformer_baseline

Outputs (under ``--out``):
    config.json             frozen run configuration
    metrics.jsonl           one JSON object per epoch (train + val)
    metrics_step.csv        one row per logged training step
    metrics_epoch.csv       one row per epoch (train + val metrics)
    test_metrics.json       final test-set evaluation
    test_metrics.csv        flat one-row CSV mirror of test_metrics.json
    checkpoint_best.pt      lowest val ADE@6h
    checkpoint_last.pt      most recent

Precision / compile / TF32
--------------------------
* Default precision is ``bf16`` on CUDA (numerically more stable than fp16
  on Blackwell/Ada/Hopper-class hardware, no loss scaler needed). The
  legacy fp16 path is still selectable via ``--precision fp16``.
* TF32 is enabled globally for FP32 matmuls (RTX 5090: ~3x faster than
  pure FP32, marginal accuracy loss for our task).
* ``torch.compile`` is on by default (``--compile`` / ``--no-compile``)
  with ``mode='reduce-overhead'``; the first epoch may be slow as graphs
  warm up, but subsequent epochs see significant speedup.

Inference / autoregressive validation
-------------------------------------

The trajectory model is autoregressive at inference time, so teacher-forced
validation would be too optimistic. We run autoregressive decoding on the
val/test sets at every eval epoch — slower but realistic.

The validation loop also reports destination top-1 / top-5 accuracy on
non-UNK samples and ADE/FDE in nautical miles at horizons 15 min, 1 h, 3 h,
6 h. Lat/lon for ADE/FDE is reconstructed from the predicted (y_km, x_km)
relative to each sample's encoder-start lat/lon. NM errors are invariant to
the (lat0, lon0) reference because both pred and true are shifted by the
same amount, so we use a fixed reference of lat0=70 deg, lon0=0 throughout.

Resume
------
* ``--resume <ckpt>`` loads model + optimizer + scheduler-step + RNG state
  + best metric.
* If ``--resume`` is not given but ``<out>/checkpoint_last.pt`` exists, we
  auto-resume from it. Disable with ``--no-auto-resume``.
* CSV loggers append-on-resume; the header is written only on a fresh
  file.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from arctic_ais.models.common import (
    VoyageDataset,
    StaticVesselFeatures,
    destination_top_k_accuracy,
    load_clusters,
)
from arctic_ais.models.common.sparsify import SparsifyConfig


# Sparsify rate string -> target step in minutes.
_SPARSIFY_RATE_TO_MIN: dict[str, int] = {
    "1h": 60,
    "6h": 360,
    "12h": 720,
    "24h": 1440,
}
from arctic_ais.models.dest_seq2seq_transformer.logging_utils import (
    MetricsCSVLogger,
    STEP_FIELDS,
    epoch_fields,
    test_fields,
)
from arctic_ais.models.dest_seq2seq_transformer.model import (
    DestTransformer,
    build_cluster_centers_xy,
    compute_loss,
    count_parameters,
)


# ---- global perf switches -------------------------------------------------
#
# These run-once at import time, not per-step, so they're fine here.
# Setting them before model construction means torch.compile picks them up.

# TF32 — FP32 matmul falls back to tensor cores. Accuracy: <0.1% on this
# task (we're memory-/data-bound, not precision-bound).
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# cudnn benchmark autotunes convolution algorithms. We have no convs here
# (pure Transformer) but it doesn't hurt and lets us reuse this script if
# we ever add a conv head.
torch.backends.cudnn.benchmark = True

# Flash-/memory-efficient SDPA. Recent PyTorch enables this by default for
# nn.MultiheadAttention; calling explicitly is forward-compatible and
# silences the "not using flash attention" warnings on some configs.
if torch.cuda.is_available():
    try:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    except AttributeError:
        # Older PyTorch — these flags don't exist; SDPA is on by default.
        pass


# ---- config dataclass -----------------------------------------------------

@dataclass
class TrainConfig:
    # data
    years: list[int] = field(default_factory=lambda: list(range(2011, 2018)))
    val_years: list[int] = field(default_factory=lambda: [2018])
    test_years: list[int] = field(default_factory=lambda: [2019])
    resolution: str = "coarse"
    encoder_horizon_min: int = 60
    decoder_horizon_min: int = 360
    normalize: str = "relative_to_start"

    # model
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    ntype_emb_dim: int = 32
    use_dest_conditioning: bool = True
    use_static: bool = True
    use_positional_encoding: bool = True
    use_dt_channel: bool = True
    # Scheduled sampling probability for the training decoder.
    scheduled_sampling_p: float = 0.25

    # loss weights
    w_traj: float = 1.0
    w_dest: float = 0.5
    w_endpoint: float = 0.3
    # Sea-ice term weight (MSE in normalised [0, 1] units). Only active when
    # use_ice=True; harmless when off (the term is zeroed in the loss).
    w_ice: float = 0.1

    # Sea-ice input channel toggle. When True, VoyageDataset loads from the
    # ``..._coarse_ice`` sibling store and exposes a 6th input channel; the
    # model is then constructed with n_input_features=6 and predicts the
    # future ice trajectory too. Default False preserves baseline 5-channel
    # behaviour.
    use_ice: bool = False

    # optim
    batch_size: int = 128
    epochs: int = 30
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 4000
    grad_clip: float = 1.0
    # Mixed-precision mode. "bf16" is recommended on Blackwell / Ada /
    # Hopper / A100. "fp16" is the legacy mode (requires GradScaler).
    # "fp32" disables autocast entirely.
    precision: str = "bf16"
    # torch.compile toggle. Default True; first epoch warms up the graph
    # cache, subsequent epochs benefit ~20-40% on Transformers.
    compile: bool = True

    # eval
    eval_horizons_min: list[int] = field(
        default_factory=lambda: [15, 60, 180, 360]
    )

    # misc
    out: str = "runs/transformer_baseline"
    resume: Optional[str] = None
    auto_resume: bool = True
    seed: int = 0
    num_workers: int = 0   # VoyageDataset is in-memory; 0 avoids fork issues
    log_every: int = 50
    max_train_voyages: Optional[int] = None
    max_val_voyages: Optional[int] = None
    device: str = "cuda"
    # Optional path to a parquet file with an 'mmsi' column. When set, the
    # dataset restricts itself to those MMSIs (used for per-NTYPE training
    # via arctic_ais.eval.per_class_train).
    mmsi_subset: Optional[str] = None

    # ---- sparsify / missing-point reconstruction --------------------------
    # When ``sparsify_rate`` is set, training switches to the reconstruction
    # target: VoyageDataset partitions each voyage into (sparse_input,
    # holdout_target) at __getitem__ time, the model encodes the sparse
    # vertices, and the loss compares predicted decoder positions against
    # the held-out ones. The model architecture is unchanged.
    sparsify_rate: Optional[str] = None         # one of "1h", "6h", "12h", "24h"
    sparsify_holdout_fraction: float = 0.5
    sparsify_strategy: str = "regular"          # "regular" or "random"
    sparsify_seed: int = 42
    sparsify_min_kept: int = 10


# ---- LR schedule ----------------------------------------------------------

def linear_warmup_cosine(
    step: int, warmup: int, total: int, min_ratio: float = 0.01
) -> float:
    """Linear warmup -> cosine decay to ``min_ratio * peak``."""
    if step < warmup:
        return step / max(1, warmup)
    if step >= total:
        return min_ratio
    progress = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


# ---- precision helpers ----------------------------------------------------

def _resolve_amp_dtype(precision: str) -> Optional[torch.dtype]:
    """Map precision string to a torch dtype (or None for fp32)."""
    p = precision.lower()
    if p == "bf16":
        return torch.bfloat16
    if p == "fp16":
        return torch.float16
    if p == "fp32":
        return None
    raise ValueError(f"unknown precision={precision!r}")


def _autocast_ctx(device_type: str, amp_dtype: Optional[torch.dtype]):
    """Return an autocast context manager (or a no-op for fp32)."""
    if amp_dtype is None or device_type != "cuda":
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device_type, dtype=amp_dtype)


# ---- metric helpers -------------------------------------------------------

def _km_to_latlon_fixed_anchor(
    yx_km: torch.Tensor,
    lat0_deg: float = 70.0,
    lon0_deg: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert the equirectangular projection used by VoyageDataset, using
    a fixed reference anchor (lat0_deg, lon0_deg).

    NM errors between predicted and true trajectories are invariant to the
    choice of anchor because both are shifted by the same amount and
    haversine is translation-equivariant for small displacements.

    Inputs
    ------
    yx_km : [..., 2]  where channel 0 = y_km north, 1 = x_km east

    Returns
    -------
    lat, lon : same leading shape (last dim eliminated), in degrees.
    """
    lat = lat0_deg + yx_km[..., 0] / 111.0
    cos_lat0 = math.cos(math.radians(lat0_deg))
    lon = lon0_deg + yx_km[..., 1] / (111.0 * cos_lat0)
    return lat, lon


# Haversine constants — re-derived here so eval doesn't pull from model.py
_R_NM = 3440.065  # earth mean radius in NM


def _haversine_nm(
    lat1: torch.Tensor, lon1: torch.Tensor,
    lat2: torch.Tensor, lon2: torch.Tensor,
) -> torch.Tensor:
    """Vectorised haversine — same as ade()/fde() under the hood but
    returns the full distance tensor (no reduction), so we can slice it by
    horizon without re-computing."""
    lat1r = torch.deg2rad(lat1)
    lat2r = torch.deg2rad(lat2)
    dlat = lat2r - lat1r
    dlon = torch.deg2rad(lon2 - lon1)
    a = (
        torch.sin(dlat * 0.5) ** 2
        + torch.cos(lat1r) * torch.cos(lat2r) * torch.sin(dlon * 0.5) ** 2
    )
    a = a.clamp(0.0, 1.0)
    return 2.0 * _R_NM * torch.asin(torch.sqrt(a + 1e-12))


def _ade_fde_per_horizon(
    pred_lat: torch.Tensor, pred_lon: torch.Tensor,
    true_lat: torch.Tensor, true_lon: torch.Tensor,
    horizons_minutes: list[int],
    eval_step_min: float,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Compute ADE and FDE at each of ``horizons_minutes`` in a SINGLE
    vectorised haversine call.

    pred_lat etc.: [B, T] in degrees.
    horizons_minutes: list of horizon lengths in minutes.
    eval_step_min: minutes per decoder step (default 5.0).

    Returns two dicts mapping horizon-minute -> per-sample tensors [B] (in
    NM, on the input tensors' device). Keys are the original minute values
    so callers can match them up with cfg.eval_horizons_min directly.
    """
    # One global haversine over the whole horizon, then slice per horizon.
    d = _haversine_nm(pred_lat, pred_lon, true_lat, true_lon)  # [B, T]
    T = d.size(1)
    ade_by: dict[int, torch.Tensor] = {}
    fde_by: dict[int, torch.Tensor] = {}
    for h in horizons_minutes:
        n = max(1, int(round(h / eval_step_min)))
        k = max(1, min(n, T))
        d_k = d[:, :k]                       # [B, k]
        ade_by[h] = d_k.mean(dim=-1)          # [B]
        fde_by[h] = d_k[:, -1]                # [B]
    return ade_by, fde_by


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    *,
    amp_dtype: Optional[torch.dtype],
    eval_step_min: float = 5.0,
    max_batches: Optional[int] = None,
) -> dict:
    """Run validation/test with autoregressive decoding.

    Returns a dict of Python floats:
        val_loss, val_traj_loss, val_dest_loss, val_endpoint_loss,
        ade_15min, ade_60min, ade_180min, ade_360min,
        fde_15min, fde_60min, fde_180min, fde_360min,
        dest_top1, dest_top5, n_samples

    All accumulators live on the GPU until the very end so we incur exactly
    one host<->device sync per metric per evaluation (not per batch).
    """
    model.eval()
    horizons_min = cfg.eval_horizons_min

    n_total = torch.zeros((), device=device, dtype=torch.float64)
    loss_acc = {k: torch.zeros((), device=device, dtype=torch.float64)
                for k in ("loss", "traj_loss", "dest_loss", "endpoint_loss")}
    ade_acc = {h: torch.zeros((), device=device, dtype=torch.float64)
               for h in horizons_min}
    fde_acc = {h: torch.zeros((), device=device, dtype=torch.float64)
               for h in horizons_min}

    # Destination accumulator: stack logits + ids and compute at the end so
    # the top-k function masks UNK correctly. We hold logits on the GPU and
    # only move at the end.
    all_dest_logits: list[torch.Tensor] = []
    all_dest_ids: list[torch.Tensor] = []

    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with _autocast_ctx(device.type, amp_dtype):
            # Autoregressive eval with predicted destination (realistic).
            out = model(batch, use_true_destination=False, autoregressive=True)
            _, comp = compute_loss(
                out, batch,
                cluster_centers_xy=None,
                w_traj=cfg.w_traj, w_dest=cfg.w_dest, w_endpoint=cfg.w_endpoint,
                w_ice=cfg.w_ice,
            )

        B = batch["encoder_input"].size(0)
        Bf = float(B)
        # comp values are GPU tensors (post-refactor); promote to fp64 for
        # numerically stable accumulation without leaving the GPU.
        loss_acc["loss"]          += comp["loss"].double() * Bf
        loss_acc["traj_loss"]     += comp["traj_loss"].double() * Bf
        loss_acc["dest_loss"]     += comp["dest_loss"].double() * Bf
        loss_acc["endpoint_loss"] += comp["endpoint_loss"].double() * Bf
        n_total += Bf

        # ADE/FDE — single vectorised haversine, multi-horizon slice.
        pred = out["pred_trajectory"].float()
        tgt = batch["decoder_target"].float()
        pred_lat, pred_lon = _km_to_latlon_fixed_anchor(pred[..., :2])
        true_lat, true_lon = _km_to_latlon_fixed_anchor(tgt[..., :2])
        ade_by, fde_by = _ade_fde_per_horizon(
            pred_lat, pred_lon, true_lat, true_lon,
            horizons_min, eval_step_min,
        )
        for h in horizons_min:
            ade_acc[h] += ade_by[h].double().sum()
            fde_acc[h] += fde_by[h].double().sum()

        # Keep dest logits on-device until the end of eval; concat once
        # outside the loop. Detach so autograd is happy under @no_grad.
        all_dest_logits.append(out["dest_logits"].detach())
        all_dest_ids.append(batch["destination_id"].detach())

    # Single sync to host at the end.
    n = float(n_total.item())
    metrics: dict = {}
    if n > 0:
        metrics["val_loss"]          = float(loss_acc["loss"].item() / n)
        metrics["val_traj_loss"]     = float(loss_acc["traj_loss"].item() / n)
        metrics["val_dest_loss"]     = float(loss_acc["dest_loss"].item() / n)
        metrics["val_endpoint_loss"] = float(loss_acc["endpoint_loss"].item() / n)
        for h in horizons_min:
            metrics[f"ade_{h}min"] = float(ade_acc[h].item() / n)
            metrics[f"fde_{h}min"] = float(fde_acc[h].item() / n)

    if all_dest_logits:
        logits = torch.cat(all_dest_logits, dim=0)
        ids = torch.cat(all_dest_ids, dim=0)
        metrics["dest_top1"] = destination_top_k_accuracy(logits, ids, k=1)
        metrics["dest_top5"] = destination_top_k_accuracy(logits, ids, k=5)

    metrics["n_samples"] = int(n)
    model.train()
    return metrics


# ---- training -------------------------------------------------------------

def build_loaders(
    cfg: TrainConfig,
) -> tuple[DataLoader, DataLoader, DataLoader, VoyageDataset]:
    """Build train/val/test loaders. Returns (train_loader, val_loader,
    test_loader, train_ds_for_introspection)."""
    static = StaticVesselFeatures.from_csv()

    # Optional MMSI subset (e.g. per-NTYPE class) read from a small parquet.
    mmsi_subset: Optional[list[int]] = None
    if cfg.mmsi_subset:
        import polars as pl
        subset_df = pl.read_parquet(cfg.mmsi_subset)
        if "mmsi" not in subset_df.columns:
            raise SystemExit(
                f"--mmsi-subset parquet at {cfg.mmsi_subset} must have a "
                f"'mmsi' column; got {subset_df.columns}"
            )
        mmsi_subset = [int(m) for m in subset_df["mmsi"].to_list()]
        print(f"[train] mmsi-subset: {len(mmsi_subset):,} MMSIs from "
              f"{cfg.mmsi_subset}")

    sparsify_cfg: Optional[SparsifyConfig] = None
    if cfg.sparsify_rate is not None:
        target_step = _SPARSIFY_RATE_TO_MIN[cfg.sparsify_rate]
        sparsify_cfg = SparsifyConfig(
            target_step_minutes=target_step,
            holdout_fraction=float(cfg.sparsify_holdout_fraction),
            seed=int(cfg.sparsify_seed),
            strategy=cfg.sparsify_strategy,
            min_kept_points=int(cfg.sparsify_min_kept),
        )
        print(
            f"[train] sparsify mode: rate={cfg.sparsify_rate} "
            f"holdout={cfg.sparsify_holdout_fraction} "
            f"strategy={cfg.sparsify_strategy} "
            f"seed={cfg.sparsify_seed} -> reconstruction target"
        )

    train_ds = VoyageDataset(
        split="train",
        resolution=cfg.resolution,
        encoder_horizon_min=cfg.encoder_horizon_min,
        decoder_horizon_min=cfg.decoder_horizon_min,
        sample_strategy="random",
        normalize=cfg.normalize,
        years=cfg.years,
        static_features=static,
        seed=cfg.seed,
        max_voyages=cfg.max_train_voyages,
        include_ice=cfg.use_ice,
        mmsi_subset=mmsi_subset,
        sparsify=sparsify_cfg,
    )
    val_ds = VoyageDataset(
        split="val",
        resolution=cfg.resolution,
        encoder_horizon_min=cfg.encoder_horizon_min,
        decoder_horizon_min=cfg.decoder_horizon_min,
        sample_strategy="voyage_start",
        normalize=cfg.normalize,
        years=cfg.val_years,
        static_features=static,
        seed=cfg.seed,
        max_voyages=cfg.max_val_voyages,
        include_ice=cfg.use_ice,
        mmsi_subset=mmsi_subset,
        sparsify=sparsify_cfg,
    )
    test_ds = VoyageDataset(
        split="test",
        resolution=cfg.resolution,
        encoder_horizon_min=cfg.encoder_horizon_min,
        decoder_horizon_min=cfg.decoder_horizon_min,
        sample_strategy="voyage_start",
        normalize=cfg.normalize,
        years=cfg.test_years,
        static_features=static,
        seed=cfg.seed,
        include_ice=cfg.use_ice,
        mmsi_subset=mmsi_subset,
        sparsify=sparsify_cfg,
    )

    # ``persistent_workers`` is only valid when num_workers > 0. We keep
    # num_workers=0 by default on Windows (fork issues), so the flag stays
    # off; but expose the logic so it lights up if the user overrides.
    persistent = cfg.num_workers > 0

    # In sparsify (reconstruction) mode the per-sample encoder_input /
    # decoder_target tensors have voyage-dependent lengths, so the
    # default collate cannot stack them. Use a pad-to-batch-max collate
    # that also emits encoder_mask / decoder_mask. Forecast mode keeps
    # the default DataLoader collate bit-for-bit.
    collate_fn = _sparsify_collate if sparsify_cfg is not None else None

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, drop_last=True,
        pin_memory=True,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, drop_last=False,
        pin_memory=True,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, drop_last=False,
        pin_memory=True,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, test_loader, train_ds


def _sparsify_collate(samples: list[dict]) -> dict:
    """Pad-to-batch-max collate for reconstruction (sparsify) mode.

    The per-sample tensors ``encoder_input``, ``decoder_target``,
    ``encoder_dt``, ``decoder_dt`` have voyage-dependent lengths in
    sparsify mode. We pad along the time axis to the per-batch maximum
    and emit ``encoder_mask`` / ``decoder_mask`` so downstream consumers
    can ignore padded positions. Scalars and static features go through
    the standard stack.
    """
    def _pad_stack(tensors: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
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

    enc_in, enc_mask = _pad_stack([s["encoder_input"] for s in samples])
    dec_tgt, dec_mask = _pad_stack([s["decoder_target"] for s in samples])
    enc_dt, _ = _pad_stack([s["encoder_dt"] for s in samples])
    dec_dt, _ = _pad_stack([s["decoder_dt"] for s in samples])

    return {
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


def build_model(cfg: TrainConfig, n_clusters: int) -> DestTransformer:
    n_input_features = 6 if cfg.use_ice else 5
    return DestTransformer(
        n_input_features=n_input_features,
        n_static_features=8,
        n_clusters=max(1, n_clusters),
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_encoder_layers=cfg.num_encoder_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        ntype_emb_dim=cfg.ntype_emb_dim,
        ntype_vocab_size=20,
        use_dest_conditioning=cfg.use_dest_conditioning,
        use_static=cfg.use_static,
        use_positional_encoding=cfg.use_positional_encoding,
        use_dt_channel=cfg.use_dt_channel,
        scheduled_sampling_p=cfg.scheduled_sampling_p,
    )


def _rng_state() -> dict:
    """Snapshot every RNG we touch so resume can put us back exactly."""
    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict) -> None:
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "python" in state:
        random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except RuntimeError:
            # device count mismatch — best effort.
            pass


def _unwrap_compiled(model: nn.Module) -> nn.Module:
    """Return the underlying module if ``model`` is a torch.compile wrapper.

    torch.compile wraps with an ``OptimizedModule`` that exposes ``_orig_mod``
    pointing at the original. We unwrap before saving / loading state_dicts
    so checkpoints are compile-agnostic (a checkpoint saved with compile on
    can be loaded with compile off, and vice versa).
    """
    return getattr(model, "_orig_mod", model)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer,
    scaler,
    scheduler_step: int,
    epoch: int,
    cfg: TrainConfig,
    metrics: dict,
    best_metric: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": _unwrap_compiled(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler_step": scheduler_step,
        "epoch": epoch,
        "config": asdict(cfg),
        "metrics": metrics,
        "best_metric": best_metric,
        "rng": _rng_state(),
    }
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    # Atomic write — torch.save direct can leave a half-file on crash.
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer=None,
    scaler=None,
    restore_rng: bool = True,
) -> tuple[int, int, dict, float]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    _unwrap_compiled(model).load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and "scaler" in state:
        try:
            scaler.load_state_dict(state["scaler"])
        except Exception as e:                                    # noqa: BLE001
            print(f"[train] scaler state ignored ({e})")
    if restore_rng and "rng" in state:
        try:
            _restore_rng_state(state["rng"])
        except Exception as e:                                    # noqa: BLE001
            print(f"[train] RNG restore failed ({e}); proceeding")
    return (
        int(state.get("epoch", 0)) + 1,        # next epoch to run
        int(state.get("scheduler_step", 0)),
        state.get("metrics", {}),
        float(state.get("best_metric", float("inf"))),
    )


def train(cfg: TrainConfig) -> dict:
    """Run training to completion. Returns the final test metrics dict."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Freeze config to disk.
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    print(f"[train] device = {device}")
    print(f"[train] precision = {cfg.precision}, compile = {cfg.compile}")
    print(f"[train] building dataloaders...")
    train_loader, val_loader, test_loader, train_ds = build_loaders(cfg)
    n_clusters = max(1, train_ds.n_clusters)
    print(
        f"  train voyages: {len(train_loader.dataset):,}, "
        f"val: {len(val_loader.dataset):,}, "
        f"test: {len(test_loader.dataset):,}"
    )
    print(f"  n_clusters = {n_clusters}")

    model = build_model(cfg, n_clusters).to(device)
    print(f"[train] params: {count_parameters(model):,}")

    # ``fused=True`` collapses the optimiser step into a single CUDA kernel.
    # On Blackwell this is ~50% faster than the Python-side per-parameter
    # loop and shows up as a single op in the profiler.
    _fused_opt_ok = (device.type == "cuda")
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
            betas=(0.9, 0.98), eps=1e-9, fused=_fused_opt_ok,
        )
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
            betas=(0.9, 0.98), eps=1e-9,
        )

    # ---- AMP / precision ---------------------------------------------------
    amp_dtype = _resolve_amp_dtype(cfg.precision)
    # GradScaler is only needed for fp16 (bf16 has the same exponent range as
    # fp32 and overflow is not a concern). Skip the scaler machinery
    # entirely otherwise.
    use_fp16 = (amp_dtype == torch.float16) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if use_fp16 else None

    # ---- torch.compile -----------------------------------------------------
    if cfg.compile:
        try:
            # ``reduce-overhead`` makes the most of CUDA Graphs for fixed-
            # shape iterations (our DataLoader emits constant-shape batches
            # because the dataset pads to fixed encoder/decoder lengths).
            # ``fullgraph=False`` lets the autoregressive decode Python
            # loop stay outside the graph (it can't be captured).
            model = torch.compile(
                model, mode="reduce-overhead", fullgraph=False
            )
            print("[train] torch.compile enabled (mode=reduce-overhead)")
        except Exception as e:                                    # noqa: BLE001
            print(f"[train] torch.compile failed: {e}; falling back to eager")

    # estimate total steps for cosine schedule
    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.epochs * steps_per_epoch

    # Auto-shrink warmup for short runs.
    effective_warmup = cfg.warmup_steps
    if cfg.warmup_steps > total_steps // 10 and total_steps > 0:
        effective_warmup = max(10, total_steps // 10)
        print(
            f"[train] warmup_steps {cfg.warmup_steps} > 10% of "
            f"total_steps {total_steps}; using effective warmup "
            f"{effective_warmup}"
        )

    # cluster centers (currently informational).
    try:
        cluster_df = load_clusters()
        cluster_centers_xy = build_cluster_centers_xy(cluster_df, n_clusters)
        cluster_centers_xy = cluster_centers_xy.to(device)
    except FileNotFoundError:
        print("  (note) clusters.parquet not found; endpoint loss anchors "
              "to true endpoint only")
        cluster_centers_xy = None

    # ---- resume ------------------------------------------------------------
    start_epoch = 0
    global_step = 0
    best_metric = float("inf")
    resume_path: Optional[Path] = None
    if cfg.resume:
        resume_path = Path(cfg.resume)
    elif cfg.auto_resume:
        candidate = out_dir / "checkpoint_last.pt"
        if candidate.exists():
            resume_path = candidate
            print(f"[train] auto-resume from {candidate}")

    if resume_path is not None and resume_path.exists():
        print(f"[train] resuming from {resume_path}")
        start_epoch, global_step, _, best_metric = load_checkpoint(
            resume_path, model, optimizer, scaler, restore_rng=True
        )
        print(
            f"[train] resumed: next epoch = {start_epoch}, "
            f"global_step = {global_step}, best ADE@6h = "
            f"{best_metric:.2f}"
        )

    if start_epoch >= cfg.epochs:
        print(
            f"[train] resumed run has start_epoch={start_epoch} >= "
            f"epochs={cfg.epochs}; skipping training and going straight "
            f"to test-set evaluation"
        )

    # ---- loggers (append mode by construction) -----------------------------
    metrics_log_path = out_dir / "metrics.jsonl"
    metrics_log = open(metrics_log_path, "a", encoding="utf-8")
    step_logger = MetricsCSVLogger(out_dir / "metrics_step.csv", STEP_FIELDS)
    epoch_logger = MetricsCSVLogger(
        out_dir / "metrics_epoch.csv",
        epoch_fields(cfg.eval_horizons_min),
    )

    print(f"[train] starting from epoch {start_epoch} / {cfg.epochs}")
    print(f"[train] total steps planned: {total_steps:,}, "
          f"warmup: {effective_warmup:,}")

    train_start = time.time()

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        epoch_start = time.time()
        # Accumulators on the GPU as fp64 tensors — one sync per epoch
        # (when we print/log), not one per batch.
        running = {
            k: torch.zeros((), device=device, dtype=torch.float64)
            for k in ("loss", "traj", "dest", "endpoint")
        }
        n_seen = torch.zeros((), device=device, dtype=torch.float64)
        last_lr = cfg.lr  # for CSV

        for it, batch in enumerate(train_loader):
            batch = {
                k: v.to(device, non_blocking=True) for k, v in batch.items()
            }

            # LR schedule.
            lr_mult = linear_warmup_cosine(
                global_step, effective_warmup, total_steps
            )
            cur_lr = cfg.lr * lr_mult
            for g in optimizer.param_groups:
                g["lr"] = cur_lr
            last_lr = cur_lr

            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device.type, amp_dtype):
                out = model(
                    batch,
                    use_true_destination=True,
                    autoregressive=False,
                )
                loss, comp = compute_loss(
                    out, batch,
                    cluster_centers_xy=cluster_centers_xy,
                    w_traj=cfg.w_traj,
                    w_dest=cfg.w_dest,
                    w_endpoint=cfg.w_endpoint,
                    w_ice=cfg.w_ice,
                )

            if scaler is not None:
                # fp16 path with loss scaling.
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.grad_clip
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                # bf16 and fp32 paths — no scaler needed.
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.grad_clip
                )
                optimizer.step()

            B = batch["encoder_input"].size(0)
            Bf = float(B)
            # comp[*] are GPU tensors after the refactor — accumulate on
            # device.
            running["loss"]     += comp["loss"].double() * Bf
            running["traj"]     += comp["traj_loss"].double() * Bf
            running["dest"]     += comp["dest_loss"].double() * Bf
            running["endpoint"] += comp["endpoint_loss"].double() * Bf
            n_seen += Bf
            global_step += 1

            if (it + 1) % cfg.log_every == 0:
                # Single sync per log line.
                n_now = float(n_seen.item())
                cur = {
                    k: float(running[k].item()) / max(1.0, n_now)
                    for k in running
                }
                pct = 100 * (it + 1) / steps_per_epoch
                print(
                    f"  ep{epoch} it{it+1}/{steps_per_epoch} ({pct:5.1f}%) "
                    f"lr={cur_lr:.2e} "
                    f"loss={cur['loss']:.4f} "
                    f"traj={cur['traj']:.4f} "
                    f"dest={cur['dest']:.4f} "
                    f"endpoint={cur['endpoint']:.4f}"
                )
                step_logger.log(
                    epoch=epoch,
                    step=global_step,
                    lr=f"{cur_lr:.6e}",
                    train_loss=f"{cur['loss']:.6f}",
                    train_traj=f"{cur['traj']:.6f}",
                    train_dest=f"{cur['dest']:.6f}",
                    train_endpoint=f"{cur['endpoint']:.6f}",
                    time_s=f"{time.time() - epoch_start:.2f}",
                )

        # ---- end-of-epoch metrics (one sync) -------------------------------
        n_seen_f = float(n_seen.item())
        denom = max(1.0, n_seen_f)
        train_metrics = {
            f"train_{k}": float(running[k].item()) / denom
            for k in running
        }
        # Map internal short keys to long names for CSV/JSON consistency.
        train_metrics_long = {
            "train_loss":     train_metrics["train_loss"],
            "train_traj":     train_metrics["train_traj"],
            "train_dest":     train_metrics["train_dest"],
            "train_endpoint": train_metrics["train_endpoint"],
        }

        # Validation (autoregressive).
        val_start = time.time()
        val_metrics = evaluate(model, val_loader, cfg, device, amp_dtype=amp_dtype)
        val_time = time.time() - val_start

        epoch_time = time.time() - epoch_start
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "epoch_time_s": epoch_time,
            "val_time_s": val_time,
            "lr": last_lr,
            **train_metrics_long,
            **val_metrics,
        }
        metrics_log.write(json.dumps(record) + "\n")
        metrics_log.flush()

        # CSV mirror — only the canonical fields.
        epoch_row = {
            "epoch": epoch,
            "global_step": global_step,
            "epoch_time_s": f"{epoch_time:.2f}",
            "val_time_s": f"{val_time:.2f}",
            "lr": f"{last_lr:.6e}",
            "train_loss": f"{train_metrics_long['train_loss']:.6f}",
            "train_traj": f"{train_metrics_long['train_traj']:.6f}",
            "train_dest": f"{train_metrics_long['train_dest']:.6f}",
            "train_endpoint": f"{train_metrics_long['train_endpoint']:.6f}",
            "val_loss": val_metrics.get("val_loss", float("nan")),
            "val_traj_loss": val_metrics.get("val_traj_loss", float("nan")),
            "val_dest_loss": val_metrics.get("val_dest_loss", float("nan")),
            "val_endpoint_loss": val_metrics.get(
                "val_endpoint_loss", float("nan")
            ),
            "val_dest_top1": val_metrics.get("dest_top1", float("nan")),
            "val_dest_top5": val_metrics.get("dest_top5", float("nan")),
            "n_samples": val_metrics.get("n_samples", 0),
        }
        for h in cfg.eval_horizons_min:
            epoch_row[f"val_ade_{h}min"] = val_metrics.get(
                f"ade_{h}min", float("nan")
            )
            epoch_row[f"val_fde_{h}min"] = val_metrics.get(
                f"fde_{h}min", float("nan")
            )
        epoch_logger.log(**epoch_row)

        print(
            f"[epoch {epoch}] {epoch_time:.1f}s  "
            f"train_loss={train_metrics_long['train_loss']:.4f} "
            f"val_loss={val_metrics.get('val_loss', float('nan')):.4f} "
            f"ADE@6h={val_metrics.get('ade_360min', float('nan')):.2f} NM "
            f"FDE@6h={val_metrics.get('fde_360min', float('nan')):.2f} NM "
            f"top1={val_metrics.get('dest_top1', float('nan')):.3f} "
            f"top5={val_metrics.get('dest_top5', float('nan')):.3f}"
        )

        primary = val_metrics.get("ade_360min", float("inf"))
        is_best = primary < best_metric
        if is_best:
            best_metric = primary

        save_checkpoint(
            out_dir / "checkpoint_last.pt", model, optimizer, scaler,
            global_step, epoch, cfg, val_metrics, best_metric,
        )
        if is_best:
            save_checkpoint(
                out_dir / "checkpoint_best.pt", model, optimizer, scaler,
                global_step, epoch, cfg, val_metrics, best_metric,
            )
            print(f"  new best ADE@6h={primary:.2f} NM -> saved best")

    metrics_log.close()
    step_logger.close()
    epoch_logger.close()
    total_train_time = time.time() - train_start
    print(f"[train] total time: {total_train_time/60:.1f} min")

    # ---- Final test evaluation using best checkpoint -----------------------
    best_path = out_dir / "checkpoint_best.pt"
    if best_path.exists():
        print(f"[test] loading best checkpoint {best_path}")
        load_checkpoint(best_path, model, restore_rng=False)
    test_metrics = evaluate(
        model, test_loader, cfg, device, amp_dtype=amp_dtype
    )
    test_metrics["total_train_time_min"] = total_train_time / 60.0
    print(f"[test] {test_metrics}")
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    # CSV mirror — one-row test_metrics.csv.
    test_row = {
        "test_loss": test_metrics.get("val_loss", float("nan")),
        "test_traj_loss": test_metrics.get("val_traj_loss", float("nan")),
        "test_dest_loss": test_metrics.get("val_dest_loss", float("nan")),
        "test_endpoint_loss": test_metrics.get(
            "val_endpoint_loss", float("nan")
        ),
        "test_dest_top1": test_metrics.get("dest_top1", float("nan")),
        "test_dest_top5": test_metrics.get("dest_top5", float("nan")),
        "n_samples": test_metrics.get("n_samples", 0),
        "total_train_time_min": test_metrics["total_train_time_min"],
    }
    for h in cfg.eval_horizons_min:
        test_row[f"test_ade_{h}min"] = test_metrics.get(
            f"ade_{h}min", float("nan")
        )
        test_row[f"test_fde_{h}min"] = test_metrics.get(
            f"fde_{h}min", float("nan")
        )
    with MetricsCSVLogger(
        out_dir / "test_metrics.csv", test_fields(cfg.eval_horizons_min)
    ) as tcsv:
        tcsv.log(**test_row)

    return test_metrics


# ---- CLI ------------------------------------------------------------------

def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(
        description="Train the destination-guided Transformer (Model D)."
    )
    p.add_argument("--years", type=int, nargs="+",
                   default=list(range(2011, 2018)))
    p.add_argument("--val-years", type=int, nargs="+", default=[2018])
    p.add_argument("--test-years", type=int, nargs="+", default=[2019])
    p.add_argument("--resolution", choices=["coarse", "fine", "xcoarse"],
                   default="coarse")
    p.add_argument("--encoder-horizon-min", type=int, default=60)
    p.add_argument("--decoder-horizon-min", type=int, default=360)
    p.add_argument("--normalize", choices=["relative_to_start", "world_scaled"],
                   default="relative_to_start")

    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--enc-layers", type=int, default=4)
    p.add_argument("--dec-layers", type=int, default=4)
    p.add_argument("--dim-feedforward", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--ntype-emb-dim", type=int, default=32)

    p.add_argument("--no-dest-conditioning", action="store_true",
                   help="Predict destination but don't feed it into decoder.")
    p.add_argument("--no-static", action="store_true",
                   help="Drop the static vessel token from the encoder.")
    p.add_argument("--no-positional-encoding", action="store_true",
                   help="Remove sinusoidal PE (zero out).")
    p.add_argument("--no-dt-channel", action="store_true",
                   help="Drop the per-step dt channel.")
    p.add_argument(
        "--scheduled-sampling-p", type=float, default=0.25,
        help="Per-(sample, step) probability of replacing the teacher "
             "input with the model's own prediction during training.",
    )

    p.add_argument("--w-traj", type=float, default=1.0)
    p.add_argument("--w-dest", type=float, default=0.5)
    p.add_argument("--w-endpoint", type=float, default=0.3)
    p.add_argument("--w-ice", type=float, default=0.1,
                   help="MSE weight on the ice channel (only when --use-ice). "
                        "Default 0.1; ice MSE is in [0, 1] units.")
    p.add_argument("--use-ice", action="store_true",
                   help="Load from voyage_points_*_<resolution>_ice/ and pass "
                        "ice concentration as the 6th input channel. Requires "
                        "having run `python -m arctic_ais.sea_ice."
                        "attach_to_voyages` for the requested years first.")

    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=4000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--precision",
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Mixed precision dtype. bf16 (default) is recommended on "
             "Blackwell/Ada/Hopper. fp16 uses GradScaler. fp32 disables "
             "autocast entirely.",
    )
    # torch.compile defaults to OFF because Triton is broken on Windows.
    # Opt back in with --compile when running on Linux.
    compile_group = p.add_mutually_exclusive_group()
    compile_group.add_argument(
        "--compile", dest="compile", action="store_true", default=False,
        help="Wrap the model with torch.compile (default OFF on Windows; Triton missing).",
    )
    compile_group.add_argument(
        "--no-compile", dest="compile", action="store_false",
        help="Disable torch.compile (default).",
    )

    p.add_argument("--out", type=str, default="runs/transformer_baseline")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a checkpoint to resume from. If not given "
                        "and --out/checkpoint_last.pt exists, we "
                        "auto-resume (use --no-auto-resume to disable).")
    p.add_argument("--no-auto-resume", dest="auto_resume",
                   action="store_false", default=True,
                   help="Disable auto-resume from <out>/checkpoint_last.pt.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-train-voyages", type=int, default=None)
    p.add_argument("--max-val-voyages", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mmsi-subset", type=str, default=None,
                   help="Optional path to a parquet file with a single "
                        "'mmsi' column. Restricts the train/val/test "
                        "datasets to voyages whose MMSI is in this list "
                        "(after the usual split filter). Used by "
                        "arctic_ais.eval.per_class_train to train per-NTYPE "
                        "models.")
    p.add_argument("--eval-horizons-min", type=int, nargs="+", default=None,
                   help="Override the list of evaluation horizons (in "
                        "minutes). Defaults to [15, 60, 180, 360] for the "
                        "6h decoder; pass e.g. '15 60 180 360 720 1440' "
                        "for the 24h xcoarse decoder.")

    # ---- sparsify / missing-point reconstruction --------------------------
    p.add_argument("--sparsify-rate",
                   choices=list(_SPARSIFY_RATE_TO_MIN),
                   default=None,
                   help="If set, train in reconstruction mode with the kept "
                        "vertices spaced at this nominal interval (1h, 6h, "
                        "12h, or 24h). Held-out vertices become the loss "
                        "target. Leaving this unset keeps the forecast "
                        "objective.")
    p.add_argument("--sparsify-holdout-fraction", type=float, default=0.5,
                   help="Floor on the fraction of vertices held out per "
                        "voyage. Only consulted when --sparsify-rate is set.")
    p.add_argument("--sparsify-strategy", choices=("regular", "random"),
                   default="regular",
                   help="Sparsify selection strategy.")
    p.add_argument("--sparsify-seed", type=int, default=42)
    p.add_argument("--sparsify-min-kept", type=int, default=10)
    p.add_argument("--sparsify-source-store", type=str, default=None,
                   help="Reserved for forward-compat — see GRU train.py.")

    args = p.parse_args()

    # Default eval horizons depend on the decoder horizon: anything past
    # the decoder window will be skipped by the eval loop anyway, but for
    # the 24h-decoder runs we want 12h/24h numbers in the CSV by default.
    if args.eval_horizons_min is not None:
        eval_horizons = list(args.eval_horizons_min)
    elif args.decoder_horizon_min >= 1440:
        eval_horizons = [15, 60, 180, 360, 720, 1440]
    else:
        eval_horizons = [15, 60, 180, 360]

    return TrainConfig(
        years=args.years,
        val_years=args.val_years,
        test_years=args.test_years,
        resolution=args.resolution,
        encoder_horizon_min=args.encoder_horizon_min,
        decoder_horizon_min=args.decoder_horizon_min,
        normalize=args.normalize,
        eval_horizons_min=eval_horizons,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        ntype_emb_dim=args.ntype_emb_dim,
        use_dest_conditioning=not args.no_dest_conditioning,
        use_static=not args.no_static,
        use_positional_encoding=not args.no_positional_encoding,
        use_dt_channel=not args.no_dt_channel,
        scheduled_sampling_p=args.scheduled_sampling_p,
        w_traj=args.w_traj,
        w_dest=args.w_dest,
        w_endpoint=args.w_endpoint,
        w_ice=args.w_ice,
        use_ice=args.use_ice,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        precision=args.precision,
        compile=args.compile,
        out=args.out,
        resume=args.resume,
        auto_resume=args.auto_resume,
        seed=args.seed,
        num_workers=args.num_workers,
        log_every=args.log_every,
        max_train_voyages=args.max_train_voyages,
        max_val_voyages=args.max_val_voyages,
        device=args.device,
        mmsi_subset=args.mmsi_subset,
        sparsify_rate=args.sparsify_rate,
        sparsify_holdout_fraction=args.sparsify_holdout_fraction,
        sparsify_strategy=args.sparsify_strategy,
        sparsify_seed=args.sparsify_seed,
        sparsify_min_kept=args.sparsify_min_kept,
    )


def main():
    cfg = parse_args()
    train(cfg)


if __name__ == "__main__":
    main()
