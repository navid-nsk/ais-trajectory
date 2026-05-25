"""Run the trained model on baseline and projected ice; compare trajectories.

Workflow
--------

1. Load the trained ``DestSeq2SeqGRU`` from ``checkpoint_best.pt``.
2. Build two ``VoyageDataset`` instances, both with the same year, MMSI
   split, and ``sample_strategy='voyage_start'`` (deterministic). One
   reads from the *baseline* (historical-ice) parquet store; the other
   from the *projected* (CMIP6-swapped) store. Both expose 6 channels.
3. For each voyage:
       a. Encode + decode with baseline ice -> T_baseline (lat/lon track)
       b. Encode + decode with projected ice -> T_projected
       c. Compute Haversine "route divergence" between the two predicted
          tracks (mean and max NM across the 72 decoder steps).
       d. Compute ADE_baseline (vs ground truth) and ADE_projected
          (a counterfactual ADE — what the model "would have predicted"
          if it had seen 2050's ice while encoding 2019's encoder window).
4. Save:
       reports/<out>/per_voyage_results.parquet
       reports/<out>/summary.md
       reports/<out>/plots/route_comparison_NNN.png  (sample of voyages)

CLI
---

::

    python -m arctic_ais.climate.infer_compare \\
        --checkpoint runs/gru_ice_headline/checkpoint_best.pt \\
        --baseline-store data/parquet/voyage_points_labeled_coarse_ice/year=2019/ \\
        --projected-store data/parquet/voyage_points_labeled_coarse_ice_ssp585_2050/year=2019/ \\
        --out reports/climate_whatif_2050/ \\
        --max-voyages 5000

The ``--baseline-store`` and ``--projected-store`` arguments are
DIRECTORIES at the ``year=YYYY`` level. The script infers the year from
the directory name (``year=2019``) and the parent store name.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from arctic_ais.models.common import VoyageDataset
from arctic_ais.climate.model_loader import load_trained_model


# ---------------------------------------------------------------------------
# We need a stand-in for the trainer's _make_collate_with_anchors that
# doesn't require the destinations parquet. We rebuild it locally below;
# import the trainer's helper as a fallback if available.
# ---------------------------------------------------------------------------


def _make_collate_with_anchors(dataset: VoyageDataset):
    """Local clone of arctic_ais.models.dest_seq2seq_gru.train._make_collate_with_anchors.

    We only need the (lat0, lon0) packaging — cluster_center_xy is not
    used by inference. Keep this lean so we don't import train.py.
    """
    from torch.utils.data.dataloader import default_collate

    anchors = dataset._points_by_voyage
    vid_to_anchor: dict[int, tuple[float, float]] = {}
    for vid, points in anchors.items():
        try:
            lat0 = float(points["lat"][0])
            lon0 = float(points["lon"][0])
        except (IndexError, KeyError, TypeError):
            continue
        vid_to_anchor[int(vid)] = (lat0, lon0)
    _DEFAULT = (60.0, 0.0)

    def collate(samples):
        batch = default_collate(samples)
        vids_list = batch["voyage_id"].long().tolist()
        lat0_list = [0.0] * len(vids_list)
        lon0_list = [0.0] * len(vids_list)
        for i, v in enumerate(vids_list):
            la, lo = vid_to_anchor.get(int(v), _DEFAULT)
            lat0_list[i] = la
            lon0_list[i] = lo
        batch["lat0"] = torch.tensor(lat0_list, dtype=torch.float32)
        batch["lon0"] = torch.tensor(lon0_list, dtype=torch.float32)
        return batch

    return collate


# ---------------------------------------------------------------------------
# Hook to read a custom voyage_points directory
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _override_points_dir(custom_dir: Path):
    """Temporarily override the voyage_points directory inside the dataset.

    ``VoyageDataset`` builds the points path through
    ``arctic_ais.models.common.dataset._points_dir``. We monkey-patch it
    to ignore the (resolution, labeled, with_ice) inputs and return
    ``custom_dir`` (the parent of ``year=YYYY``) instead.

    This keeps ``VoyageDataset`` itself untouched and lets us point at
    any sibling store the swap step produced.
    """
    from arctic_ais.models.common import dataset as ds_mod
    original = ds_mod._points_dir
    custom_dir = Path(custom_dir)

    def patched(resolution: str, labeled: bool, with_ice: bool = False) -> Path:
        return custom_dir

    ds_mod._points_dir = patched
    try:
        yield
    finally:
        ds_mod._points_dir = original


# ---------------------------------------------------------------------------
# Path utilities
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"year=(\d{4})$")


def _infer_year_from_path(year_dir: Path) -> int:
    m = _YEAR_RE.search(year_dir.name)
    if not m:
        raise ValueError(
            f"Expected a year=YYYY directory; got {year_dir}. "
            f"Pass the explicit year via --year if needed."
        )
    return int(m.group(1))


def _parent_store_dir(year_dir: Path) -> Path:
    """Given .../voyage_points_<tag>/year=2019/, return .../voyage_points_<tag>/."""
    return year_dir.parent


# ---------------------------------------------------------------------------
# Trajectory helpers
# ---------------------------------------------------------------------------

_R_NM = 3440.065


def _local_km_to_latlon(
    y_km: torch.Tensor, x_km: torch.Tensor,
    lat0: torch.Tensor, lon0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lat0_b = lat0[:, None] if lat0.dim() == 1 else lat0
    lon0_b = lon0[:, None] if lon0.dim() == 1 else lon0
    cos_lat0 = torch.cos(torch.deg2rad(lat0_b)).clamp_min(1e-3)
    lat = lat0_b + y_km / 111.0
    lon = lon0_b + x_km / (111.0 * cos_lat0)
    return lat, lon


def _haversine_nm(lat1: torch.Tensor, lon1: torch.Tensor,
                  lat2: torch.Tensor, lon2: torch.Tensor) -> torch.Tensor:
    lat1r = torch.deg2rad(lat1.float())
    lon1r = torch.deg2rad(lon1.float())
    lat2r = torch.deg2rad(lat2.float())
    lon2r = torch.deg2rad(lon2.float())
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = (torch.sin(dlat / 2) ** 2
         + torch.cos(lat1r) * torch.cos(lat2r) * torch.sin(dlon / 2) ** 2)
    a = torch.clamp(a, 0.0, 1.0)
    return 2.0 * _R_NM * torch.asin(torch.sqrt(a))


# ---------------------------------------------------------------------------
# Single inference pass over one dataset
# ---------------------------------------------------------------------------

@torch.no_grad()
def _predict_trajectories(
    model: torch.nn.Module,
    dataset: VoyageDataset,
    *,
    batch_size: int = 256,
    device: str = "cuda",
) -> dict[int, dict[str, np.ndarray]]:
    """Run the model on every sample in ``dataset`` and collect per-voyage
    predicted (lat, lon) tracks plus the ground-truth track.

    Returned dict is keyed by voyage_id; each value has:
        pred_lat, pred_lon, true_lat, true_lon : float32 [T_d]
        pred_sog, pred_cog                     : float32 [T_d] (cog in deg [0, 360))
        true_sog, true_cog                     : float32 [T_d]
        ice                                    : float32 [T_d] (decoder ice channel)
        mmsi : int64 scalar
    """
    collate = _make_collate_with_anchors(dataset)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate, num_workers=0,
        pin_memory=(device == "cuda"),
    )

    out: dict[int, dict[str, np.ndarray]] = {}
    for batch in loader:
        batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        result = model(batch, use_true_destination=False, teacher_forcing_p=0.0)
        pred = result["pred_trajectory"]                                # [B, T, C]
        true = batch["decoder_target"]
        lat0, lon0 = batch["lat0"], batch["lon0"]

        pred_lat, pred_lon = _local_km_to_latlon(
            pred[..., 0], pred[..., 1], lat0, lon0,
        )
        true_lat, true_lon = _local_km_to_latlon(
            true[..., 0], true[..., 1], lat0, lon0,
        )

        # SOG is channel index 2 (raw knots), COG is encoded as
        # (sin_cog, cos_cog) on channels 3 and 4. Recover degrees in
        # [0, 360) via atan2.
        pred_sog = pred[..., 2]
        true_sog = true[..., 2]
        # atan2(sin, cos) gives radians in (-pi, pi]; convert to degrees
        # in [0, 360).
        def _to_cog_deg(sin_t: torch.Tensor, cos_t: torch.Tensor) -> torch.Tensor:
            rad = torch.atan2(sin_t, cos_t)
            deg = torch.rad2deg(rad)
            return torch.fmod(deg + 360.0, 360.0)

        pred_cog = _to_cog_deg(pred[..., 3], pred[..., 4])
        true_cog = _to_cog_deg(true[..., 3], true[..., 4])

        # Ice value used at each decoder step. The decoder_target has 6
        # channels when include_ice=True; channel 5 is ice in [0, 1].
        if true.shape[-1] >= 6:
            ice_step = true[..., 5]
        else:
            ice_step = torch.zeros_like(true_sog)

        # Pull to CPU once per batch.
        vids = batch["voyage_id"].long().cpu().numpy()
        mmsis = batch["mmsi"].long().cpu().numpy()
        pl_lat = pred_lat.cpu().numpy()
        pl_lon = pred_lon.cpu().numpy()
        tl_lat = true_lat.cpu().numpy()
        tl_lon = true_lon.cpu().numpy()
        p_sog = pred_sog.cpu().numpy()
        t_sog = true_sog.cpu().numpy()
        p_cog = pred_cog.cpu().numpy()
        t_cog = true_cog.cpu().numpy()
        ice_np = ice_step.cpu().numpy()
        for i in range(len(vids)):
            out[int(vids[i])] = {
                "pred_lat": pl_lat[i].astype(np.float32),
                "pred_lon": pl_lon[i].astype(np.float32),
                "true_lat": tl_lat[i].astype(np.float32),
                "true_lon": tl_lon[i].astype(np.float32),
                "pred_sog": p_sog[i].astype(np.float32),
                "true_sog": t_sog[i].astype(np.float32),
                "pred_cog": p_cog[i].astype(np.float32),
                "true_cog": t_cog[i].astype(np.float32),
                "ice": ice_np[i].astype(np.float32),
                "mmsi": int(mmsis[i]),
            }
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _haversine_nm_np(lat1: np.ndarray, lon1: np.ndarray,
                     lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1r = np.deg2rad(lat1.astype(np.float64))
    lat2r = np.deg2rad(lat2.astype(np.float64))
    dlat = lat2r - lat1r
    dlon = np.deg2rad(lon2.astype(np.float64) - lon1.astype(np.float64))
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return (2.0 * _R_NM * np.arcsin(np.sqrt(a))).astype(np.float32)


def _build_per_voyage_results(
    base_preds: dict[int, dict[str, np.ndarray]],
    proj_preds: dict[int, dict[str, np.ndarray]],
    declared_dest_by_voyage: dict[int, Optional[str]],
) -> pl.DataFrame:
    """Combine baseline + projected predictions into a per-voyage results table."""
    rows = []
    common = sorted(set(base_preds.keys()) & set(proj_preds.keys()))
    for vid in common:
        b = base_preds[vid]
        p = proj_preds[vid]
        # Truth lat/lon should be identical in both (same voyage points) — we
        # take baseline's truth as canonical.
        div = _haversine_nm_np(b["pred_lat"], b["pred_lon"],
                               p["pred_lat"], p["pred_lon"])
        ade_base = _haversine_nm_np(b["pred_lat"], b["pred_lon"],
                                    b["true_lat"], b["true_lon"])
        ade_proj = _haversine_nm_np(p["pred_lat"], p["pred_lon"],
                                    p["true_lat"], p["true_lon"])
        rows.append({
            "voyage_id": int(vid),
            "mmsi": int(b["mmsi"]),
            "declared_destination": declared_dest_by_voyage.get(int(vid)),
            "route_divergence_mean_nm": float(div.mean()),
            "route_divergence_max_nm": float(div.max()),
            "route_divergence_final_nm": float(div[-1]),
            "baseline_ade_nm": float(ade_base.mean()),
            "projected_ade_nm": float(ade_proj.mean()),
            "baseline_fde_nm": float(ade_base[-1]),
            "projected_fde_nm": float(ade_proj[-1]),
        })
    return pl.DataFrame(rows)


def _build_trajectory_long_df(
    preds: dict[int, dict[str, np.ndarray]],
    declared_dest_by_voyage: dict[int, Optional[str]],
    *,
    scenario: str,
) -> pl.DataFrame:
    """Flatten per-voyage prediction arrays into a long-form polars DataFrame.

    One row per (voyage_id, scenario, step_idx). Columns:
        voyage_id, mmsi, declared_destination, scenario,
        step_idx, pred_lat, pred_lon, pred_sog, pred_cog,
        truth_lat, truth_lon, truth_sog, truth_cog, ice
    """
    if not preds:
        return pl.DataFrame(schema={
            "voyage_id": pl.Int64,
            "mmsi": pl.Int64,
            "declared_destination": pl.Utf8,
            "scenario": pl.Utf8,
            "step_idx": pl.Int32,
            "pred_lat": pl.Float32,
            "pred_lon": pl.Float32,
            "pred_sog": pl.Float32,
            "pred_cog": pl.Float32,
            "truth_lat": pl.Float32,
            "truth_lon": pl.Float32,
            "truth_sog": pl.Float32,
            "truth_cog": pl.Float32,
            "ice": pl.Float32,
        })

    sorted_vids = sorted(preds.keys())
    # Pre-allocate flat numpy arrays for performance — every voyage has
    # the same decoder length T.
    T = preds[sorted_vids[0]]["pred_lat"].shape[0]
    N = len(sorted_vids)
    total = N * T

    voyage_id = np.empty(total, dtype=np.int64)
    mmsi = np.empty(total, dtype=np.int64)
    step_idx = np.tile(np.arange(T, dtype=np.int32), N)
    pred_lat = np.empty(total, dtype=np.float32)
    pred_lon = np.empty(total, dtype=np.float32)
    pred_sog = np.empty(total, dtype=np.float32)
    pred_cog = np.empty(total, dtype=np.float32)
    truth_lat = np.empty(total, dtype=np.float32)
    truth_lon = np.empty(total, dtype=np.float32)
    truth_sog = np.empty(total, dtype=np.float32)
    truth_cog = np.empty(total, dtype=np.float32)
    ice_arr = np.empty(total, dtype=np.float32)
    declared = [None] * N  # one per voyage, expanded after the loop

    for i, vid in enumerate(sorted_vids):
        d = preds[vid]
        sl = slice(i * T, (i + 1) * T)
        voyage_id[sl] = vid
        mmsi[sl] = d["mmsi"]
        pred_lat[sl] = d["pred_lat"]
        pred_lon[sl] = d["pred_lon"]
        pred_sog[sl] = d["pred_sog"]
        pred_cog[sl] = d["pred_cog"]
        truth_lat[sl] = d["true_lat"]
        truth_lon[sl] = d["true_lon"]
        truth_sog[sl] = d["true_sog"]
        truth_cog[sl] = d["true_cog"]
        ice_arr[sl] = d["ice"]
        declared[i] = declared_dest_by_voyage.get(int(vid))

    # Expand declared_destination to one per row.
    declared_per_row: list[Optional[str]] = []
    for s in declared:
        declared_per_row.extend([s] * T)

    return pl.DataFrame({
        "voyage_id": voyage_id,
        "mmsi": mmsi,
        "declared_destination": pl.Series(
            "declared_destination", declared_per_row, dtype=pl.Utf8,
        ),
        "scenario": pl.Series(
            "scenario", [scenario] * total, dtype=pl.Utf8,
        ),
        "step_idx": step_idx,
        "pred_lat": pred_lat,
        "pred_lon": pred_lon,
        "pred_sog": pred_sog,
        "pred_cog": pred_cog,
        "truth_lat": truth_lat,
        "truth_lon": truth_lon,
        "truth_sog": truth_sog,
        "truth_cog": truth_cog,
        "ice": ice_arr,
    })


def _write_summary(df: pl.DataFrame, out_path: Path, *,
                   baseline_label: str, projected_label: str) -> None:
    """Write a markdown summary of aggregate stats."""
    n = df.height
    if n == 0:
        out_path.write_text("# Climate what-if report\n\nNo voyages were processed.\n")
        return

    div_mean = float(df["route_divergence_mean_nm"].mean())
    div_max_mean = float(df["route_divergence_max_nm"].mean())
    div_p95 = float(df["route_divergence_mean_nm"].quantile(0.95))
    base_ade = float(df["baseline_ade_nm"].mean())
    proj_ade = float(df["projected_ade_nm"].mean())
    base_fde = float(df["baseline_fde_nm"].mean())
    proj_fde = float(df["projected_fde_nm"].mean())
    delta_ade = proj_ade - base_ade

    # Top 20 most-affected by mean route divergence.
    top = (
        df
        .sort("route_divergence_mean_nm", descending=True)
        .head(20)
        .select([
            "voyage_id", "mmsi", "declared_destination",
            "route_divergence_mean_nm", "route_divergence_max_nm",
            "baseline_ade_nm", "projected_ade_nm",
        ])
    )

    # Destination cluster breakdown — mean divergence per declared destination.
    by_dest = (
        df
        .group_by("declared_destination")
        .agg([
            pl.len().alias("n_voyages"),
            pl.mean("route_divergence_mean_nm").alias("mean_divergence_nm"),
            pl.mean("baseline_ade_nm").alias("mean_baseline_ade_nm"),
            pl.mean("projected_ade_nm").alias("mean_projected_ade_nm"),
        ])
        .sort("n_voyages", descending=True)
        .head(20)
    )

    lines = []
    lines.append(f"# Climate what-if report ({baseline_label} -> {projected_label})\n")
    lines.append(f"- Voyages compared: **{n:,}**")
    lines.append(f"- Mean route divergence between predictions: "
                 f"**{div_mean:.2f} NM**  (95th pct {div_p95:.2f} NM, "
                 f"mean max-step {div_max_mean:.2f} NM)")
    lines.append("")
    lines.append("## Counterfactual ADE / FDE (averaged over 0-6 h decoder horizon)\n")
    lines.append(f"|                      | ADE (NM) | FDE (NM) |")
    lines.append(f"|----------------------|----------|----------|")
    lines.append(f"| Baseline ice (truth) | {base_ade:.2f}     | {base_fde:.2f}     |")
    lines.append(f"| Projected ice ({projected_label}) | {proj_ade:.2f}     | {proj_fde:.2f}     |")
    lines.append(f"| **Delta (proj - base)** | **{delta_ade:+.2f}** | **{proj_fde - base_fde:+.2f}** |")
    lines.append("")
    lines.append("## Top 20 most-affected voyages (by mean route divergence)\n")
    lines.append("| voyage_id | mmsi | declared_destination | mean_div_NM | max_div_NM | base_ADE | proj_ADE |")
    lines.append("|-----------|------|----------------------|-------------|------------|----------|----------|")
    for row in top.iter_rows(named=True):
        lines.append(
            f"| {row['voyage_id']} | {row['mmsi']} | "
            f"{(row['declared_destination'] or '')[:30]} | "
            f"{row['route_divergence_mean_nm']:.2f} | "
            f"{row['route_divergence_max_nm']:.2f} | "
            f"{row['baseline_ade_nm']:.2f} | "
            f"{row['projected_ade_nm']:.2f} |"
        )
    lines.append("")
    lines.append("## Per-destination cluster (top 20 by voyage count)\n")
    lines.append("| declared_destination | n_voyages | mean_divergence_NM | base_ADE | proj_ADE |")
    lines.append("|----------------------|-----------|---------------------|----------|----------|")
    for row in by_dest.iter_rows(named=True):
        lines.append(
            f"| {(row['declared_destination'] or '')[:30]} | "
            f"{row['n_voyages']} | "
            f"{row['mean_divergence_nm']:.2f} | "
            f"{row['mean_baseline_ade_nm']:.2f} | "
            f"{row['mean_projected_ade_nm']:.2f} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_voyage_panel(
    *,
    voyage_id: int,
    pred_base_lat: np.ndarray, pred_base_lon: np.ndarray,
    pred_proj_lat: np.ndarray, pred_proj_lon: np.ndarray,
    true_lat: np.ndarray, true_lon: np.ndarray,
    base_ice: Optional[np.ndarray],
    proj_ice: Optional[np.ndarray],
    ice_lat: Optional[np.ndarray],
    ice_lon: Optional[np.ndarray],
    title: str,
    out_path: Path,
) -> None:
    """Write a single comparison plot for one voyage.

    Two side-by-side polar-stereographic axes: left = baseline ice context
    with the baseline track + truth; right = projected ice context with
    the projected track + truth. Both panels also include the *other*
    predicted track in faded colour so the divergence is visible at a
    glance.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError as e:  # pragma: no cover
        print(f"[infer_compare] WARNING: matplotlib/cartopy not available: {e}; skipping plot.",
              file=sys.stderr)
        return

    proj = ccrs.NorthPolarStereo(central_longitude=-45.0)
    data_crs = ccrs.PlateCarree()

    fig = plt.figure(figsize=(12, 6), dpi=120)
    axes = [
        fig.add_subplot(1, 2, 1, projection=proj),
        fig.add_subplot(1, 2, 2, projection=proj),
    ]

    # Auto-zoom: pick the bounding box of the union of all three tracks
    # (truth, baseline pred, projected pred) and pad ~1 deg.
    all_lat = np.concatenate([true_lat, pred_base_lat, pred_proj_lat])
    all_lon = np.concatenate([true_lon, pred_base_lon, pred_proj_lon])
    lat_min, lat_max = float(np.nanmin(all_lat)), float(np.nanmax(all_lat))
    lon_min, lon_max = float(np.nanmin(all_lon)), float(np.nanmax(all_lon))
    lat_pad = max(0.5, (lat_max - lat_min) * 0.5)
    lon_pad = max(1.0, (lon_max - lon_min) * 0.5)

    for ax, ice_field, ice_label, focus_pred_lat, focus_pred_lon, focus_col in [
        (axes[0], base_ice, "baseline ice", pred_base_lat, pred_base_lon, "tab:blue"),
        (axes[1], proj_ice, "projected ice", pred_proj_lat, pred_proj_lon, "tab:red"),
    ]:
        ax.set_extent(
            [lon_min - lon_pad, lon_max + lon_pad,
             lat_min - lat_pad, lat_max + lat_pad],
            crs=data_crs,
        )
        ax.add_feature(cfeature.LAND, facecolor="0.85", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=1)
        # Plot ice as a semi-transparent contour if we have it.
        if ice_field is not None and ice_lat is not None and ice_lon is not None:
            # Use pcolormesh in lat/lon (PlateCarree) — cartopy reprojects.
            try:
                ax.pcolormesh(
                    ice_lon, ice_lat, ice_field,
                    cmap="Blues", vmin=0.0, vmax=1.0, alpha=0.55,
                    transform=data_crs, shading="auto", zorder=2,
                )
            except Exception:
                # Fall back to no ice background if pcolormesh chokes
                # (e.g. NaN-only field). The tracks alone are enough.
                pass
        # Truth (black).
        ax.plot(true_lon, true_lat, color="black", linewidth=2.0,
                marker="o", markersize=2.5,
                label="truth", transform=data_crs, zorder=4)
        # The "other" predicted track in faded grey for context.
        other_lat = pred_proj_lat if focus_col == "tab:blue" else pred_base_lat
        other_lon = pred_proj_lon if focus_col == "tab:blue" else pred_base_lon
        ax.plot(other_lon, other_lat,
                color="0.4", linewidth=1.0, linestyle="--",
                label=("projected pred" if focus_col == "tab:blue" else "baseline pred"),
                transform=data_crs, zorder=3)
        # The focal predicted track.
        ax.plot(focus_pred_lon, focus_pred_lat,
                color=focus_col, linewidth=1.8, marker=".", markersize=4,
                label=("baseline pred" if focus_col == "tab:blue" else "projected pred"),
                transform=data_crs, zorder=5)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title(f"{ice_label}", fontsize=10)

    fig.suptitle(f"voyage_id={voyage_id} — {title}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_sample_voyages(
    df: pl.DataFrame,
    base_preds: dict[int, dict[str, np.ndarray]],
    proj_preds: dict[int, dict[str, np.ndarray]],
    *,
    plot_dir: Path,
    n_plots: int = 12,
    seed: int = 0,
    baseline_label: str = "baseline",
    projected_label: str = "projected",
) -> None:
    """Pick a representative sample of voyages and emit comparison plots.

    Selection strategy: split voyages into 3 strata by mean divergence
    (low / mid / high) and sample ``n_plots / 3`` from each, so the user
    sees a spectrum rather than only the worst cases.
    """
    if df.height == 0:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    sorted_df = df.sort("route_divergence_mean_nm")
    n = sorted_df.height
    per = max(1, n_plots // 3)
    strata = [
        sorted_df[: n // 3],
        sorted_df[n // 3: 2 * n // 3],
        sorted_df[2 * n // 3:],
    ]
    chosen: list[int] = []
    for s in strata:
        if s.height == 0:
            continue
        k = min(per, s.height)
        idx = rng.choice(s.height, size=k, replace=False)
        vids = s["voyage_id"].to_numpy()
        for i in idx:
            chosen.append(int(vids[int(i)]))

    for i, vid in enumerate(chosen):
        b = base_preds.get(int(vid))
        p = proj_preds.get(int(vid))
        if b is None or p is None:
            continue
        title = (
            f"div={float(df.filter(pl.col('voyage_id') == vid)['route_divergence_mean_nm'][0]):.1f} NM | "
            f"base_ADE={float(df.filter(pl.col('voyage_id') == vid)['baseline_ade_nm'][0]):.1f} | "
            f"proj_ADE={float(df.filter(pl.col('voyage_id') == vid)['projected_ade_nm'][0]):.1f}"
        )
        out_path = plot_dir / f"route_comparison_{i:03d}_vid{vid}.png"
        _plot_voyage_panel(
            voyage_id=int(vid),
            pred_base_lat=b["pred_lat"], pred_base_lon=b["pred_lon"],
            pred_proj_lat=p["pred_lat"], pred_proj_lon=p["pred_lon"],
            true_lat=b["true_lat"], true_lon=b["true_lon"],
            # We do NOT load the full ice context per plot — keeps things fast.
            # If the user wants ice background, they can re-run with an extension
            # that passes in the loaded grids; for the proof-of-concept the
            # tracks alone make the divergence visible.
            base_ice=None, proj_ice=None,
            ice_lat=None, ice_lon=None,
            title=f"{title} | {baseline_label} vs {projected_label}",
            out_path=out_path,
        )


# ---------------------------------------------------------------------------
# Dataset building (with the points-dir override)
# ---------------------------------------------------------------------------

def _build_voyage_dataset(
    *,
    points_store_root: Path,
    year: int,
    cfg: dict,
) -> VoyageDataset:
    """Build a VoyageDataset that reads from a *custom* points directory.

    ``points_store_root`` is the PARENT of ``year=YYYY`` — i.e. the store
    directory itself (e.g.
    ``.../voyage_points_labeled_coarse_ice_ssp585_2050``).
    """
    with _override_points_dir(points_store_root):
        ds = VoyageDataset(
            split="test",
            resolution=cfg.get("resolution", "coarse"),
            encoder_horizon_min=cfg["encoder_horizon_min"],
            decoder_horizon_min=cfg["decoder_horizon_min"],
            sample_strategy="voyage_start",
            normalize="relative_to_start",
            include_unlabeled=False,
            years=[year],
            include_ice=True,
            seed=0,
        )
    return ds


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

def run_compare(
    *,
    checkpoint: Path,
    baseline_year_dir: Path,
    projected_year_dir: Path,
    out_dir: Path,
    max_voyages: Optional[int] = None,
    batch_size: int = 256,
    device: str = "cuda",
    n_plots: int = 12,
    baseline_label: str = "baseline",
    projected_label: str = "projected",
) -> None:
    """Drive the whole comparison and write outputs under ``out_dir``."""
    baseline_year_dir = Path(baseline_year_dir)
    projected_year_dir = Path(projected_year_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    year = _infer_year_from_path(baseline_year_dir)
    year_proj = _infer_year_from_path(projected_year_dir)
    if year != year_proj:
        raise ValueError(
            f"baseline and projected stores must cover the same calendar year "
            f"(baseline={year}, projected={year_proj}). The day-of-year "
            f"alignment policy assumes they do."
        )
    base_store = _parent_store_dir(baseline_year_dir)
    proj_store = _parent_store_dir(projected_year_dir)

    # Load model + config.
    print(f"[infer_compare] loading model from {checkpoint}")
    model, cfg = load_trained_model(checkpoint, device=device)
    print(f"[infer_compare] model loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    # Build datasets.
    print(f"[infer_compare] building baseline dataset from {base_store}/year={year}")
    base_ds = _build_voyage_dataset(points_store_root=base_store, year=year, cfg=cfg)
    print(f"[infer_compare] baseline voyages: {len(base_ds):,}")

    print(f"[infer_compare] building projected dataset from {proj_store}/year={year}")
    proj_ds = _build_voyage_dataset(points_store_root=proj_store, year=year, cfg=cfg)
    print(f"[infer_compare] projected voyages: {len(proj_ds):,}")

    # Cap if requested.
    if max_voyages is not None:
        # We restrict to the *first* max_voyages voyage_ids that exist in BOTH
        # datasets so the comparison is paired.
        common_vids = (
            set(base_ds._voyage_meta["voyage_id"].to_list())
            & set(proj_ds._voyage_meta["voyage_id"].to_list())
        )
        common_sorted = sorted(common_vids)[: max_voyages]
        base_ds._voyage_meta = base_ds._voyage_meta.filter(
            pl.col("voyage_id").is_in(common_sorted)
        )
        proj_ds._voyage_meta = proj_ds._voyage_meta.filter(
            pl.col("voyage_id").is_in(common_sorted)
        )
        print(f"[infer_compare] capped to {len(base_ds):,} paired voyages")

    # Run inference on both.
    print("[infer_compare] running inference on baseline...")
    t0 = time.time()
    base_preds = _predict_trajectories(model, base_ds, batch_size=batch_size, device=device)
    print(f"  baseline: {len(base_preds):,} voyages in {time.time() - t0:.1f}s")

    print("[infer_compare] running inference on projected...")
    t0 = time.time()
    proj_preds = _predict_trajectories(model, proj_ds, batch_size=batch_size, device=device)
    print(f"  projected: {len(proj_preds):,} voyages in {time.time() - t0:.1f}s")

    # Pull declared_destination from the baseline dataset meta.
    meta = base_ds._voyage_meta
    declared_dest = dict(zip(
        meta["voyage_id"].to_list(),
        meta.get_column("declared_destination").to_list()
        if "declared_destination" in meta.columns else [None] * meta.height,
    ))

    df = _build_per_voyage_results(base_preds, proj_preds, declared_dest)
    out_parquet = out_dir / "per_voyage_results.parquet"
    df.write_parquet(out_parquet)
    print(f"[infer_compare] wrote {out_parquet} ({df.height:,} voyages)")

    # Persist the full per-step predicted trajectories (both scenarios) in
    # long form. Restrict to voyages present in BOTH dicts so the saved
    # trajectories line up with the summary table above.
    common_vids = set(base_preds.keys()) & set(proj_preds.keys())
    base_preds_common = {v: base_preds[v] for v in common_vids}
    proj_preds_common = {v: proj_preds[v] for v in common_vids}
    traj_base = _build_trajectory_long_df(
        base_preds_common, declared_dest, scenario="baseline",
    )
    traj_proj = _build_trajectory_long_df(
        proj_preds_common, declared_dest, scenario="projected",
    )
    traj_df = pl.concat([traj_base, traj_proj], how="vertical")
    traj_parquet = out_dir / "predicted_trajectories.parquet"
    traj_df.write_parquet(traj_parquet)
    print(
        f"[infer_compare] wrote {traj_parquet} "
        f"({traj_df.height:,} rows: "
        f"baseline={traj_base.height:,}, projected={traj_proj.height:,})"
    )

    summary_path = out_dir / "summary.md"
    _write_summary(df, summary_path,
                   baseline_label=baseline_label, projected_label=projected_label)
    print(f"[infer_compare] wrote {summary_path}")

    # Sample plots.
    plot_dir = out_dir / "plots"
    print(f"[infer_compare] writing up to {n_plots} sample plots to {plot_dir}...")
    _plot_sample_voyages(
        df, base_preds, proj_preds,
        plot_dir=plot_dir, n_plots=n_plots,
        baseline_label=baseline_label, projected_label=projected_label,
    )

    print("[infer_compare] done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Path to checkpoint_best.pt (config.json should sit next to it).")
    p.add_argument("--baseline-store", type=Path, required=True,
                   help="year=YYYY directory with historical-ice voyage points.")
    p.add_argument("--projected-store", type=Path, required=True,
                   help="year=YYYY directory with projected-ice voyage points (from swap_ice).")
    p.add_argument("--out", type=Path, required=True,
                   help="Output report directory.")
    p.add_argument("--max-voyages", type=int, default=None,
                   help="Cap the number of paired voyages compared (default: all).")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-plots", type=int, default=12)
    p.add_argument("--baseline-label", default="baseline",
                   help="Label used in the report header (e.g. 'NSIDC 2019').")
    p.add_argument("--projected-label", default="projected",
                   help="Label used in the report header (e.g. 'SSP5-8.5 2050').")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    run_compare(
        checkpoint=args.checkpoint,
        baseline_year_dir=args.baseline_store,
        projected_year_dir=args.projected_store,
        out_dir=args.out,
        max_voyages=args.max_voyages,
        batch_size=args.batch_size,
        device=args.device,
        n_plots=args.n_plots,
        baseline_label=args.baseline_label,
        projected_label=args.projected_label,
    )


if __name__ == "__main__":
    main()
