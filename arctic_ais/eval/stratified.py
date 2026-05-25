"""Per-vessel-type (NTYPE) stratified evaluation of a trained model.

Sawada asked us to break the headline ADE/FDE numbers down by vessel
category so we can tell whether the model generalises evenly across the
fleet or relies on (say) container-ship voyages dominating the average.

This module evaluates a trained :class:`DestSeq2SeqGRU` checkpoint on a
single voyage-points partition (e.g. ``year=2019``) and writes per-class
metrics under ``out_dir``:

    per_class_metrics.parquet   one row per NTYPE class
                                cols: ntype, n_voyages,
                                      ade_15, ade_60, ade_180, ade_360,
                                      fde_15, fde_60, fde_180, fde_360,
                                      dest_top1, dest_top5
    per_class_metrics.png       grouped bar chart of ADE per horizon
    per_class_summary.md        readable markdown summary

CLI
---
::

    python -m arctic_ais.eval.stratified \\
        --checkpoint runs/gru_ice_headline/checkpoint_best.pt \\
        --voyage-store data/parquet/voyage_points_labeled_coarse_ice/year=2019 \\
        --out reports/eval_stratified_gru_ice_2019

Notes
-----
* The MMSI test split is honoured: voyages from train/val vessels are
  excluded so the per-class numbers stay comparable to the headline
  ``test_metrics.json``.
* NTYPE is looked up per-MMSI from the same static CSV the dataset
  uses (``StaticVesselFeatures``). MMSIs whose NTYPE is missing fall
  into the ``UNKNOWN`` bucket.
* Metrics use the project's official ``ade`` / ``fde`` /
  ``destination_top_k_accuracy`` from ``arctic_ais.models.common``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from arctic_ais.models.common import (
    StaticVesselFeatures,
    VoyageDataset,
    ade,
    destination_top_k_accuracy,
    fde,
)
from arctic_ais.climate.model_loader import load_trained_model


# ---------------------------------------------------------------------------
# Horizons we care about. Mirrors HORIZONS_MIN in the trainer so the
# headline numbers are directly comparable to test_metrics.json.
# ---------------------------------------------------------------------------
DEFAULT_HORIZONS_MIN: list[int] = [15, 60, 180, 360]


def _horizon_label(minutes: int) -> str:
    """Short label like '15m', '1h', '3h', '6h' — used in column names."""
    if minutes < 60:
        return f"{minutes}m"
    h = minutes // 60
    return f"{h}h"


# ---------------------------------------------------------------------------
# Path helpers (mirrors climate.infer_compare)
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"year=(\d{4})$")


def _infer_year_from_path(year_dir: Path) -> int:
    m = _YEAR_RE.search(year_dir.name)
    if not m:
        raise ValueError(
            f"Expected a year=YYYY directory; got {year_dir}. "
            f"Pass --year explicitly if needed."
        )
    return int(m.group(1))


def _parent_store_dir(year_dir: Path) -> Path:
    return year_dir.parent


@contextlib.contextmanager
def _override_points_dir(custom_dir: Path):
    """Temporarily override ``dataset._points_dir`` so VoyageDataset reads
    from our explicit ``--voyage-store`` instead of building the path from
    (resolution, labeled, with_ice).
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
# Local-km -> lat/lon inverse (mirrors train._local_km_to_latlon)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Collate (mirrors climate.infer_compare._make_collate_with_anchors)
# ---------------------------------------------------------------------------

def _make_collate_with_anchors(dataset: VoyageDataset):
    """Pack each batch with (lat0, lon0) so the loss + lat/lon inverse work."""
    from torch.utils.data.dataloader import default_collate

    vid_to_anchor: dict[int, tuple[float, float]] = {}
    for vid, points in dataset._points_by_voyage.items():
        try:
            lat0 = float(points["lat"][0])
            lon0 = float(points["lon"][0])
        except (IndexError, KeyError, TypeError):
            continue
        vid_to_anchor[int(vid)] = (lat0, lon0)
    _DEFAULT = (60.0, 0.0)

    def collate(samples):
        batch = default_collate(samples)
        vids = batch["voyage_id"].long().tolist()
        lat0s = [0.0] * len(vids)
        lon0s = [0.0] * len(vids)
        for i, v in enumerate(vids):
            la, lo = vid_to_anchor.get(int(v), _DEFAULT)
            lat0s[i] = la
            lon0s[i] = lo
        batch["lat0"] = torch.tensor(lat0s, dtype=torch.float32)
        batch["lon0"] = torch.tensor(lon0s, dtype=torch.float32)
        return batch

    return collate


# ---------------------------------------------------------------------------
# NTYPE lookup
# ---------------------------------------------------------------------------

def _build_ntype_by_mmsi(static_csv: Path) -> dict[int, str]:
    """Return ``mmsi -> NTYPE string`` for the whole static CSV.

    Unlike ``StaticVesselFeatures`` (which collapses to integer IDs), this
    keeps the *human-readable* category so the stratified report can be
    read without cross-referencing the vocab dict.
    """
    if not static_csv.exists():
        return {}
    df = pl.read_csv(
        static_csv, infer_schema_length=10_000, ignore_errors=True,
    ).select([
        pl.col("mmsi").cast(pl.Int32, strict=False),
        pl.col("NTYPE").cast(pl.Utf8),
    ]).unique(subset=["mmsi"], keep="first")
    return {
        int(m): (nt if nt is not None else "UNKNOWN")
        for m, nt in zip(df["mmsi"].to_list(), df["NTYPE"].to_list())
        if m is not None
    }


# ---------------------------------------------------------------------------
# Per-voyage prediction collector (also keeps the destination logits so we
# can score top-1 / top-5 per class).
# ---------------------------------------------------------------------------

@torch.no_grad()
def _predict_all(
    model: torch.nn.Module,
    dataset: VoyageDataset,
    *,
    batch_size: int,
    device: str,
    max_horizon_steps: int,
) -> dict[str, np.ndarray]:
    """Run the model over the whole dataset and return arrays of shape
    [N, T] (lat/lon for pred + truth) plus [N, n_clusters] logits and the
    [N] mmsi / true cluster ids."""
    collate = _make_collate_with_anchors(dataset)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate, num_workers=0,
        pin_memory=(device == "cuda"),
    )

    pred_lats: list[np.ndarray] = []
    pred_lons: list[np.ndarray] = []
    true_lats: list[np.ndarray] = []
    true_lons: list[np.ndarray] = []
    mmsis: list[np.ndarray] = []
    voyage_ids: list[np.ndarray] = []
    dest_logits_list: list[np.ndarray] = []
    dest_true: list[np.ndarray] = []

    for batch in loader:
        batch = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        out = model(batch, use_true_destination=False, teacher_forcing_p=0.0)
        pred = out["pred_trajectory"]              # [B, T, C]
        true = batch["decoder_target"]             # [B, T, C]
        lat0, lon0 = batch["lat0"], batch["lon0"]

        pl_lat, pl_lon = _local_km_to_latlon(pred[..., 0], pred[..., 1], lat0, lon0)
        tl_lat, tl_lon = _local_km_to_latlon(true[..., 0], true[..., 1], lat0, lon0)

        T = pl_lat.shape[1]
        T_keep = min(T, max_horizon_steps)
        pred_lats.append(pl_lat[:, :T_keep].cpu().numpy().astype(np.float32))
        pred_lons.append(pl_lon[:, :T_keep].cpu().numpy().astype(np.float32))
        true_lats.append(tl_lat[:, :T_keep].cpu().numpy().astype(np.float32))
        true_lons.append(tl_lon[:, :T_keep].cpu().numpy().astype(np.float32))

        mmsis.append(batch["mmsi"].long().cpu().numpy().astype(np.int64))
        voyage_ids.append(batch["voyage_id"].long().cpu().numpy().astype(np.int64))
        dl = out.get("dest_logits", None)
        if dl is not None:
            dest_logits_list.append(dl.float().cpu().numpy())
        dest_true.append(batch["destination_id"].long().cpu().numpy().astype(np.int64))

    if not pred_lats:
        return {
            "pred_lat": np.zeros((0, max_horizon_steps), dtype=np.float32),
            "pred_lon": np.zeros((0, max_horizon_steps), dtype=np.float32),
            "true_lat": np.zeros((0, max_horizon_steps), dtype=np.float32),
            "true_lon": np.zeros((0, max_horizon_steps), dtype=np.float32),
            "mmsi": np.zeros((0,), dtype=np.int64),
            "voyage_id": np.zeros((0,), dtype=np.int64),
            "dest_logits": np.zeros((0, 0), dtype=np.float32),
            "dest_true": np.zeros((0,), dtype=np.int64),
        }

    return {
        "pred_lat": np.concatenate(pred_lats, axis=0),
        "pred_lon": np.concatenate(pred_lons, axis=0),
        "true_lat": np.concatenate(true_lats, axis=0),
        "true_lon": np.concatenate(true_lons, axis=0),
        "mmsi": np.concatenate(mmsis, axis=0),
        "voyage_id": np.concatenate(voyage_ids, axis=0),
        "dest_logits": np.concatenate(dest_logits_list, axis=0) if dest_logits_list else np.zeros((0, 0), dtype=np.float32),
        "dest_true": np.concatenate(dest_true, axis=0),
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _horizon_index(minutes: int, decoder_horizon_min: int, decoder_len: int) -> Optional[int]:
    """Decoder-step index for a given prediction horizon (None if too long)."""
    if minutes > decoder_horizon_min:
        return None
    step = decoder_horizon_min / decoder_len
    idx = int(round(minutes / step)) - 1
    return max(0, min(decoder_len - 1, idx))


def _aggregate_per_class(
    *,
    preds: dict[str, np.ndarray],
    ntype_by_mmsi: dict[int, str],
    horizons_min: list[int],
    decoder_horizon_min: int,
    decoder_len: int,
) -> pl.DataFrame:
    """Bucket every voyage by NTYPE and compute ADE@horizon / FDE@horizon /
    top-k destination accuracy per bucket."""
    pred_lat = preds["pred_lat"]
    pred_lon = preds["pred_lon"]
    true_lat = preds["true_lat"]
    true_lon = preds["true_lon"]
    mmsis = preds["mmsi"]
    logits = preds["dest_logits"]
    dest_true = preds["dest_true"]

    N = pred_lat.shape[0]
    if N == 0:
        cols: dict[str, list] = {"ntype": [], "n_voyages": []}
        for m in horizons_min:
            cols[f"ade_{m}"] = []
            cols[f"fde_{m}"] = []
        cols["dest_top1"] = []
        cols["dest_top5"] = []
        return pl.DataFrame(cols)

    # Map MMSI -> NTYPE string (UNKNOWN if missing).
    ntype_per_voyage = np.array(
        [ntype_by_mmsi.get(int(m), "UNKNOWN") for m in mmsis],
        dtype=object,
    )

    # Resolve horizon indices once.
    horizon_idx: dict[int, int] = {}
    for h in horizons_min:
        idx = _horizon_index(h, decoder_horizon_min, decoder_len)
        if idx is not None:
            horizon_idx[h] = idx

    # Unique classes, sorted alphabetically for a stable report.
    classes = sorted(set(ntype_per_voyage.tolist()))

    rows = []
    for cls in classes:
        mask = ntype_per_voyage == cls
        n = int(mask.sum())
        if n == 0:
            continue
        row: dict[str, object] = {"ntype": cls, "n_voyages": n}

        sub_pred_lat = pred_lat[mask]
        sub_pred_lon = pred_lon[mask]
        sub_true_lat = true_lat[mask]
        sub_true_lon = true_lon[mask]

        for h, idx in horizon_idx.items():
            # ADE up to and including step `idx` (slice is idx+1 wide).
            ade_vals = ade(
                sub_pred_lat[:, : idx + 1],
                sub_pred_lon[:, : idx + 1],
                sub_true_lat[:, : idx + 1],
                sub_true_lon[:, : idx + 1],
            )
            fde_vals = fde(
                sub_pred_lat[:, idx: idx + 1],
                sub_pred_lon[:, idx: idx + 1],
                sub_true_lat[:, idx: idx + 1],
                sub_true_lon[:, idx: idx + 1],
            )
            # ade()/fde() return per-row NM; aggregate via nanmean to ignore
            # rare NaN rows (matches the trainer's NaN-safe accumulation).
            row[f"ade_{h}"] = float(np.nanmean(ade_vals)) if ade_vals.size else float("nan")
            row[f"fde_{h}"] = float(np.nanmean(fde_vals)) if fde_vals.size else float("nan")
        # Fill missing horizons with NaN (e.g. if a longer horizon is asked
        # but decoder is shorter — we still emit the column).
        for h in horizons_min:
            row.setdefault(f"ade_{h}", float("nan"))
            row.setdefault(f"fde_{h}", float("nan"))

        # Destination top-k for this class.
        if logits.size and dest_true.size:
            sub_logits = logits[mask]
            sub_true = dest_true[mask]
            row["dest_top1"] = float(destination_top_k_accuracy(sub_logits, sub_true, k=1))
            row["dest_top5"] = float(destination_top_k_accuracy(sub_logits, sub_true, k=5))
        else:
            row["dest_top1"] = float("nan")
            row["dest_top5"] = float("nan")

        rows.append(row)

    # Sort by voyage count descending so the biggest classes head the table.
    df = pl.DataFrame(rows).sort("n_voyages", descending=True)
    return df


# ---------------------------------------------------------------------------
# Plot + summary
# ---------------------------------------------------------------------------

def _plot_per_class_ade(
    df: pl.DataFrame,
    horizons_min: list[int],
    out_path: Path,
) -> None:
    """Grouped bar chart: one bar per horizon for each NTYPE class.

    Matches the figure style used throughout the Sawada report (black box
    spines, no gridlines, teal categorical palette).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"[stratified] matplotlib not available; skipping {out_path}")
        return

    from arctic_ais.figures.style import (
        CATEGORICAL_ORDER, COLORS, black_box, setup_style,
    )

    setup_style()

    if df.height == 0:
        # Emit a tiny placeholder so callers can still confirm the file exists.
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No voyages to plot",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    classes = df["ntype"].to_list()
    n_classes = len(classes)
    n_h = len(horizons_min)

    # Build the [class, horizon] ADE matrix.
    ade_mat = np.full((n_classes, n_h), np.nan, dtype=np.float32)
    for j, h in enumerate(horizons_min):
        col = f"ade_{h}"
        if col in df.columns:
            ade_mat[:, j] = np.asarray(df[col].to_list(), dtype=np.float32)

    width = 0.8 / n_h
    x = np.arange(n_classes)
    fig_w = max(7.0, 0.85 * n_classes + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, 4.2))

    # Use the teal-led palette; cycle if more horizons than colours.
    palette = list(CATEGORICAL_ORDER)
    for j, h in enumerate(horizons_min):
        offset = (j - (n_h - 1) / 2) * width
        ax.bar(
            x + offset,
            ade_mat[:, j],
            width=width,
            color=palette[j % len(palette)],
            edgecolor="black",
            linewidth=0.5,
            label=f"{_horizon_label(h)}",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel("ADE (NM)")
    ax.set_title("Per-NTYPE ADE at each horizon")
    ax.legend(title="horizon", loc="upper left")
    black_box(ax)

    # Annotate voyage counts above the cluster.
    n_voyages = df["n_voyages"].to_list()
    y_top = float(np.nanmax(ade_mat)) if np.isfinite(np.nanmax(ade_mat)) else 1.0
    for i, n in enumerate(n_voyages):
        ax.text(
            x[i], y_top * 1.02,
            f"n={n:,}",
            ha="center", va="bottom",
            fontsize=7, color=COLORS["gray"],
        )
    ax.set_ylim(top=y_top * 1.15)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_summary(
    df: pl.DataFrame,
    horizons_min: list[int],
    out_path: Path,
    *,
    checkpoint: Path,
    voyage_store: Path,
    n_voyages_total: int,
) -> None:
    lines: list[str] = []
    lines.append("# Stratified evaluation (by vessel NTYPE)\n")
    lines.append(f"- Checkpoint: `{checkpoint}`")
    lines.append(f"- Voyage store: `{voyage_store}`")
    lines.append(f"- Voyages evaluated: **{n_voyages_total:,}** (test-split MMSIs only)")
    lines.append(f"- Horizons (min): {horizons_min}\n")

    if df.height == 0:
        lines.append("No voyages matched the filter; nothing to summarise.\n")
        out_path.write_text("\n".join(lines))
        return

    # Build the main table.
    header_cells = ["NTYPE", "n_voyages"]
    for h in horizons_min:
        header_cells.append(f"ADE_{_horizon_label(h)}")
    for h in horizons_min:
        header_cells.append(f"FDE_{_horizon_label(h)}")
    header_cells += ["top1", "top5"]
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("|" + "---|" * len(header_cells))

    for row in df.iter_rows(named=True):
        cells = [str(row["ntype"]), f"{int(row['n_voyages']):,}"]
        for h in horizons_min:
            v = row.get(f"ade_{h}", float("nan"))
            cells.append("nan" if v != v else f"{v:.2f}")
        for h in horizons_min:
            v = row.get(f"fde_{h}", float("nan"))
            cells.append("nan" if v != v else f"{v:.2f}")
        t1 = row.get("dest_top1", float("nan"))
        t5 = row.get("dest_top5", float("nan"))
        cells.append("nan" if t1 != t1 else f"{t1:.3f}")
        cells.append("nan" if t5 != t5 else f"{t5:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Best / worst at the longest horizon.
    primary = max(horizons_min)
    col = f"ade_{primary}"
    if col in df.columns and df.height >= 2:
        sorted_df = df.sort(col, descending=False)
        best = sorted_df.head(3)
        worst = sorted_df.tail(3).reverse()  # worst first
        lines.append(f"## Best 3 classes by ADE@{_horizon_label(primary)} (lowest = best)\n")
        for r in best.iter_rows(named=True):
            lines.append(
                f"- **{r['ntype']}** — ADE@{_horizon_label(primary)}={r[col]:.2f} NM "
                f"(n={int(r['n_voyages']):,})"
            )
        lines.append("")
        lines.append(f"## Worst 3 classes by ADE@{_horizon_label(primary)} (highest = worst)\n")
        for r in worst.iter_rows(named=True):
            lines.append(
                f"- **{r['ntype']}** — ADE@{_horizon_label(primary)}={r[col]:.2f} NM "
                f"(n={int(r['n_voyages']):,})"
            )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def stratified_evaluation(
    checkpoint_path: Path,
    voyage_store: Path,
    out_dir: Path,
    *,
    horizons_min: list[int] = DEFAULT_HORIZONS_MIN,
    batch_size: int = 64,
    device: str = "cuda",
) -> dict[str, pl.DataFrame]:
    """Evaluate a trained model stratified by vessel NTYPE.

    Parameters
    ----------
    checkpoint_path
        Path to ``checkpoint_best.pt`` (a ``config.json`` is expected next
        to it — same convention as ``climate.model_loader``).
    voyage_store
        A ``year=YYYY`` directory inside a ``voyage_points_*`` store. The
        parent store is auto-detected and ``VoyageDataset`` is pointed at
        it through a monkey-patch (so we don't need to mutate any
        absolute-path config).
    out_dir
        Where to write ``per_class_metrics.parquet``, ``per_class_metrics.png``
        and ``per_class_summary.md``.
    horizons_min
        Prediction horizons (minutes) to score. Defaults to
        ``[15, 60, 180, 360]`` to match the trainer's headline metrics.
    batch_size, device
        Inference loader controls.

    Returns
    -------
    dict
        ``{"per_class_metrics": pl.DataFrame}`` — handy for notebook use.
    """
    checkpoint_path = Path(checkpoint_path)
    voyage_store = Path(voyage_store)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    year = _infer_year_from_path(voyage_store)
    store_root = _parent_store_dir(voyage_store)

    print(f"[stratified] loading model from {checkpoint_path}")
    model, cfg = load_trained_model(checkpoint_path, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[stratified] model loaded ({n_params:,} params)")

    decoder_horizon_min = int(cfg.get("decoder_horizon_min", 360))
    encoder_horizon_min = int(cfg.get("encoder_horizon_min", 60))
    use_ice = bool(cfg.get("use_ice", cfg.get("n_input_features", 5) >= 6))

    print(f"[stratified] building dataset from {store_root}/year={year}")
    t0 = time.time()
    with _override_points_dir(store_root):
        dataset = VoyageDataset(
            split="test",
            resolution=cfg.get("resolution", "coarse"),
            encoder_horizon_min=encoder_horizon_min,
            decoder_horizon_min=decoder_horizon_min,
            sample_strategy="voyage_start",
            normalize="relative_to_start",
            include_unlabeled=False,
            years=[year],
            include_ice=use_ice,
            seed=0,
        )
    print(f"[stratified] dataset built in {time.time() - t0:.1f}s "
          f"({len(dataset):,} voyages)")

    decoder_len = dataset.decoder_len
    print(f"[stratified] running inference (batch_size={batch_size})...")
    t0 = time.time()
    preds = _predict_all(
        model, dataset,
        batch_size=batch_size, device=device,
        max_horizon_steps=decoder_len,
    )
    print(f"[stratified] inference complete in {time.time() - t0:.1f}s "
          f"({preds['pred_lat'].shape[0]:,} voyages)")

    # NTYPE lookup (string form for the report).
    from arctic_ais.paths import STATIC_CSV
    ntype_by_mmsi = _build_ntype_by_mmsi(STATIC_CSV)

    per_class = _aggregate_per_class(
        preds=preds,
        ntype_by_mmsi=ntype_by_mmsi,
        horizons_min=horizons_min,
        decoder_horizon_min=decoder_horizon_min,
        decoder_len=decoder_len,
    )

    # Write outputs.
    parquet_path = out_dir / "per_class_metrics.parquet"
    per_class.write_parquet(parquet_path)
    print(f"[stratified] wrote {parquet_path}")

    png_path = out_dir / "per_class_metrics.png"
    _plot_per_class_ade(per_class, horizons_min=horizons_min, out_path=png_path)
    print(f"[stratified] wrote {png_path}")

    md_path = out_dir / "per_class_summary.md"
    _write_summary(
        per_class,
        horizons_min=horizons_min,
        out_path=md_path,
        checkpoint=checkpoint_path,
        voyage_store=voyage_store,
        n_voyages_total=int(preds["pred_lat"].shape[0]),
    )
    print(f"[stratified] wrote {md_path}")

    return {"per_class_metrics": per_class}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Path to checkpoint_best.pt (with config.json beside it).")
    p.add_argument("--voyage-store", type=Path, required=True,
                   help="A year=YYYY directory inside a voyage_points_* parquet store.")
    p.add_argument("--out", type=Path, required=True,
                   help="Output directory for the per-class artefacts.")
    p.add_argument("--horizons", type=int, nargs="+",
                   default=DEFAULT_HORIZONS_MIN,
                   help="Prediction horizons in MINUTES (default: 15 60 180 360).")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    stratified_evaluation(
        checkpoint_path=args.checkpoint,
        voyage_store=args.voyage_store,
        out_dir=args.out,
        horizons_min=list(args.horizons),
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
