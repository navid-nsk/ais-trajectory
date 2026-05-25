"""Internal debug utility: actual-vs-predicted voyage polyline plotter.

This is **not** a deliverable figure. It exists to let us eyeball model
predictions during development. Polished publication-grade polylines are
produced later (Phase 7j) once we have properly trained models.

Two entry points:

- ``plot_voyage_tracks(checkpoint, voyage_store, voyage_ids, out_dir)``
  Single-model debug: one PNG per voyage showing truth (black dots + line)
  and the model prediction (single colour line).

- ``compare_scenarios(scenarios, voyage_store, voyage_ids, out_dir)``
  Overlay variant: same voyage, multiple model predictions (one per
  "scenario" — e.g. baseline-ice vs projected-ice, or two model
  checkpoints). Each scenario gets one colour.

CLI
---

::

    python -m arctic_ais.viz.track_compare \\
        --checkpoint runs/gru_ice_headline/checkpoint_best.pt \\
        --voyage-store data/parquet/voyage_points_labeled_coarse_ice/year=2019 \\
        --voyage-ids 257037140000009,244675000000048 \\
        --out tmp/debug_tracks

Style notes
-----------
Deliberately plain: 6x6 inches, single panel, 100 dpi, faint coastline,
no fancy callouts. The point is to spot bugs fast, not to look good.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Small helpers (kept local so this module is debug-self-contained).
# ---------------------------------------------------------------------------

_R_NM = 3440.065
_YEAR_RE = re.compile(r"year=(\d{4})$")


def _infer_year_from_path(year_dir: Path) -> int:
    m = _YEAR_RE.search(year_dir.name)
    if not m:
        raise ValueError(
            f"Expected a year=YYYY directory; got {year_dir}."
        )
    return int(m.group(1))


def _parent_store_dir(year_dir: Path) -> Path:
    return year_dir.parent


def _local_km_to_latlon_np(
    y_km: np.ndarray, x_km: np.ndarray,
    lat0: float, lon0: float,
) -> tuple[np.ndarray, np.ndarray]:
    cos_lat0 = max(np.cos(np.deg2rad(lat0)), 1e-3)
    lat = lat0 + y_km / 111.0
    lon = lon0 + x_km / (111.0 * cos_lat0)
    return lat, lon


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


# ---------------------------------------------------------------------------
# Prediction container — the unit we plot.
# ---------------------------------------------------------------------------

@dataclass
class _VoyagePrediction:
    """Lat/lon arrays for one voyage's truth and one predicted track."""

    voyage_id: int
    mmsi: int
    true_lat: np.ndarray
    true_lon: np.ndarray
    pred_lat: np.ndarray
    pred_lon: np.ndarray
    ade_nm: Optional[float] = None  # mean Haversine over the decoder horizon
    ade_at_6h_nm: Optional[float] = None  # specifically at the 6-h mark if available


# ---------------------------------------------------------------------------
# Inference: run one checkpoint over a voyage store, return per-voyage tracks.
# ---------------------------------------------------------------------------

def _run_inference(
    checkpoint_path: Path,
    voyage_year_dir: Path,
    *,
    voyage_ids: Optional[Iterable[int]] = None,
    encoder_horizon_min: int = 60,
    decoder_horizon_min: int = 360,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[int, _VoyagePrediction]:
    """Run a single checkpoint on the requested voyage_ids.

    Returns a dict ``voyage_id -> _VoyagePrediction``. Any voyage_id that
    couldn't be found in the store is silently skipped (caller can detect
    by membership).
    """
    # Late imports keep the module importable in environments without torch
    # (e.g. on a doc-build machine running the smoke test below in mock-only
    # mode).
    import torch  # noqa: F401  (used implicitly through the loader)
    from torch.utils.data import DataLoader
    from torch.utils.data.dataloader import default_collate

    import polars as pl

    from arctic_ais.models.common import VoyageDataset
    from arctic_ais.models.common import dataset as ds_mod
    from arctic_ais.climate.model_loader import load_trained_model

    voyage_year_dir = Path(voyage_year_dir)
    year = _infer_year_from_path(voyage_year_dir)
    store_root = _parent_store_dir(voyage_year_dir)

    # Load model + cfg.
    model, cfg = load_trained_model(checkpoint_path, device=device)

    # Monkey-patch _points_dir so VoyageDataset reads from `store_root`.
    original_points_dir = ds_mod._points_dir

    def _patched_points_dir(resolution: str, labeled: bool, with_ice: bool = False) -> Path:
        return store_root

    ds_mod._points_dir = _patched_points_dir
    try:
        ds = VoyageDataset(
            split="test",
            resolution=cfg.get("resolution", "coarse"),
            encoder_horizon_min=cfg.get("encoder_horizon_min", encoder_horizon_min),
            decoder_horizon_min=cfg.get("decoder_horizon_min", decoder_horizon_min),
            sample_strategy="voyage_start",
            normalize="relative_to_start",
            include_unlabeled=False,
            years=[year],
            include_ice=True,
            seed=0,
        )
    finally:
        ds_mod._points_dir = original_points_dir

    # Restrict to requested voyage_ids if provided.
    if voyage_ids is not None:
        wanted = sorted(set(int(v) for v in voyage_ids))
        ds._voyage_meta = ds._voyage_meta.filter(
            pl.col("voyage_id").is_in(wanted)
        )

    if len(ds) == 0:
        return {}

    # Build the (lat0, lon0) anchor collate fn (clone of the one in
    # arctic_ais.climate.infer_compare).
    anchors = ds._points_by_voyage
    vid_to_anchor: dict[int, tuple[float, float]] = {}
    for vid, pts in anchors.items():
        try:
            lat0 = float(pts["lat"][0])
            lon0 = float(pts["lon"][0])
        except (IndexError, KeyError, TypeError):
            continue
        vid_to_anchor[int(vid)] = (lat0, lon0)
    _DEFAULT = (60.0, 0.0)

    def _collate(samples):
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

    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=_collate, num_workers=0,
        pin_memory=(device == "cuda"),
    )

    out: dict[int, _VoyagePrediction] = {}
    dec_horizon = cfg.get("decoder_horizon_min", decoder_horizon_min)
    # Decoder cadence is implied by the dataset; we just pull the step
    # closest to 6h from the end.
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                     for k, v in batch.items()}
            result = model(batch, use_true_destination=False, teacher_forcing_p=0.0)
            pred = result["pred_trajectory"]   # [B, T, C]
            true = batch["decoder_target"]
            lat0 = batch["lat0"].cpu().numpy()
            lon0 = batch["lon0"].cpu().numpy()
            vids = batch["voyage_id"].long().cpu().numpy()
            mmsis = batch["mmsi"].long().cpu().numpy()
            pred_y = pred[..., 0].cpu().numpy()
            pred_x = pred[..., 1].cpu().numpy()
            true_y = true[..., 0].cpu().numpy()
            true_x = true[..., 1].cpu().numpy()
            for i in range(len(vids)):
                la, lo = float(lat0[i]), float(lon0[i])
                p_lat, p_lon = _local_km_to_latlon_np(pred_y[i], pred_x[i], la, lo)
                t_lat, t_lon = _local_km_to_latlon_np(true_y[i], true_x[i], la, lo)
                err = _haversine_nm_np(p_lat, p_lon, t_lat, t_lon)
                # Approximate 6-h index = last step (decoder_horizon defaults to 360 min).
                idx_6h = min(len(err) - 1, int(round(360 / max(1, dec_horizon) * (len(err) - 1))))
                out[int(vids[i])] = _VoyagePrediction(
                    voyage_id=int(vids[i]),
                    mmsi=int(mmsis[i]),
                    true_lat=t_lat.astype(np.float32),
                    true_lon=t_lon.astype(np.float32),
                    pred_lat=p_lat.astype(np.float32),
                    pred_lon=p_lon.astype(np.float32),
                    ade_nm=float(err.mean()),
                    ade_at_6h_nm=float(err[idx_6h]),
                )
    return out


# ---------------------------------------------------------------------------
# Plotting (single panel, deliberately plain).
# ---------------------------------------------------------------------------

def _get_axes(extent: Optional[tuple[float, float, float, float]],
              all_lats: np.ndarray, all_lons: np.ndarray):
    """Build a single NorthPolarStereo axes object, returns (fig, ax)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    proj = ccrs.NorthPolarStereo(central_longitude=-45.0)
    data_crs = ccrs.PlateCarree()

    fig = plt.figure(figsize=(6, 6), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=proj)

    if extent is None:
        lat_min, lat_max = float(np.nanmin(all_lats)), float(np.nanmax(all_lats))
        lon_min, lon_max = float(np.nanmin(all_lons)), float(np.nanmax(all_lons))
        lat_pad = max(0.5, (lat_max - lat_min) * 0.5)
        lon_pad = max(1.0, (lon_max - lon_min) * 0.5)
        extent = (lon_min - lon_pad, lon_max + lon_pad,
                  lat_min - lat_pad, lat_max + lat_pad)

    ax.set_extent(list(extent), crs=data_crs)
    ax.add_feature(cfeature.LAND, facecolor="0.92", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="0.5", zorder=1)
    return fig, ax, data_crs


def _save_single_voyage_plot(
    pred: _VoyagePrediction,
    out_path: Path,
    *,
    title: Optional[str] = None,
    extent: Optional[tuple[float, float, float, float]] = None,
    pred_color: str = "tab:blue",
) -> Path:
    all_lats = np.concatenate([pred.true_lat, pred.pred_lat])
    all_lons = np.concatenate([pred.true_lon, pred.pred_lon])
    fig, ax, data_crs = _get_axes(extent, all_lats, all_lons)

    # Truth: black, thin line + dots at each point.
    ax.plot(pred.true_lon, pred.true_lat, color="black", linewidth=0.9,
            transform=data_crs, zorder=3)
    ax.plot(pred.true_lon, pred.true_lat, color="black", marker="o",
            markersize=2.5, linestyle="None",
            transform=data_crs, zorder=4)

    # Prediction: single coloured line, light marker.
    ax.plot(pred.pred_lon, pred.pred_lat, color=pred_color, linewidth=1.4,
            marker=".", markersize=3.5,
            transform=data_crs, zorder=5)

    # Title: voyage_id + MMSI + ADE@6h.
    if title is None:
        ade6 = (f"{pred.ade_at_6h_nm:.1f} NM"
                if pred.ade_at_6h_nm is not None else "n/a")
        title = f"vid={pred.voyage_id}  mmsi={pred.mmsi}  ADE@6h={ade6}"
    ax.set_title(title, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out_path


def _save_multi_scenario_plot(
    truth_lat: np.ndarray,
    truth_lon: np.ndarray,
    scenario_preds: list[tuple[str, _VoyagePrediction]],
    out_path: Path,
    *,
    title: str,
    extent: Optional[tuple[float, float, float, float]] = None,
) -> Path:
    palette = [
        "tab:blue", "tab:red", "tab:green", "tab:purple",
        "tab:orange", "tab:brown", "tab:pink", "tab:olive",
    ]
    lats = [truth_lat] + [p.pred_lat for _, p in scenario_preds]
    lons = [truth_lon] + [p.pred_lon for _, p in scenario_preds]
    all_lats = np.concatenate(lats)
    all_lons = np.concatenate(lons)
    fig, ax, data_crs = _get_axes(extent, all_lats, all_lons)

    # Truth
    ax.plot(truth_lon, truth_lat, color="black", linewidth=0.9,
            transform=data_crs, zorder=3)
    ax.plot(truth_lon, truth_lat, color="black", marker="o", markersize=2.5,
            linestyle="None", transform=data_crs, zorder=4)

    handles = []
    for i, (label, pred) in enumerate(scenario_preds):
        c = palette[i % len(palette)]
        line, = ax.plot(pred.pred_lon, pred.pred_lat, color=c, linewidth=1.4,
                        marker=".", markersize=3.5,
                        label=label, transform=data_crs, zorder=5 + i)
        handles.append(line)

    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper left", fontsize=7, framealpha=0.7)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_voyage_tracks(
    checkpoint_path: Path,
    voyage_store: Path,
    voyage_ids: list[int],
    out_dir: Path,
    *,
    horizons_min: int = 360,
    encoder_horizon_min: int = 60,
    titles: Optional[dict[int, str]] = None,
    extent: Optional[tuple[float, float, float, float]] = None,
    device: str = "cuda",
    pred_color: str = "tab:blue",
) -> list[Path]:
    """Generate one debug plot per voyage_id.

    Parameters
    ----------
    checkpoint_path : Path
        Path to a trained ``checkpoint_best.pt`` (with ``config.json`` next
        to it).
    voyage_store : Path
        A ``year=YYYY`` directory under a ``voyage_points_*`` store.
    voyage_ids : list[int]
        Which voyages to plot.
    out_dir : Path
        Where the PNGs land. Created if missing.
    horizons_min : int
        Decoder horizon override (the dataset cfg still wins if set).
    encoder_horizon_min : int
        Encoder horizon override (same caveat as above).
    titles : dict[int, str], optional
        Override per-voyage title. If absent, we synthesize one from
        voyage_id + MMSI + ADE@6h.
    extent : (lon_min, lon_max, lat_min, lat_max), optional
        Map extent in degrees. If ``None`` we auto-fit around the tracks.
    device : str
        Defaults to ``cuda``; pass ``cpu`` if running headless without a GPU.
    pred_color : str
        Single colour used for the predicted polyline.

    Returns
    -------
    list[Path]
        Paths of the PNG files actually written (skips voyages not found
        in the store).
    """
    checkpoint_path = Path(checkpoint_path)
    voyage_store = Path(voyage_store)
    out_dir = Path(out_dir)

    preds = _run_inference(
        checkpoint_path,
        voyage_store,
        voyage_ids=voyage_ids,
        encoder_horizon_min=encoder_horizon_min,
        decoder_horizon_min=horizons_min,
        device=device,
    )

    written: list[Path] = []
    titles = titles or {}
    for vid in voyage_ids:
        p = preds.get(int(vid))
        if p is None:
            print(f"[track_compare] voyage_id {vid} not in store; skipping.",
                  file=sys.stderr)
            continue
        out_path = out_dir / f"voyage_{vid}.png"
        _save_single_voyage_plot(
            p, out_path,
            title=titles.get(int(vid)),
            extent=extent,
            pred_color=pred_color,
        )
        written.append(out_path)
    return written


def compare_scenarios(
    scenarios: list[tuple[str, Path, Path]],
    voyage_ids: list[int],
    out_dir: Path,
    *,
    horizons_min: int = 360,
    encoder_horizon_min: int = 60,
    titles: Optional[dict[int, str]] = None,
    extent: Optional[tuple[float, float, float, float]] = None,
    device: str = "cuda",
) -> list[Path]:
    """Overlay multiple model/store scenarios on the same voyages.

    Parameters
    ----------
    scenarios : list of (label, checkpoint_path, voyage_store) tuples
        One entry per coloured prediction line. The truth is taken from
        the first scenario's store (all scenarios are assumed to cover the
        same voyage_ids).
    voyage_ids : list[int]
        Voyages to overlay.
    out_dir : Path
        Destination directory for the PNG(s).
    horizons_min, encoder_horizon_min, titles, extent, device
        Same as :func:`plot_voyage_tracks`.

    Returns
    -------
    list[Path]
        Written file paths.
    """
    out_dir = Path(out_dir)
    titles = titles or {}
    if not scenarios:
        raise ValueError("scenarios list must contain at least one entry")

    # Run every scenario's inference once over the requested voyages.
    scenario_preds: list[tuple[str, dict[int, _VoyagePrediction]]] = []
    for label, ckpt, store in scenarios:
        preds = _run_inference(
            Path(ckpt), Path(store),
            voyage_ids=voyage_ids,
            encoder_horizon_min=encoder_horizon_min,
            decoder_horizon_min=horizons_min,
            device=device,
        )
        scenario_preds.append((label, preds))

    written: list[Path] = []
    for vid in voyage_ids:
        # Drop voyages missing from any scenario — overlay only makes sense
        # if every scenario has a prediction.
        per_scenario = [(label, preds[int(vid)]) for label, preds in scenario_preds
                        if int(vid) in preds]
        if len(per_scenario) != len(scenarios):
            print(f"[track_compare] voyage_id {vid} missing from one or more "
                  f"scenarios; skipping.", file=sys.stderr)
            continue
        # Truth from scenario #1.
        truth = per_scenario[0][1]
        if vid in titles:
            title = titles[int(vid)]
        else:
            adestr = ", ".join(
                f"{label} ADE@6h={p.ade_at_6h_nm:.1f}"
                if p.ade_at_6h_nm is not None else f"{label}"
                for label, p in per_scenario
            )
            title = f"vid={vid}  mmsi={truth.mmsi}  {adestr}"
        out_path = out_dir / f"voyage_{vid}_overlay.png"
        _save_multi_scenario_plot(
            truth.true_lat, truth.true_lon,
            per_scenario,
            out_path,
            title=title,
            extent=extent,
        )
        written.append(out_path)
    return written


# ---------------------------------------------------------------------------
# Smoke test (no model required) — exercises the plotting path with a tiny
# synthetic voyage. Triggered by ``--smoke-test`` on the CLI.
# ---------------------------------------------------------------------------

def _smoke_test(out_dir: Path) -> Path:
    """Render one synthetic voyage to confirm the plotting path runs.

    Returns the path to the written PNG. Raises on failure.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 5 truth points heading roughly northeast from (75N, -45E).
    true_lat = np.array([75.0, 75.10, 75.20, 75.30, 75.40], dtype=np.float32)
    true_lon = np.array([-45.0, -44.6, -44.2, -43.8, -43.4], dtype=np.float32)
    # Predicted track drifts slightly south of truth.
    pred_lat = true_lat - 0.05
    pred_lon = true_lon + 0.05

    err = _haversine_nm_np(pred_lat, pred_lon, true_lat, true_lon)
    fake = _VoyagePrediction(
        voyage_id=999999999999999,
        mmsi=123456789,
        true_lat=true_lat,
        true_lon=true_lon,
        pred_lat=pred_lat,
        pred_lon=pred_lon,
        ade_nm=float(err.mean()),
        ade_at_6h_nm=float(err[-1]),
    )

    single_path = out_dir / "smoke_single.png"
    _save_single_voyage_plot(fake, single_path, title="smoke test (single)")

    overlay_path = out_dir / "smoke_overlay.png"
    fake_b = _VoyagePrediction(
        voyage_id=fake.voyage_id, mmsi=fake.mmsi,
        true_lat=true_lat, true_lon=true_lon,
        pred_lat=true_lat + 0.07, pred_lon=true_lon - 0.03,
        ade_nm=float(err.mean()), ade_at_6h_nm=float(err[-1]),
    )
    _save_multi_scenario_plot(
        true_lat, true_lon,
        [("scen-A", fake), ("scen-B", fake_b)],
        overlay_path,
        title="smoke test (overlay)",
    )

    return single_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_voyage_ids(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",") if x.strip()]


def _parse_scenario(raw: str) -> tuple[str, Path, Path]:
    """Parse a ``label=checkpoint::store`` triple for --scenario."""
    if "=" not in raw or "::" not in raw:
        raise argparse.ArgumentTypeError(
            f"--scenario expects 'label=checkpoint::store', got {raw!r}"
        )
    label, rest = raw.split("=", 1)
    ckpt, store = rest.split("::", 1)
    return label, Path(ckpt), Path(store)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Path to checkpoint_best.pt for single-model mode.")
    p.add_argument("--voyage-store", type=Path, default=None,
                   help="year=YYYY directory of a voyage_points_* store.")
    p.add_argument("--voyage-ids", type=_parse_voyage_ids, default=None,
                   help="Comma-separated voyage_id list.")
    p.add_argument("--out", type=Path, default=Path("tmp/debug_tracks"),
                   help="Output directory for PNGs.")
    p.add_argument("--encoder-horizon-min", type=int, default=60)
    p.add_argument("--horizons-min", type=int, default=360)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--scenario", action="append", type=_parse_scenario, default=None,
        help=("Repeat this flag to compare multiple scenarios. Each is "
              "'label=checkpoint_path::voyage_store_path'. When supplied, "
              "--checkpoint / --voyage-store are ignored."),
    )
    p.add_argument("--smoke-test", action="store_true",
                   help="Render a synthetic example with no model; useful for CI.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)

    if args.smoke_test:
        out = _smoke_test(args.out)
        print(f"[track_compare] smoke test OK -> {out}")
        return

    if args.scenario:
        if not args.voyage_ids:
            raise SystemExit("--voyage-ids is required with --scenario")
        written = compare_scenarios(
            args.scenario,
            voyage_ids=args.voyage_ids,
            out_dir=args.out,
            horizons_min=args.horizons_min,
            encoder_horizon_min=args.encoder_horizon_min,
            device=args.device,
        )
    else:
        if not (args.checkpoint and args.voyage_store and args.voyage_ids):
            raise SystemExit(
                "Need --checkpoint, --voyage-store and --voyage-ids "
                "(or --scenario), or --smoke-test."
            )
        written = plot_voyage_tracks(
            checkpoint_path=args.checkpoint,
            voyage_store=args.voyage_store,
            voyage_ids=args.voyage_ids,
            out_dir=args.out,
            horizons_min=args.horizons_min,
            encoder_horizon_min=args.encoder_horizon_min,
            device=args.device,
        )

    for p in written:
        print(f"[track_compare] wrote {p}")


if __name__ == "__main__":
    main()
