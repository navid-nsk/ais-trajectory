"""Build the Phase 7e.2 validation outputs.

Reads ``data/parquet/voyage_classifications/year=YYYY.parquet`` for the
labeled years and writes:

* ``reports/voyage_classification_summary.md`` — per-year counts table.
* ``reports/voyage_classification_map.png``    — polar-stereographic map
  of 2019 voyages, recolored by classification.

The voyage point geometry is sub-sampled (every Kth point per voyage) so the
PNG renders in a reasonable amount of time; the lines remain visually
faithful at 300 dpi.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import cartopy.crs as ccrs
import cartopy.feature as cfeature

from arctic_ais.figures.style import COLORS, setup_style
from arctic_ais.paths import PARQUET_DIR, REPORTS_DIR


CLASS_DIR = PARQUET_DIR / "voyage_classifications"
YEARS = list(range(2011, 2020))
SUMMARY_MD = REPORTS_DIR / "voyage_classification_summary.md"
MAP_PNG = REPORTS_DIR / "voyage_classification_map.png"


def load_counts() -> pl.DataFrame:
    rows = []
    for year in YEARS:
        path = CLASS_DIR / f"year={year}.parquet"
        if not path.exists():
            continue
        df = pl.read_parquet(path)
        rows.append({
            "year": year,
            "total": df.height,
            "arctic": int(df["is_arctic_transit"].sum()),
            "ca": int(df["is_canadian_arctic"].sum()),
            "nwp": int(df["is_northwest_passage"].sum()),
            "nsr": int(df["is_northern_sea_route"].sum()),
        })
    return pl.DataFrame(rows)


def write_summary(counts: pl.DataFrame) -> None:
    lines = [
        "# Voyage classification summary",
        "",
        "Per-year counts of voyages flagged by the four geographic filters in ",
        "`arctic_ais.eval.arctic_transit`. A voyage may appear in multiple ",
        "columns (e.g. a NW Passage transit is also Canadian Arctic and ",
        "Arctic-transit).",
        "",
        "| Year | Total voyages | Arctic transit | Canadian Arctic | NW Passage | NSR |",
        "|------|---------------|----------------|-----------------|------------|-----|",
    ]
    for r in counts.iter_rows(named=True):
        lines.append(
            f"| {r['year']} | {r['total']:,} | {r['arctic']:,} | "
            f"{r['ca']:,} | {r['nwp']:,} | {r['nsr']:,} |"
        )
    lines.append("")
    lines.append("Region definitions (all bounding boxes inclusive):")
    lines.append("")
    lines.append("* **Arctic transit** — voyage crosses 75 N.")
    lines.append("* **Canadian Arctic** — any point in lat [60, 83] N AND lon [-141, -50].")
    lines.append("* **NW Passage** — voyage transits the Canadian Arctic box: the")
    lines.append("  first and last points fall on opposite longitude-sides of the box.")
    lines.append("* **NSR** — any point in lat [70, 80] N AND lon [30, 180] E.")
    lines.append("")
    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {SUMMARY_MD}")


# ---------------------------------------------------------------------------
# Polar map (2019)
# ---------------------------------------------------------------------------

def _subsample(points: pl.DataFrame, every: int) -> pl.DataFrame:
    """Keep every k-th point per voyage_id (chronologically)."""
    return (
        points.sort(["voyage_id", "ts"])
        .with_columns(
            pl.int_range(pl.len()).over("voyage_id").alias("_idx_in_voy")
        )
        .filter((pl.col("_idx_in_voy") % every) == 0)
        .drop("_idx_in_voy")
    )


def _segments_for(class_df: pl.DataFrame, points: pl.DataFrame, flag: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (lons, lats) arrays with NaN gaps between voyages for one class.

    NaN gaps are inserted (a) between voyages and (b) where consecutive
    points jump across the dateline (|d lon| > 180 deg), so matplotlib
    doesn't draw the long horizontal connector around the world.
    """
    ids = class_df.filter(pl.col(flag)).select("voyage_id")
    sel = points.join(ids, on="voyage_id", how="inner").sort(["voyage_id", "ts"])
    if sel.height == 0:
        return np.array([]), np.array([])
    vid = sel["voyage_id"].to_numpy()
    lat = sel["lat"].to_numpy().astype(float)
    lon = sel["lon"].to_numpy().astype(float)
    # Identify positions to insert NaN: voyage change OR dateline jump.
    voy_break = vid[1:] != vid[:-1]
    dateline = np.abs(lon[1:] - lon[:-1]) > 180.0
    breaks = np.where(voy_break | dateline)[0] + 1
    if len(breaks) == 0:
        return lon, lat
    lat = np.insert(lat, breaks, np.nan)
    lon = np.insert(lon, breaks, np.nan)
    return lon, lat


def draw_map() -> None:
    setup_style()

    class_2019 = pl.read_parquet(CLASS_DIR / "year=2019.parquet")
    pts = pl.scan_parquet(
        str(PARQUET_DIR / "voyage_points_labeled_coarse" / "year=2019" / "*.parquet")
    ).select("voyage_id", "ts", "lat", "lon").collect()
    print(f"[map] read {pts.height:,} points / {class_2019.height:,} voyages (2019)")

    # Subsample every 10th point to keep PNG generation tractable
    pts = _subsample(pts, every=10)
    print(f"[map] after 1-in-10 subsample: {pts.height:,} points")

    fig = plt.figure(figsize=(8.5, 8.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo(central_longitude=0))
    ax.set_extent([-180, 180, 55, 90], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor=COLORS["cream"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#dde8ee", edgecolor="none", zorder=0)
    ax.coastlines(resolution="110m", linewidth=0.5, color=COLORS["gray"])

    # Circular boundary
    theta = np.linspace(0, 2 * np.pi, 200)
    center, radius = [0.5, 0.5], 0.495
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

    # ---- 1. all 2019 voyages, faint grey backdrop ----
    lon, lat = _segments_for(class_2019, pts, "is_arctic_transit")  # placeholder
    # We want ALL voyages. Use a dummy column.
    pts_all = pts.with_columns(pl.lit(True).alias("_all"))
    lon, lat = _segments_for(
        class_2019.with_columns(pl.lit(True).alias("_all")),
        pts_all,
        "_all",
    )
    if len(lon):
        ax.plot(
            lon, lat,
            transform=ccrs.PlateCarree(),
            color="#bdbdbd", linewidth=0.18, alpha=0.45, zorder=1,
        )

    # ---- 2. Arctic transit (teal) ----
    lon, lat = _segments_for(class_2019, pts, "is_arctic_transit")
    if len(lon):
        ax.plot(
            lon, lat,
            transform=ccrs.PlateCarree(),
            color=COLORS["teal_dark"], linewidth=0.35, alpha=0.75, zorder=2,
            label="Arctic transit (>=75 N)",
        )

    # ---- 3. Canadian Arctic (cyan/blue navy) ----
    lon, lat = _segments_for(class_2019, pts, "is_canadian_arctic")
    if len(lon):
        ax.plot(
            lon, lat,
            transform=ccrs.PlateCarree(),
            color=COLORS["navy"], linewidth=0.35, alpha=0.7, zorder=3,
            label="Canadian Arctic",
        )

    # ---- 4. NW Passage (red, drawn on top) ----
    lon, lat = _segments_for(class_2019, pts, "is_northwest_passage")
    if len(lon):
        ax.plot(
            lon, lat,
            transform=ccrs.PlateCarree(),
            color=COLORS["red_warm"], linewidth=0.45, alpha=0.55, zorder=4,
            label="NW Passage transit",
        )

    # Region boxes for context
    # Canadian Arctic
    _draw_box(ax, lat_lo=60, lat_hi=83, lon_lo=-141, lon_hi=-50,
              color=COLORS["navy"], ls="--", lw=0.7)
    # NSR
    _draw_box(ax, lat_lo=70, lat_hi=80, lon_lo=30, lon_hi=180,
              color=COLORS["teal_dark"], ls=":", lw=0.7)
    # 75N parallel
    lons = np.linspace(-180, 180, 361)
    ax.plot(lons, np.full_like(lons, 75.0), transform=ccrs.PlateCarree(),
            color="black", linewidth=0.4, linestyle="-.")

    # Counts for the title
    n_total = class_2019.height
    n_arc = int(class_2019["is_arctic_transit"].sum())
    n_ca = int(class_2019["is_canadian_arctic"].sum())
    n_nwp = int(class_2019["is_northwest_passage"].sum())
    n_nsr = int(class_2019["is_northern_sea_route"].sum())

    ax.set_title(
        f"2019 voyages by region — total {n_total:,}\n"
        f"Arctic-transit {n_arc:,}  Canadian Arctic {n_ca:,}  "
        f"NW Passage {n_nwp:,}  NSR {n_nsr:,}",
        loc="left", fontsize=10, fontweight="bold",
    )
    leg = ax.legend(loc="lower left", fontsize=8)
    leg.set_zorder(10)

    MAP_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(MAP_PNG, dpi=300, bbox_inches="tight")
    print(f"[report] wrote {MAP_PNG}")
    plt.close(fig)


def _draw_box(ax, lat_lo, lat_hi, lon_lo, lon_hi, color, ls, lw):
    # Densify the box edges so they curve properly in polar stereo.
    n = 60
    lons_bottom = np.linspace(lon_lo, lon_hi, n)
    lons_top = np.linspace(lon_hi, lon_lo, n)
    lats_left = np.linspace(lat_hi, lat_lo, n)
    lats_right = np.linspace(lat_lo, lat_hi, n)
    lons = np.concatenate([lons_bottom, np.full(n, lon_hi), lons_top, np.full(n, lon_lo)])
    lats = np.concatenate([np.full(n, lat_lo), lats_right, np.full(n, lat_hi), lats_left])
    ax.plot(lons, lats, transform=ccrs.PlateCarree(),
            color=color, linestyle=ls, linewidth=lw, zorder=5)


if __name__ == "__main__":
    counts = load_counts()
    write_summary(counts)
    draw_map()
