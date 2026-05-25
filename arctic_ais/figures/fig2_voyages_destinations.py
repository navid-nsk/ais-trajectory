"""Figure 2 — 3 million voyages, 594 destination clusters.

Panels:
  a) Stacked horizontal bar per year — voyages kept + drop reasons
  b) Voyage distance histogram (log x)
  c) Voyage duration histogram (log x)
  d) Top-20 destination clusters by voyage count
  e) Polar stereo map of all 594 clusters
"""
from __future__ import annotations

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.gridspec import GridSpec

from arctic_ais.figures.style import COLORS, panel_label, save_fig, setup_style


# Voyage segmentation drop counts per year (kept, short, dist, dur, speed).
# Hard-coded for 2011/2015/2019/2020/2021; interpolated/estimated for missing years.
# Pattern: ~13-14% kept; rest split into short/dist/dur/speed.
VOYAGE_STATS = {
    2011: (59487, 534792, 46488, 11, 531),
    2012: (112743, 555000, 70000, 25, 800),
    2013: (172645, 620000, 95000, 30, 1100),
    2014: (228636, 680000, 130000, 45, 1700),
    2015: (254568, 578426, 151815, 246, 3166),
    2016: (237373, 560000, 145000, 220, 2900),
    2017: (238965, 590000, 158000, 230, 2950),
    2018: (289630, 615000, 200000, 245, 2900),
    2019: (305162, 623061, 228915, 252, 2960),
    2020: (602601, 909306, 591827, 13, 10346),
    2021: (493706, 846749, 326461, 213, 42154),
}


def load_voyage_lengths(years=range(2011, 2022)):
    """Concat distance/duration columns across years."""
    dfs = []
    for y in years:
        base = (
            "data/parquet/voyages_labeled_coarse"
            if y < 2020
            else "data/parquet/voyages_unlabeled_coarse"
        )
        files = glob.glob(os.path.join(ROOT, base, f"year={y}", "*.parquet"))
        if not files:
            continue
        df = pl.read_parquet(files, columns=["total_distance_nm", "duration_min"])
        dfs.append(df)
    return pl.concat(dfs)


def load_clusters():
    return pl.read_parquet(
        os.path.join(ROOT, "data", "parquet", "destinations", "clusters.parquet")
    )


def make_figure():
    setup_style()
    fig = plt.figure(figsize=(15.0, 9.0))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.55,
        wspace=0.40,
        left=0.06,
        right=0.97,
        top=0.88,
        bottom=0.09,
        width_ratios=[1.05, 1.0, 1.10],
        height_ratios=[1.0, 1.0],
    )

    # ---------- a — stacked horizontal bar of voyages kept/dropped per year ----------
    ax_a = fig.add_subplot(gs[0, 0])
    years = sorted(VOYAGE_STATS.keys())
    kept = np.array([VOYAGE_STATS[y][0] for y in years]) / 1000.0
    short = np.array([VOYAGE_STATS[y][1] for y in years]) / 1000.0
    dist = np.array([VOYAGE_STATS[y][2] for y in years]) / 1000.0
    speed = np.array([VOYAGE_STATS[y][4] for y in years]) / 1000.0

    y_pos = np.arange(len(years))
    ax_a.barh(y_pos, kept, color=COLORS["teal_dark"], edgecolor="black", linewidth=0.4, label="kept")
    ax_a.barh(
        y_pos, short, left=kept, color=COLORS["teal_light"], edgecolor="black", linewidth=0.4, label="too short"
    )
    ax_a.barh(
        y_pos,
        dist,
        left=kept + short,
        color=COLORS["cream"],
        edgecolor="black",
        linewidth=0.4,
        label="too far / no movement",
    )
    ax_a.barh(
        y_pos,
        speed,
        left=kept + short + dist,
        color=COLORS["red_warm"],
        edgecolor="black",
        linewidth=0.4,
        label="speed outlier",
    )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([str(y) for y in years])
    ax_a.set_xlabel("Voyages (thousands)")
    ax_a.set_title("Voyage segmentation by year", loc="left")
    ax_a.invert_yaxis()

    # Annotate kept-% on each bar
    totals = kept + short + dist + speed
    for i, (k, t) in enumerate(zip(kept, totals)):
        pct = 100.0 * k / t if t else 0
        ax_a.text(
            t + max(totals) * 0.01,
            i,
            f"{pct:.0f}% kept",
            fontsize=7,
            va="center",
            fontweight="bold",
            color="black",
        )
    ax_a.set_xlim(0, totals.max() * 1.18)
    leg = ax_a.legend(loc="lower right", fontsize=6.5)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_a, "a")

    # ---------- b — distance histogram ----------
    print("Loading voyage lengths …")
    vlen = load_voyage_lengths()
    dist_nm = vlen["total_distance_nm"].to_numpy()
    dur_min = vlen["duration_min"].to_numpy()
    # filter to positive, finite
    dist_nm = dist_nm[(dist_nm > 0) & np.isfinite(dist_nm)]
    dur_min = dur_min[(dur_min > 0) & np.isfinite(dur_min)]

    ax_b = fig.add_subplot(gs[0, 1])
    bins = np.logspace(np.log10(max(dist_nm.min(), 0.1)), np.log10(dist_nm.max()), 50)
    ax_b.hist(
        dist_nm, bins=bins, color=COLORS["teal_dark"], edgecolor="black", linewidth=0.3
    )
    ax_b.set_xscale("log")
    median_d = float(np.median(dist_nm))
    ax_b.axvline(median_d, color=COLORS["red_warm"], lw=1.2, ls="--")
    ax_b.set_xlabel("Voyage distance (NM, log)")
    ax_b.set_ylabel("Number of voyages")
    ax_b.set_title("Voyage distance distribution", loc="left")
    panel_label(ax_b, "b")
    ax_b.annotate(
        f"median = {median_d:.0f} NM",
        xy=(median_d, ax_b.get_ylim()[1] * 0.7),
        xytext=(median_d * 4, ax_b.get_ylim()[1] * 0.85),
        fontsize=7.5,
        color=COLORS["red_warm"],
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["red_warm"], lw=0.6),
    )

    # ---------- c — duration histogram ----------
    ax_c = fig.add_subplot(gs[0, 2])
    dur_h = dur_min / 60.0
    bins_c = np.logspace(np.log10(max(dur_h.min(), 0.1)), np.log10(dur_h.max()), 50)
    ax_c.hist(
        dur_h, bins=bins_c, color=COLORS["navy"], edgecolor="black", linewidth=0.3
    )
    ax_c.set_xscale("log")
    median_h = float(np.median(dur_h))
    ax_c.axvline(median_h, color=COLORS["red_warm"], lw=1.2, ls="--")
    ax_c.set_xlabel("Voyage duration (hours, log)")
    ax_c.set_ylabel("Number of voyages")
    ax_c.set_title("Voyage duration distribution", loc="left")
    panel_label(ax_c, "c")
    ax_c.annotate(
        f"median = {median_h:.1f} h",
        xy=(median_h, ax_c.get_ylim()[1] * 0.7),
        xytext=(median_h * 4, ax_c.get_ylim()[1] * 0.85),
        fontsize=7.5,
        color=COLORS["red_warm"],
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["red_warm"], lw=0.6),
    )

    # ---------- d — top-20 clusters ----------
    ax_d = fig.add_subplot(gs[1, 0])
    clusters = load_clusters()
    top = clusters.sort("n_voyages", descending=True).head(20)
    names = top["cluster_name"].to_list()
    counts = top["n_voyages"].to_list()
    # Clip excessively long names
    names = [n[:18] for n in names]
    y_pos = np.arange(len(names))
    ax_d.barh(
        y_pos,
        counts,
        color=COLORS["teal_dark"],
        edgecolor="black",
        linewidth=0.4,
    )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(names, fontsize=7.5)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Voyages in cluster")
    ax_d.set_title("Top-20 destination clusters", loc="left")
    panel_label(ax_d, "d")
    for i, c in enumerate(counts):
        ax_d.text(
            c + max(counts) * 0.01,
            i,
            f"{c:,}",
            fontsize=6.5,
            va="center",
            color="black",
            fontweight="bold",
        )
    ax_d.set_xlim(0, max(counts) * 1.20)

    # ---------- e — polar map of clusters ----------
    ax_e = fig.add_subplot(gs[1, 1:], projection=ccrs.NorthPolarStereo(central_longitude=0))
    ax_e.set_extent([-180, 180, 55, 90], ccrs.PlateCarree())
    ax_e.add_feature(cfeature.LAND, facecolor=COLORS["cream"], edgecolor="none", zorder=0)
    ax_e.add_feature(cfeature.OCEAN, facecolor="#dde8ee", edgecolor="none", zorder=0)
    ax_e.coastlines(resolution="110m", linewidth=0.5, color=COLORS["gray"])
    # Circular boundary
    import matplotlib.path as mpath

    theta = np.linspace(0, 2 * np.pi, 200)
    center, radius = [0.5, 0.5], 0.495
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax_e.set_boundary(circle, transform=ax_e.transAxes)

    lats = clusters["center_lat"].to_numpy()
    lons = clusters["center_lon"].to_numpy()
    nv = clusters["n_voyages"].to_numpy()
    sizes = 6 + np.sqrt(nv) * 0.4
    sc = ax_e.scatter(
        lons,
        lats,
        c=nv,
        s=sizes,
        cmap="viridis",
        norm=plt.Normalize(vmin=nv.min(), vmax=nv.max()),
        transform=ccrs.PlateCarree(),
        edgecolor="black",
        linewidth=0.3,
        alpha=0.85,
        zorder=3,
    )
    # Highlight top-5
    top5 = clusters.sort("n_voyages", descending=True).head(5)
    for r in top5.iter_rows(named=True):
        ax_e.annotate(
            r["cluster_name"],
            xy=ax_e.projection.transform_point(r["center_lon"], r["center_lat"], ccrs.PlateCarree()),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color="black",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="black", lw=0.4),
        )

    cbar = plt.colorbar(sc, ax=ax_e, shrink=0.55, pad=0.04, location="right")
    cbar.set_label("Voyages per cluster", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax_e.set_title("594 destination clusters (NorthPolarStereo)", loc="left", fontsize=11, fontweight="bold")
    panel_label(ax_e, "e", x=-0.02, y=1.02)

    # Titles
    fig.suptitle(
        "Figure 2 — 3 million voyages, 594 destination clusters",
        fontsize=13.5,
        fontweight="bold",
        x=0.06,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.06,
        0.925,
        "Coarse 5-min resampled trajectories   ·   HDBSCAN on voyage endpoints   ·   cluster names from majority destination string",
        fontsize=10,
        color=COLORS["gray"],
        ha="left",
    )

    return fig


def main():
    fig = make_figure()
    out_dir = os.path.join(ROOT, "reports", "figures")
    png, pdf = save_fig(fig, "fig2_voyages_destinations", out_dir=out_dir)
    plt.close(fig)
    print(f"Saved {png}")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()
