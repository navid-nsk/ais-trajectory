"""Figure 6 — Climate what-if: SSP5-8.5 2030 and 2050 substitution.

6 panels:
  a, b, c: ice concentration maps — 2019 NSIDC vs 2030 vs 2050 (September)
  d: histogram of mean route divergence per voyage (5000) — 2030 vs 2050
  e: top-20 most-affected voyages for SSP5-8.5 2050 (horizontal bar)
  f: polar map with example voyage tracks (ground truth)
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
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

from arctic_ais.figures.style import COLORS, panel_label, save_fig, setup_style


ICE_CMAP = LinearSegmentedColormap.from_list(
    "ice_white_teal",
    ["#ffffff", COLORS["teal_light"], COLORS["teal_dark"], "#0b3633"],
    N=256,
)


def make_polar_map(ax):
    ax.set_extent([-180, 180, 55, 90], ccrs.PlateCarree())
    theta = np.linspace(0, 2 * np.pi, 200)
    center, radius = [0.5, 0.5], 0.495
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)


def plot_ice_map(ax, x, y, conc, source_crs, title, vmax=1.0):
    pcm = ax.pcolormesh(
        x,
        y,
        conc,
        cmap=ICE_CMAP,
        vmin=0,
        vmax=vmax,
        transform=source_crs,
        shading="auto",
    )
    ax.add_feature(cfeature.LAND, facecolor=COLORS["cream"], edgecolor="none", zorder=2)
    ax.coastlines(resolution="110m", linewidth=0.5, color=COLORS["gray"], zorder=3)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
    return pcm


def make_figure():
    setup_style()
    fig = plt.figure(figsize=(15.0, 9.0))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.45,
        wspace=0.32,
        left=0.04,
        right=0.97,
        top=0.86,
        bottom=0.08,
        height_ratios=[1.0, 1.10],
    )

    # NSIDC native PSN25 projection
    nsidc_crs = ccrs.Stereographic(
        central_latitude=90,
        central_longitude=-45,
        true_scale_latitude=70,
    )

    # ---------- a: 2019 NSIDC ----------
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.NorthPolarStereo(central_longitude=0))
    make_polar_map(ax_a)
    ds = xr.open_dataset(
        os.path.join(ROOT, "data", "sea_ice", "raw", "seaice_NH_20190915.nc")
    )
    conc = ds["cdr_seaice_conc"].values.squeeze()
    conc = np.where((conc >= 0) & (conc <= 1), conc, np.nan)
    x = ds["x"].values
    y = ds["y"].values
    pcm_a = plot_ice_map(ax_a, x, y, conc, nsidc_crs, "2019 NSIDC (observed)")
    ds.close()
    panel_label(ax_a, "a", x=-0.02, y=1.02)

    # ---------- b: 2030 CMIP6 SSP5-8.5 ----------
    ax_b = fig.add_subplot(gs[0, 1], projection=ccrs.NorthPolarStereo(central_longitude=0))
    make_polar_map(ax_b)
    ds = xr.open_dataset(
        os.path.join(
            ROOT,
            "data",
            "climate",
            "cmip6_regridded",
            "siconc_MPI-ESM1-2-HR_ssp585_r1i1p1f1_2030_nsidc.nc",
        )
    )
    arr30 = ds["siconc"].isel(time=8).values  # September
    pcm_b = plot_ice_map(
        ax_b, x, y, arr30, nsidc_crs, "2030 CMIP6 SSP5-8.5"
    )
    ds.close()
    panel_label(ax_b, "b", x=-0.02, y=1.02)

    # ---------- c: 2050 CMIP6 SSP5-8.5 ----------
    ax_c = fig.add_subplot(gs[0, 2], projection=ccrs.NorthPolarStereo(central_longitude=0))
    make_polar_map(ax_c)
    ds = xr.open_dataset(
        os.path.join(
            ROOT,
            "data",
            "climate",
            "cmip6_regridded",
            "siconc_MPI-ESM1-2-HR_ssp585_r1i1p1f1_2050_nsidc.nc",
        )
    )
    arr50 = ds["siconc"].isel(time=8).values
    pcm_c = plot_ice_map(
        ax_c, x, y, arr50, nsidc_crs, "2050 CMIP6 SSP5-8.5"
    )
    ds.close()
    panel_label(ax_c, "c", x=-0.02, y=1.02)

    # Shared colorbar below row 1
    cax = fig.add_axes([0.32, 0.50, 0.36, 0.014])
    cb = plt.colorbar(pcm_a, cax=cax, orientation="horizontal")
    cb.set_label("Sea-ice concentration (September)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # ---------- d: histograms of mean route divergence ----------
    ax_d = fig.add_subplot(gs[1, 0])
    df30 = pl.read_parquet(
        os.path.join(ROOT, "reports", "climate_whatif_2030", "per_voyage_results.parquet")
    )
    df50 = pl.read_parquet(
        os.path.join(ROOT, "reports", "climate_whatif_2050", "per_voyage_results.parquet")
    )
    d30 = df30["route_divergence_mean_nm"].to_numpy()
    d50 = df50["route_divergence_mean_nm"].to_numpy()
    # drop zeros from histogram domain (most voyages don't change)
    d30nz = d30[d30 > 0.01]
    d50nz = d50[d50 > 0.01]
    bins = np.logspace(np.log10(0.05), np.log10(max(d30nz.max(), d50nz.max())), 32)
    ax_d.hist(
        d30nz,
        bins=bins,
        color=COLORS["teal_light"],
        edgecolor="black",
        linewidth=0.4,
        alpha=0.85,
        label=f"2030 (n={len(d30nz)} non-zero)",
    )
    ax_d.hist(
        d50nz,
        bins=bins,
        color=COLORS["red_warm"],
        edgecolor="black",
        linewidth=0.4,
        alpha=0.75,
        label=f"2050 (n={len(d50nz)} non-zero)",
    )
    ax_d.axvline(float(np.mean(d30)), ls="--", color=COLORS["teal_dark"], lw=1.2)
    ax_d.axvline(float(np.mean(d50)), ls="--", color=COLORS["red_warm"], lw=1.2)
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlabel("Mean route divergence (NM, log)")
    ax_d.set_ylabel("Voyages (log)")
    ax_d.set_title("Route divergence per voyage (5,000 test voyages)", loc="left")
    leg = ax_d.legend(loc="upper right", fontsize=7.5)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_d, "d")
    ax_d.annotate(
        f"mean 2030 = {np.mean(d30):.2f} NM\nmean 2050 = {np.mean(d50):.2f} NM",
        xy=(0.6, ax_d.get_ylim()[1] * 0.25),
        xytext=(0.10, ax_d.get_ylim()[1] * 0.005),
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=0.5),
    )

    # ---------- e: top-20 most-affected voyages 2050 ----------
    ax_e = fig.add_subplot(gs[1, 1])
    top = df50.sort("route_divergence_mean_nm", descending=True).head(20)
    labels = []
    for r in top.iter_rows(named=True):
        dest = r["declared_destination"] or "—"
        labels.append(f"{dest[:14]} ({str(r['voyage_id'])[-5:]})")
    vals = top["route_divergence_mean_nm"].to_list()
    y_pos = np.arange(len(labels))
    bars = ax_e.barh(
        y_pos,
        vals,
        color=COLORS["red_warm"],
        edgecolor="black",
        linewidth=0.4,
    )
    ax_e.set_yticks(y_pos)
    ax_e.set_yticklabels(labels, fontsize=7)
    ax_e.invert_yaxis()
    ax_e.set_xlabel("Mean route divergence (NM)")
    ax_e.set_title("Top-20 most-affected voyages (SSP5-8.5 2050)", loc="left")
    for i, v in enumerate(vals):
        ax_e.text(
            v + max(vals) * 0.01,
            i,
            f"{v:.0f}",
            fontsize=6.5,
            va="center",
            color="black",
            fontweight="bold",
        )
    ax_e.set_xlim(0, max(vals) * 1.18)
    panel_label(ax_e, "e")

    # ---------- f: example voyage tracks on polar map ----------
    ax_f = fig.add_subplot(gs[1, 2], projection=ccrs.NorthPolarStereo(central_longitude=0))
    make_polar_map(ax_f)
    ax_f.add_feature(cfeature.LAND, facecolor=COLORS["cream"], edgecolor="none", zorder=0)
    ax_f.add_feature(cfeature.OCEAN, facecolor="#dde8ee", edgecolor="none", zorder=0)
    ax_f.coastlines(resolution="110m", linewidth=0.5, color=COLORS["gray"], zorder=2)

    # Try to load the actual tracks for top-4 affected voyages from voyage_points
    target_ids = [
        257037140000009,  # AMSTERDAM, 161 NM
        244675000000048,  # DORDRECHT, 140 NM
        244675000000011,  # ARCHANGELSK, 114 NM
        229611000000011,  # AMSTERDAM, 55 NM
    ]
    track_files = glob.glob(
        os.path.join(ROOT, "data", "parquet", "voyage_points_labeled_coarse", "year=2019", "*.parquet")
    )

    track_colors = [COLORS["red_warm"], COLORS["navy"], COLORS["purple"], COLORS["teal_dark"]]

    if track_files:
        pdf = pl.read_parquet(
            track_files,
            columns=["voyage_id", "lat", "lon", "ts"],
        ).filter(pl.col("voyage_id").is_in(target_ids))

        for i, vid in enumerate(target_ids):
            sub = (
                pdf.filter(pl.col("voyage_id") == vid).sort("ts").select("lat", "lon")
            )
            if sub.shape[0] < 5:
                continue
            lats = sub["lat"].to_numpy()
            lons = sub["lon"].to_numpy()
            ax_f.plot(
                lons,
                lats,
                color=track_colors[i],
                lw=1.6,
                transform=ccrs.PlateCarree(),
                zorder=4,
                alpha=0.95,
            )
            # Start marker (open circle)
            ax_f.scatter(
                [lons[0]],
                [lats[0]],
                marker="o",
                facecolor="white",
                edgecolor=track_colors[i],
                s=35,
                lw=1.0,
                transform=ccrs.PlateCarree(),
                zorder=5,
            )
            # End marker (filled triangle)
            ax_f.scatter(
                [lons[-1]],
                [lats[-1]],
                marker="^",
                color=track_colors[i],
                edgecolor="black",
                lw=0.5,
                s=55,
                transform=ccrs.PlateCarree(),
                zorder=5,
            )

        from matplotlib.lines import Line2D

        # Build labels from the top dataframe
        destmap = {r["voyage_id"]: r["declared_destination"] for r in top.iter_rows(named=True)}
        divmap = {r["voyage_id"]: r["route_divergence_mean_nm"] for r in top.iter_rows(named=True)}
        handles = []
        for i, vid in enumerate(target_ids):
            dest = destmap.get(vid, "—")
            div = divmap.get(vid, 0.0)
            handles.append(
                Line2D([0], [0], color=track_colors[i], lw=2.0, label=f"{dest} (div {div:.0f} NM)")
            )
        leg = ax_f.legend(
            handles=handles,
            loc="lower left",
            fontsize=7,
            framealpha=0.95,
            bbox_to_anchor=(-0.10, -0.04),
        )
        leg.get_frame().set_linewidth(0.6)

    ax_f.set_title("Top-4 affected voyages (GT tracks)", loc="left", fontsize=10.5, fontweight="bold")
    panel_label(ax_f, "f", x=-0.02, y=1.02)

    # Titles
    fig.suptitle(
        "Figure 6 — Climate what-if: SSP5-8.5 2030 and 2050 substitution",
        fontsize=13.5,
        fontweight="bold",
        x=0.04,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.04,
        0.925,
        "MPI-ESM1-2-HR siconc regridded to NSIDC PSN25   ·   5,000 test voyages re-inferred with projected ice",
        fontsize=10,
        color=COLORS["gray"],
        ha="left",
    )

    return fig


def main():
    fig = make_figure()
    out_dir = os.path.join(ROOT, "reports", "figures")
    png, pdf = save_fig(fig, "fig6_climate_whatif", out_dir=out_dir)
    plt.close(fig)
    print(f"Saved {png}")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()
