"""Figure 5 — Sea ice as physical context.

5 panels:
  a) NSIDC ice concentration map for 2019-09-15 (polar stereo)
  b) Monthly mean Arctic ice extent 2011-2021
  c) Test ADE per horizon: GRU baseline vs GRU+ice
  d) Same for Transformer (with split effect)
  e) Training loss curves overlaid (GRU vs GRU+ice; Trf vs Trf+ice)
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

RUNS = os.path.join(ROOT, "runs")


# Custom colormap: white → teal_light → teal_dark
ICE_CMAP = LinearSegmentedColormap.from_list(
    "ice_white_teal",
    ["#ffffff", COLORS["teal_light"], COLORS["teal_dark"], "#0b3633"],
    N=256,
)


def monthly_extent_timeseries():
    """Compute monthly Arctic ice extent (M km^2) from NSIDC daily files 2011-2021.

    Use one sample per month (15th) to keep this cheap.
    """
    months = []
    extents = []
    for year in range(2011, 2022):
        for m in range(1, 13):
            f = os.path.join(
                ROOT, "data", "sea_ice", "raw", f"seaice_NH_{year}{m:02d}15.nc"
            )
            if not os.path.exists(f):
                continue
            try:
                ds = xr.open_dataset(f)
                conc = ds["cdr_seaice_conc"].values.squeeze()
                # NSIDC 25 km grid: ~625 km² per cell. Count cells with conc > 0.15 (valid range 0-1)
                mask = (conc > 0.15) & (conc <= 1.0)
                ext_km2 = mask.sum() * 625.0  # million km^2
                months.append(np.datetime64(f"{year}-{m:02d}-15"))
                extents.append(ext_km2 / 1e6)
                ds.close()
            except Exception as e:
                print("skip", f, e)
                continue
    return np.array(months), np.array(extents)


def make_figure():
    setup_style()
    fig = plt.figure(figsize=(15.0, 9.0))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.55,
        wspace=0.40,
        left=0.05,
        right=0.97,
        top=0.88,
        bottom=0.08,
        height_ratios=[1.0, 1.0],
    )

    # ---------- a — NSIDC map ----------
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.NorthPolarStereo(central_longitude=0))
    ax_a.set_extent([-180, 180, 55, 90], ccrs.PlateCarree())

    theta = np.linspace(0, 2 * np.pi, 200)
    center, radius = [0.5, 0.5], 0.495
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax_a.set_boundary(circle, transform=ax_a.transAxes)

    f = os.path.join(ROOT, "data", "sea_ice", "raw", "seaice_NH_20190915.nc")
    ds = xr.open_dataset(f)
    conc = ds["cdr_seaice_conc"].values.squeeze()
    # Plot in native NSIDC PSN25 projection (use pcolormesh with x,y in m)
    nsidc_crs = ccrs.Stereographic(
        central_latitude=90,
        central_longitude=-45,
        true_scale_latitude=70,
        false_easting=0,
        false_northing=0,
    )
    x = ds["x"].values
    y = ds["y"].values
    conc_plot = np.where((conc >= 0) & (conc <= 1), conc, np.nan)
    pcm = ax_a.pcolormesh(
        x,
        y,
        conc_plot,
        cmap=ICE_CMAP,
        vmin=0,
        vmax=1,
        transform=nsidc_crs,
        shading="auto",
    )
    ax_a.add_feature(cfeature.LAND, facecolor=COLORS["cream"], edgecolor="none", zorder=2)
    ax_a.coastlines(resolution="110m", linewidth=0.5, color=COLORS["gray"], zorder=3)

    cbar = plt.colorbar(pcm, ax=ax_a, shrink=0.55, pad=0.04)
    cbar.set_label("Sea-ice concentration", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax_a.set_title("NSIDC G02202 v6 — 15 Sept 2019", loc="left", fontsize=10.5, fontweight="bold")
    panel_label(ax_a, "a", x=-0.02, y=1.02)
    ds.close()

    # ---------- b — monthly extent timeseries ----------
    ax_b = fig.add_subplot(gs[0, 1])
    print("Computing monthly extent (this can take ~1 min) …")
    months, extents = monthly_extent_timeseries()
    if len(extents) > 0:
        ax_b.plot(
            months,
            extents,
            color=COLORS["teal_dark"],
            lw=1.0,
            marker="o",
            markersize=2.5,
            markeredgewidth=0,
        )
        # Annual minima (September)
        sep_mask = np.array([np.datetime64(m, "M").astype(int) % 12 == 8 for m in months])
        if sep_mask.any():
            ax_b.scatter(
                months[sep_mask],
                extents[sep_mask],
                color=COLORS["red_warm"],
                s=30,
                zorder=5,
                edgecolor="black",
                linewidth=0.5,
                label="Sept extent",
            )
        # OLS trend on september
        if sep_mask.sum() > 2:
            xs = months[sep_mask].astype("datetime64[D]").astype(int)
            ys = extents[sep_mask]
            p = np.polyfit(xs, ys, 1)
            xx = np.linspace(xs.min(), xs.max(), 100)
            ax_b.plot(
                xx.astype("datetime64[D]"),
                np.polyval(p, xx),
                color=COLORS["red_warm"],
                lw=1.2,
                ls="--",
                label=f"Sept trend: {p[0]*365.25:.2f} M km²/yr",
            )
    ax_b.set_xlabel("Year")
    ax_b.set_ylabel("Arctic ice extent (M km²)")
    ax_b.set_title("Monthly mean ice extent (2011–2021)", loc="left")
    leg = ax_b.legend(loc="upper right", fontsize=7)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_b, "b")

    # ---------- c — GRU baseline vs +ice grouped bar ----------
    ax_c = fig.add_subplot(gs[0, 2])
    horizons = ["15 min", "1 h", "3 h", "6 h"]
    g_base = [6.1410, 7.4219, 12.8403, 23.8844]
    g_ice = [5.8123, 6.8814, 12.1720, 22.4176]
    x = np.arange(len(horizons))
    w = 0.36
    b1 = ax_c.bar(x - w / 2, g_base, w, color=COLORS["teal_dark"], edgecolor="black", linewidth=0.5, label="GRU baseline")
    b2 = ax_c.bar(x + w / 2, g_ice, w, color=COLORS["teal_light"], edgecolor="black", linewidth=0.5, label="GRU + ice")
    for b, v in zip(b1, g_base):
        ax_c.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    for b, vb, vi in zip(b2, g_base, g_ice):
        delta = vi - vb
        ax_c.text(
            b.get_x() + b.get_width() / 2,
            vi + 0.4,
            f"{vi:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
        )
        # Delta in small text below
        ax_c.text(
            b.get_x() + b.get_width() / 2,
            vi + 2.0,
            f"({delta:+.1f})",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=COLORS["red_warm"] if delta > 0 else COLORS["teal_dark"],
            fontweight="bold",
        )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(horizons)
    ax_c.set_ylim(0, max(g_base) * 1.30)
    ax_c.set_ylabel("Test ADE (NM)")
    ax_c.set_title("GRU: baseline vs +ice", loc="left")
    leg = ax_c.legend(loc="upper left", fontsize=7.5)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_c, "c")

    # ---------- d — Transformer +ice with split effect ----------
    ax_d = fig.add_subplot(gs[1, 0])
    t_base = [13.6579, 23.2468, 53.4910, 116.7351]
    t_ice = [12.0717, 18.9003, 112.9592, 368.3819]
    x = np.arange(len(horizons))
    b1 = ax_d.bar(x - w / 2, t_base, w, color=COLORS["navy"], edgecolor="black", linewidth=0.5, label="Trf baseline")
    # Colour +ice bars by whether they improved
    colors_ice = [COLORS["teal_dark"] if i < b else COLORS["red_warm"] for i, b in zip(t_ice, t_base)]
    b2 = ax_d.bar(x + w / 2, t_ice, w, color=colors_ice, edgecolor="black", linewidth=0.5, label="Trf + ice")
    for b, v in zip(b1, t_base):
        ax_d.text(b.get_x() + b.get_width() / 2, v + max(t_ice) * 0.012, f"{v:.0f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    for b, vb, vi in zip(b2, t_base, t_ice):
        delta = vi - vb
        ax_d.text(
            b.get_x() + b.get_width() / 2,
            vi + max(t_ice) * 0.012,
            f"{vi:.0f}",
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
        )
        ax_d.text(
            b.get_x() + b.get_width() / 2,
            vi + max(t_ice) * 0.06,
            f"({delta:+.0f})",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=COLORS["red_warm"] if delta > 0 else COLORS["teal_dark"],
            fontweight="bold",
        )
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(horizons)
    ax_d.set_ylim(0, max(t_ice) * 1.20)
    ax_d.set_ylabel("Test ADE (NM)")
    ax_d.set_title("Transformer: baseline vs +ice (split effect)", loc="left")
    leg = ax_d.legend(loc="upper left", fontsize=7.5)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_d, "d")
    ax_d.annotate(
        "short horizons improve;\nlong horizons get worse",
        xy=(2.5, t_ice[2]),
        xytext=(0.0, t_ice[2] * 1.45),
        fontsize=7.5,
        color=COLORS["red_warm"],
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["red_warm"], lw=0.6),
    )

    # ---------- e — training loss curves overlaid ----------
    ax_e = fig.add_subplot(gs[1, 1:])
    gru = pl.read_csv(os.path.join(RUNS, "gru_headline", "metrics_epoch.csv"))
    gru_ice = pl.read_csv(os.path.join(RUNS, "gru_ice_headline", "metrics_epoch.csv"))
    trf = pl.read_csv(os.path.join(RUNS, "transformer_headline", "metrics_epoch.csv"))
    trf_ice = pl.read_csv(os.path.join(RUNS, "transformer_ice_headline", "metrics_epoch.csv"))

    # Plot trajectory train loss (better-scaled than total loss)
    ax_e.plot(
        gru["epoch"].to_numpy(),
        gru["train_traj"].to_numpy(),
        color=COLORS["teal_dark"],
        lw=1.5,
        ls=":",
        label="GRU",
        marker="o",
        markersize=3,
    )
    ax_e.plot(
        gru_ice["epoch"].to_numpy(),
        gru_ice["train_traj"].to_numpy(),
        color=COLORS["teal_light"],
        lw=1.5,
        ls="-",
        label="GRU + ice",
        marker="o",
        markersize=3,
        markeredgecolor=COLORS["teal_dark"],
        markeredgewidth=0.5,
    )
    ax_e.plot(
        trf["epoch"].to_numpy(),
        trf["train_traj"].to_numpy(),
        color=COLORS["navy"],
        lw=1.5,
        ls=":",
        label="Transformer",
        marker="s",
        markersize=3,
    )
    ax_e.plot(
        trf_ice["epoch"].to_numpy(),
        trf_ice["train_traj"].to_numpy(),
        color=COLORS["purple"],
        lw=1.5,
        ls="-",
        label="Transformer + ice",
        marker="s",
        markersize=3,
    )
    ax_e.set_xlabel("Epoch")
    ax_e.set_ylabel("Train trajectory loss")
    ax_e.set_title("Training loss: baseline vs +ice (all four runs)", loc="left")
    leg = ax_e.legend(loc="upper right", fontsize=7.5, ncol=2)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_e, "e")

    fig.suptitle(
        "Figure 5 — Sea ice as physical context: −6% ADE on GRU; mixed on Transformer",
        fontsize=13.5,
        fontweight="bold",
        x=0.05,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.05,
        0.925,
        "NSIDC G02202 v6, 25 km daily, 2011–2021   ·   416 M voyage points joined to ice concentration",
        fontsize=10,
        color=COLORS["gray"],
        ha="left",
    )

    return fig


def main():
    fig = make_figure()
    out_dir = os.path.join(ROOT, "reports", "figures")
    png, pdf = save_fig(fig, "fig5_sea_ice", out_dir=out_dir)
    plt.close(fig)
    print(f"Saved {png}")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()
