"""QC figure for the CMIP6 bias correction pipeline.

Four panels showing the September snapshot for the requested projection
year (defaults to 2030 SSP5-8.5 with the MPI-ESM1-2-HR / r1i1p1f1 run):

    a) Raw CMIP6 ice map (regridded, before correction)
    b) NSIDC 2011-2020 September climatology (observed reference)
    c) Delta-method corrected projection (September of the projection year)
    d) Delta map (per-pixel correction applied = NSIDC - CMIP6_hist)

All four panels share the same colour scale ([0, 1]) so the visual
comparison stays meaningful. Panel d uses a diverging palette centred on
zero, range [-1, 1].

CLI
---

::

    python -m arctic_ais.figures.bias_correction_qc \\
        --year 2030 \\
        --month 9 \\
        --out reports/bias_correction_qc.png

The script reads the cached climatologies from
``data/climate/bc_cache/`` and the raw regridded projection from
``data/climate/cmip6_regridded/``. It runs the delta correction in
memory rather than relying on a pre-saved file (so the figure stays
correct even if the saved daily npz uses a different reference window).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

from arctic_ais.figures.style import COLORS, panel_label, save_fig, setup_style

PROJECT_ROOT = Path(r"D:\post_doc\arctic_ships")


ICE_CMAP = LinearSegmentedColormap.from_list(
    "ice_white_teal",
    ["#ffffff", COLORS["teal_light"], COLORS["teal_dark"], "#0b3633"],
    N=256,
)
DELTA_CMAP = LinearSegmentedColormap.from_list(
    "delta_redblue",
    [COLORS["red_warm"], "#f0f0f0", COLORS["navy"]],
    N=256,
)


def _plot_ice_panel(ax, field: np.ndarray, *, title: str, label: str,
                    cmap=ICE_CMAP, vmin: float = 0.0, vmax: float = 1.0,
                    norm=None) -> None:
    """Plot one (y, x) ice field with axes hidden (raw row-major)."""
    im = ax.imshow(field, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm,
                   origin="upper", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left")
    panel_label(ax, label, x=-0.04, y=1.02)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=7)


def make_figure(
    *,
    year: int = 2030,
    month: int = 9,
    source_id: str = "MPI-ESM1-2-HR",
    experiment: str = "ssp585",
    member: str = "r1i1p1f1",
    reference_period: tuple[int, int] = (2011, 2020),
) -> plt.Figure:
    from arctic_ais.climate.bias_correct import (
        build_nsidc_climatology,
        build_cmip6_hist_climatology,
        delta_correct_monthly,
    )

    setup_style()

    nsidc_y0, nsidc_y1 = reference_period
    print("[qc] loading NSIDC climatology (from cache if available)...")
    nsidc_mean, _, n_days_used = build_nsidc_climatology(
        nsidc_y0, nsidc_y1, use_cache=True,
    )
    print(f"[qc]   n_nsidc_days_used = {n_days_used}")
    print("[qc] loading CMIP6 historical climatology...")
    cmip6_mean, _, cmip6_years = build_cmip6_hist_climatology(
        source_id, member, nsidc_y0, nsidc_y1, use_cache=True,
    )
    print(f"[qc]   cmip6_years_used = {cmip6_years}")

    raw_nc = (
        PROJECT_ROOT / "data" / "climate" / "cmip6_regridded"
        / f"siconc_{source_id}_{experiment}_{member}_{year}_nsidc.nc"
    )
    print(f"[qc] reading projection {raw_nc}")
    ds = xr.open_dataset(raw_nc)
    raw_monthly = np.asarray(ds["siconc"].values, dtype=np.float32)
    ds.close()
    corrected_monthly, delta_map = delta_correct_monthly(
        raw_monthly, nsidc_mean, cmip6_mean,
    )

    m_idx = month - 1
    raw_sept = raw_monthly[m_idx]
    nsidc_sept = nsidc_mean[m_idx]
    corr_sept = corrected_monthly[m_idx]
    delta_sept = delta_map[m_idx]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 11.0))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.91,
                        bottom=0.04, wspace=0.18, hspace=0.22)

    _plot_ice_panel(
        axes[0, 0], raw_sept,
        title=(f"Raw CMIP6 {source_id} {experiment}\n"
               f"{year}-{month:02d} (regridded)"),
        label="a",
    )
    _plot_ice_panel(
        axes[0, 1], nsidc_sept,
        title=(f"NSIDC {nsidc_y0}-{nsidc_y1} climatology\n"
               f"month={month:02d} (observed reference)"),
        label="b",
    )
    _plot_ice_panel(
        axes[1, 0], corr_sept,
        title=(f"Delta-method corrected\n"
               f"{year}-{month:02d}"),
        label="c",
    )
    # Symmetric delta panel.
    vmax = float(np.nanpercentile(np.abs(delta_sept), 99))
    vmax = max(vmax, 0.05)   # avoid trivially small range
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    _plot_ice_panel(
        axes[1, 1], delta_sept,
        title=(f"Delta map (NSIDC - CMIP6 hist)\n"
               f"month={month:02d}, ref={nsidc_y0}-{nsidc_y1}"),
        label="d",
        cmap=DELTA_CMAP, vmin=-vmax, vmax=vmax, norm=norm,
    )

    fig.suptitle(
        f"CMIP6 bias correction QC — {source_id} {experiment} {member} "
        f"{year}-{month:02d}",
        fontsize=13.5,
        fontweight="bold",
        x=0.04,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.04, 0.935,
        (f"reference period: NSIDC {nsidc_y0}-{nsidc_y1} "
         f"(n_days_used={n_days_used}) "
         f"·  CMIP6 hist+ssp585 {min(cmip6_years)}-{max(cmip6_years)}"),
        fontsize=9.5,
        color=COLORS["gray"],
        ha="left",
    )
    return fig


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--year", type=int, default=2030)
    p.add_argument("--month", type=int, default=9)
    p.add_argument("--source-id", default="MPI-ESM1-2-HR")
    p.add_argument("--experiment", default="ssp585")
    p.add_argument("--member", default="r1i1p1f1")
    p.add_argument("--reference-period", nargs=2, type=int, default=[2011, 2020])
    p.add_argument("--out", type=str,
                   default=str(PROJECT_ROOT / "reports" / "bias_correction_qc.png"))
    args = p.parse_args(argv)

    fig = make_figure(
        year=args.year, month=args.month,
        source_id=args.source_id, experiment=args.experiment,
        member=args.member,
        reference_period=tuple(args.reference_period),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    # Also save a PDF alongside for compatibility with other reports.
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[qc] wrote {out_path}")
    print(f"[qc] wrote {pdf_path}")


if __name__ == "__main__":
    main()
