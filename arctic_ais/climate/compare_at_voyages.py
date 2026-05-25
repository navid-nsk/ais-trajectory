"""Sample voyage points and report mean ice (raw vs delta vs quantile).

Used to verify the bias correction actually changes the ice values seen
by the trajectory model at points where ships were observed. Pulls 100
random voyage points from one calendar month of the labeled voyage
parquet store, then looks up the ice concentration at each (lat, lon)
in three daily ice volumes:

    1. uncorrected daily CMIP6 (data/climate/cmip6_daily/...)
    2. delta-corrected daily CMIP6 (data/climate/cmip6_corrected/..._delta_daily.npz)
    3. quantile-corrected daily CMIP6 (..._quantile_daily.npz)

Each (lat, lon) is mapped to the NSIDC (y, x) cell using the existing
``arctic_ais.sea_ice.grid.latlon_to_yx``. The voyage timestamps are
mapped to a calendar day index within the projection year by shifting
to "same day-of-year".

Output: a small text summary printed to stdout.

CLI
---

::

    python -m arctic_ais.climate.compare_at_voyages \\
        --year 2030 --month 9 --n 100 \\
        --source-id MPI-ESM1-2-HR --experiment ssp585 --member r1i1p1f1
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(r"D:\post_doc\arctic_ships")


def _doy_index(year: int, month: int, day: int) -> int:
    """Calendar-day index (0-based) inside ``year``."""
    return (dt.date(year, month, day) - dt.date(year, 1, 1)).days


def _load_daily(npz_path: Path):
    z = np.load(npz_path)
    return z["dates"], z["ice"]


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--month", type=int, default=9,
                   help="Calendar month to sample (default 9 = September).")
    p.add_argument("--n", type=int, default=100, help="Number of samples.")
    p.add_argument("--source-id", default="MPI-ESM1-2-HR")
    p.add_argument("--experiment", default="ssp585")
    p.add_argument("--member", default="r1i1p1f1")
    p.add_argument("--voyage-year", type=int, default=2019,
                   help=(
                       "Year of voyage data to sample (the labeled "
                       "voyage parquet has 2019-onwards). Default 2019."
                   ))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import polars as pl

    from arctic_ais.sea_ice.grid import (
        _projected_xy, _xy_to_grid_index, NH_NX, NH_NY,
    )

    # 1. Sample N voyage points from (voyage_year, month). Use the
    #    voyage_points_labeled_coarse_ice partition which has 2019+
    #    points already attached to observed ice.
    voy_dir = (
        PROJECT_ROOT / "data" / "parquet"
        / "voyage_points_labeled_coarse_ice"
        / f"year={args.voyage_year}" / f"month={args.month:02d}"
    )
    if not voy_dir.exists():
        # Some partitions may use year= or split differently — try the
        # ssp585-overlay partition which we know has 2030/2050 ice attached.
        voy_dir = (
            PROJECT_ROOT / "data" / "parquet"
            / f"voyage_points_labeled_coarse_ice_ssp585_{args.year}"
            / f"year={args.voyage_year}" / f"month={args.month:02d}"
        )
        if not voy_dir.exists():
            print(f"[cmp] voyage partition not found at {voy_dir}",
                  file=sys.stderr)
            sys.exit(2)

    df = pl.read_parquet(str(voy_dir))
    if df.height == 0:
        print(f"[cmp] no rows in {voy_dir}", file=sys.stderr)
        sys.exit(2)

    rng = np.random.default_rng(args.seed)
    n = min(args.n, df.height)
    idx = rng.choice(df.height, size=n, replace=False)
    df_s = df[idx]
    lats = df_s["lat"].to_numpy()
    lons = df_s["lon"].to_numpy()
    ts = df_s["ts"].to_numpy()  # numpy datetime64[ms]

    # Map to NSIDC (y, x).
    xm, ym = _projected_xy(np.asarray(lats), np.asarray(lons))
    col, row = _xy_to_grid_index(xm, ym)
    yy = np.clip(np.rint(np.asarray(row)).astype(int), 0, NH_NY - 1)
    xx = np.clip(np.rint(np.asarray(col)).astype(int), 0, NH_NX - 1)

    # Shift voyage timestamps to projection-year day-of-year.
    ts_dt = ts.astype("datetime64[D]").astype("O")
    doy = np.array(
        [_doy_index(args.year, t.month, min(t.day, 28))
         for t in ts_dt],
        dtype=int,
    )

    # 2. Load the three daily ice volumes.
    def _stem(method: Optional[str]) -> Path:
        base = (f"siconc_{args.source_id}_{args.experiment}_"
                f"{args.member}_{args.year}")
        if method is None:
            return PROJECT_ROOT / "data" / "climate" / "cmip6_daily" / f"{base}_daily.npz"
        return (PROJECT_ROOT / "data" / "climate" / "cmip6_corrected"
                / f"{base}_{method}_daily.npz")

    means = {}
    samples = {}
    for label, path in [
        ("uncorrected", _stem(None)),
        ("delta", _stem("delta")),
        ("quantile", _stem("quantile")),
    ]:
        if not path.exists():
            print(f"[cmp] missing daily npz {path} - skip {label}", file=sys.stderr)
            continue
        dates, ice = _load_daily(path)
        # Defend against year mismatches.
        n_days = ice.shape[0]
        d = np.clip(doy, 0, n_days - 1)
        vals = ice[d, yy, xx]
        vals = vals.astype(np.float64)
        means[label] = float(np.nanmean(vals))
        samples[label] = vals

    print(f"\n[cmp] Sampled {n} voyage points from {voy_dir}")
    print(f"[cmp] Projection year {args.year}, month {args.month:02d}")
    print(f"[cmp] Mean ice concentration at sample points:")
    for k in ("uncorrected", "delta", "quantile"):
        if k in means:
            mv = means[k]
            n_valid = int(np.isfinite(samples[k]).sum())
            print(f"  {k:11s}  mean={mv:.4f}  (n_valid={n_valid}/{n})")
    if "uncorrected" in means and "delta" in means:
        d = means["delta"] - means["uncorrected"]
        print(f"  delta - uncorrected     = {d:+.4f}")
    if "uncorrected" in means and "quantile" in means:
        d = means["quantile"] - means["uncorrected"]
        print(f"  quantile - uncorrected  = {d:+.4f}")


if __name__ == "__main__":
    main()
