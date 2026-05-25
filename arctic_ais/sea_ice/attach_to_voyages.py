"""Attach per-row sea-ice concentration to voyage-point parquet stores.

Reads ``data/parquet/voyage_points_<labeled|unlabeled>_<resolution>/year=YYYY/``
and produces a sibling ``..._<resolution>_ice`` store with one additional
column::

    ice_conc  float32  in [0.0, 1.0]   (NaN -> 0.0 fill before write)

Original stores are NEVER modified. The output directory mirrors the year=
partition layout so downstream code (``VoyageDataset(..., include_ice=True)``)
can swap the path with a single substitution.

Algorithm
---------

For memory-efficient batching at ~200 M-row scale we:

1. Iterate ONE month at a time per year/labeled split. Each month is
   loaded with polars from disk, lazily filtered to the rows whose ts
   falls in that month, and materialised as a polars DataFrame.

2. For each month, group rows by ``ts.date()`` and process days in
   ascending order. We cache exactly ONE day's ice grid in memory at a
   time, calling ``grid.interp_ice_at_points`` once per day with all that
   day's ``(lat, lon)`` points stacked into a single vectorised call.

3. The per-day ice array is stitched back into the month's row order and
   then written out as one parquet file per month (``year=YYYY/month=MM
   /part-0.parquet``). Writing per month rather than per voyage keeps
   the file count manageable and matches the readability of the source
   store (which uses one part per year).

A progress line is printed every ``--log-every`` rows (default 200 000)
showing rows/sec and rolling average ice cover.

Missing days
------------

If the NSIDC file for some day is not on disk, the row's ``ice_conc`` is
NaN. The default ``--missing-day-policy=warn`` prints one WARNING per
missing date and proceeds; ``--missing-day-policy=error`` aborts; and
``--missing-day-policy=skip`` silently leaves the rows as NaN. (NaNs are
converted to 0.0 just before writing.)

CLI
---

::

    python -m arctic_ais.sea_ice.attach_to_voyages \\
        --years 2011-2021 --resolution coarse

    # Or year-by-year (preferred for first runs):
    python -m arctic_ais.sea_ice.attach_to_voyages --years 2015 --resolution coarse
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date as date_cls, datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import polars as pl

from arctic_ais.paths import PARQUET_DIR
from arctic_ais.sea_ice.grid import (
    DEFAULT_RAW_DIR,
    interp_ice_at_points,
    load_ice_grid,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _src_dir(resolution: str, labeled: bool) -> Path:
    tag = "labeled" if labeled else "unlabeled"
    return PARQUET_DIR / f"voyage_points_{tag}_{resolution}"


def _dst_dir(resolution: str, labeled: bool) -> Path:
    tag = "labeled" if labeled else "unlabeled"
    return PARQUET_DIR / f"voyage_points_{tag}_{resolution}_ice"


def _parse_years_arg(spec: str) -> list[int]:
    """Parse a comma-and-range year spec like '2011-2014,2017'."""
    out: list[int] = []
    for chunk in spec.replace(" ", "").split(","):
        if not chunk:
            continue
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            for y in range(int(a), int(b) + 1):
                out.append(y)
        else:
            out.append(int(chunk))
    return sorted(set(out))


# ---------------------------------------------------------------------------
# main processing loop
# ---------------------------------------------------------------------------

def process_year(
    year: int,
    *,
    labeled: bool,
    resolution: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    interp_method: str = "nearest",
    missing_day_policy: str = "warn",
    log_every_rows: int = 200_000,
) -> dict[str, int]:
    """Process a single year for a single (labeled, resolution) source.

    Returns a counters dict::

        {'rows_in': N, 'rows_out': N, 'missing_days': N, 'months_written': N}

    The output is written to::

        data/parquet/voyage_points_{tag}_{resolution}_ice/year=YYYY/month=MM/
            part-0.parquet
    """
    src = _src_dir(resolution, labeled) / f"year={year}"
    dst = _dst_dir(resolution, labeled) / f"year={year}"
    if not src.exists():
        print(f"[attach] {year} {('labeled' if labeled else 'unlabeled')}: "
              f"source not found ({src}); skipping")
        return {"rows_in": 0, "rows_out": 0, "missing_days": 0, "months_written": 0}
    dst.mkdir(parents=True, exist_ok=True)

    # Lazy scan so we can use polars predicate-pushdown to slice one month
    # at a time without pulling the whole year into RAM.
    lazy = pl.scan_parquet(str(src / "**/*.parquet"))

    counters = {"rows_in": 0, "rows_out": 0, "missing_days": 0, "months_written": 0}
    warned_missing: set[str] = set()
    t0 = time.time()
    last_log_rows = 0
    rolling_ice_sum = 0.0
    rolling_ice_n = 0

    for month in range(1, 13):
        # Predicate: ts in [month, month+1).
        m_start = datetime(year, month, 1)
        if month == 12:
            m_end = datetime(year + 1, 1, 1)
        else:
            m_end = datetime(year, month + 1, 1)

        df = (
            lazy.filter(
                (pl.col("ts") >= pl.lit(m_start))
                & (pl.col("ts") < pl.lit(m_end))
            )
            .collect()
        )
        if df.height == 0:
            continue
        counters["rows_in"] += df.height

        # Day-of-ts buckets.
        df = df.with_columns(pl.col("ts").dt.date().alias("_day"))
        lats = df.get_column("lat").to_numpy()
        lons = df.get_column("lon").to_numpy()
        days = df.get_column("_day").to_numpy()  # object dtype (datetime.date)

        ice_out = np.full(df.height, np.nan, dtype=np.float32)

        # Group by day, process each in one vectorised call.
        unique_days = np.unique(days)
        for d in unique_days:
            mask = (days == d)
            d_lats = lats[mask]
            d_lons = lons[mask]
            # ``d`` is a numpy.datetime64 or python date depending on
            # polars version. Normalise to datetime.date.
            if isinstance(d, np.datetime64):
                py_date = d.astype("datetime64[D]").astype(date_cls)
            else:
                py_date = d
            try:
                # Load grid once per day; pass it explicitly to
                # interp_ice_at_points to avoid re-reading.
                grid = load_ice_grid(py_date, raw_dir=raw_dir)
            except FileNotFoundError:
                if missing_day_policy == "error":
                    raise
                key = py_date.isoformat()
                if missing_day_policy == "warn" and key not in warned_missing:
                    print(f"[attach] WARNING: missing ice file for {key}; "
                          f"rows for this day will be NaN -> 0.0", file=sys.stderr)
                    warned_missing.add(key)
                counters["missing_days"] += 1
                # ice_out[mask] stays NaN.
                continue

            day_vals = interp_ice_at_points(
                py_date, d_lats, d_lons,
                method=interp_method, grid=grid, raw_dir=raw_dir,
            )
            ice_out[mask] = day_vals

            # Rolling stats (ignore NaN).
            finite = np.isfinite(day_vals)
            if finite.any():
                rolling_ice_sum += float(np.nansum(day_vals[finite]))
                rolling_ice_n += int(finite.sum())

            # Periodic progress.
            if counters["rows_in"] - last_log_rows >= log_every_rows:
                dt = max(time.time() - t0, 1e-6)
                rows_per_s = counters["rows_in"] / dt
                avg_ice = (rolling_ice_sum / rolling_ice_n) if rolling_ice_n else float("nan")
                print(
                    f"[attach] {year}-{month:02d} processed "
                    f"{counters['rows_in']:>12,} rows | "
                    f"{rows_per_s:>8,.0f} rows/s | "
                    f"avg ice = {avg_ice * 100:5.1f}%"
                )
                last_log_rows = counters["rows_in"]

        # Fill NaN with 0.0 (treat unknown as open water -> no-ice).
        ice_filled = np.where(np.isnan(ice_out), 0.0, ice_out).astype(np.float32)

        # Write month partition.
        out_df = df.drop("_day").with_columns(
            pl.Series("ice_conc", ice_filled, dtype=pl.Float32)
        )
        month_dir = dst / f"month={month:02d}"
        month_dir.mkdir(parents=True, exist_ok=True)
        out_df.write_parquet(
            month_dir / "part-0.parquet",
            compression="zstd",
            statistics=True,
        )
        counters["months_written"] += 1
        counters["rows_out"] += out_df.height

    return counters


def process(
    years: Iterable[int],
    *,
    resolution: str = "coarse",
    do_labeled: bool = True,
    do_unlabeled: bool = True,
    raw_dir: Path = DEFAULT_RAW_DIR,
    interp_method: str = "nearest",
    missing_day_policy: str = "warn",
    log_every_rows: int = 200_000,
) -> None:
    """Top-level: loop over years and labeled/unlabeled, calling
    ``process_year`` for each.

    Labeled vs unlabeled
    --------------------
    By convention labeled = 2011-2019 and unlabeled = 2020-2021 in the
    Arctic AIS store. We don't hard-code those windows here — instead we
    try BOTH source dirs and skip silently if the per-year partition is
    missing. The dispatch is::

        if do_labeled:   process_year(year, labeled=True,  ...)
        if do_unlabeled: process_year(year, labeled=False, ...)

    For year-by-year invocation pass a one-element list.
    """
    for year in sorted(years):
        for labeled in (True, False):
            if labeled and not do_labeled:
                continue
            if not labeled and not do_unlabeled:
                continue
            t0 = time.time()
            tag = "labeled" if labeled else "unlabeled"
            print(f"[attach] === {year} {tag} ===")
            counters = process_year(
                year,
                labeled=labeled,
                resolution=resolution,
                raw_dir=raw_dir,
                interp_method=interp_method,
                missing_day_policy=missing_day_policy,
                log_every_rows=log_every_rows,
            )
            dt = time.time() - t0
            print(
                f"[attach] {year} {tag}: rows_in={counters['rows_in']:,} "
                f"rows_out={counters['rows_out']:,} "
                f"missing_days={counters['missing_days']} "
                f"months_written={counters['months_written']} "
                f"elapsed={dt:.1f}s"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description=(
            "Attach NSIDC G02202 v4 sea-ice concentration to the voyage-"
            "point parquet store. Writes a sibling *_ice store; the "
            "original is untouched."
        ),
    )
    p.add_argument(
        "--years", type=str, required=True,
        help="Year spec: 'YYYY', 'YYYY-YYYY', or comma-combined (e.g. "
             "'2011-2019,2021').",
    )
    p.add_argument("--resolution", choices=("coarse", "fine", "xcoarse"),
                   default="coarse")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                   help="Where NSIDC daily files live.")
    p.add_argument("--method", choices=("nearest", "bilinear"), default="nearest")
    p.add_argument("--no-labeled", action="store_true",
                   help="Skip the labeled (2011-2019 style) source dir.")
    p.add_argument("--no-unlabeled", action="store_true",
                   help="Skip the unlabeled (2020-2021 style) source dir.")
    p.add_argument(
        "--missing-day-policy",
        choices=("warn", "error", "skip"), default="warn",
        help=(
            "What to do when an NSIDC daily file is missing for a date "
            "that has AIS rows."
        ),
    )
    p.add_argument("--log-every-rows", type=int, default=200_000)
    args = p.parse_args(argv)

    years = _parse_years_arg(args.years)
    if not years:
        p.error(f"could not parse --years={args.years!r}")
    process(
        years=years,
        resolution=args.resolution,
        do_labeled=not args.no_labeled,
        do_unlabeled=not args.no_unlabeled,
        raw_dir=args.raw_dir,
        interp_method=args.method,
        missing_day_policy=args.missing_day_policy,
        log_every_rows=args.log_every_rows,
    )


if __name__ == "__main__":
    main()
