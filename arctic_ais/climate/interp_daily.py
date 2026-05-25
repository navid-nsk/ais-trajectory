"""Interpolate monthly regridded CMIP6 sea ice to daily resolution.

The trained model was supervised with NSIDC's *daily* CDR. The CMIP6 monthly
mean is a useful counterfactual but its 12-snapshot cadence is too coarse
to feed the model day-by-day. We linearly interpolate the regridded
monthly fields onto each calendar day of the requested year.

Calendar-day alignment policy
-----------------------------

We treat each monthly snapshot as the mid-month value (this matches the
CMIP6 CMOR convention — SImon time stamps are placed at the centre of
the month). For a given target day::

    1. compute month-midpoint dates for months -1, 0, +1, +2 of the year
       (we need the surrounding months so January days before mid-Jan
       interpolate between Dec-prev-year and Jan-this-year, and December
       days after mid-Dec interpolate between Dec-this-year and Jan-next-
       year).
    2. find the two month-midpoints that bracket the target day.
    3. linearly interpolate ice concentration between them.

For days outside any bracket (we cannot reach into the previous or next
year's CMIP file from a single-year input), we clamp to the nearest
month-midpoint value. In practice the only affected days are 1-mid-Jan
and post-mid-Dec, and the bracketing month value is a fine approximation
because monthly ice fields evolve smoothly.

Output format
-------------

One ``.npz`` per (source, scenario, member, year)::

    data/climate/cmip6_daily/siconc_<src>_<exp>_<member>_<year>_daily.npz

Contents:

    dates : int32 [N_days]   YYYYMMDD encoded
    ice   : float32 [N_days, 448, 304]  in [0, 1], with NaN for
            land/missing cells (preserved from the regridded source).

N_days = 365 or 366 depending on whether ``year`` is a leap year.

CLI
---

::

    python -m arctic_ais.climate.interp_daily \\
        --src data/climate/cmip6_regridded/siconc_MPI-ESM1-2-HR_ssp585_r1i1p1f1_2030_nsidc.nc \\
        --year 2030 \\
        --dst data/climate/cmip6_daily/

If ``--year`` is omitted we read it from the file attribute ``year``.
"""
from __future__ import annotations

import argparse
import calendar
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(r"D:\post_doc\arctic_ships")
DEFAULT_DST = PROJECT_ROOT / "data" / "climate" / "cmip6_daily"


# ---------------------------------------------------------------------------
# month-mid helpers
# ---------------------------------------------------------------------------

def _month_mid(year: int, month: int) -> date:
    """Return the midpoint date of (year, month).

    Definition: the calendar day closest to the middle of the month, using
    floor((days_in_month + 1) / 2). For 30-day months this gives day 15,
    for 31-day months day 16, for Feb non-leap day 14, leap Feb day 15.
    This matches what most CMOR-conformant CMIP6 SImon files put in the
    time coordinate (mid-month).
    """
    days_in_month = calendar.monthrange(year, month)[1]
    mid_day = (days_in_month + 1) // 2
    return date(year, month, mid_day)


def _year_days(year: int) -> list[date]:
    """All calendar days in ``year``, in chronological order."""
    n = 366 if calendar.isleap(year) else 365
    d0 = date(year, 1, 1)
    return [d0 + timedelta(days=i) for i in range(n)]


# ---------------------------------------------------------------------------
# core daily interpolation
# ---------------------------------------------------------------------------

def interpolate_to_daily(
    monthly_ice: np.ndarray,        # (12, 448, 304) for one year
    year: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate 12 monthly snapshots to daily resolution.

    Returns
    -------
    dates_int : int32 [N_days]
        YYYYMMDD-encoded integer dates.
    daily_ice : float32 [N_days, 448, 304]
        Daily interpolated ice fields, in [0, 1].

    See the module docstring for the calendar-day alignment policy. Days
    that fall before mid-January are filled with the January monthly value
    (clamped — we do not synthesise prev-year data). Days after mid-
    December are filled with the December value (same clamp).
    """
    if monthly_ice.shape[0] != 12:
        raise ValueError(
            f"expected 12 monthly snapshots, got {monthly_ice.shape[0]}"
        )

    ny, nx = monthly_ice.shape[1], monthly_ice.shape[2]
    days = _year_days(year)
    n_days = len(days)
    out = np.empty((n_days, ny, nx), dtype=np.float32)

    # Pre-compute the 12 month-mid dates in ordinal form (days since epoch).
    mid_ord = np.array(
        [_month_mid(year, m).toordinal() for m in range(1, 13)],
        dtype=np.int64,
    )                                                  # shape (12,)

    for i, d in enumerate(days):
        d_ord = d.toordinal()
        # Locate bracketing months (m_lo, m_hi) such that
        # mid_ord[m_lo] <= d_ord <= mid_ord[m_hi].
        if d_ord <= mid_ord[0]:
            # Pre-mid-Jan: clamp to January.
            out[i] = monthly_ice[0]
            continue
        if d_ord >= mid_ord[-1]:
            # Post-mid-Dec: clamp to December.
            out[i] = monthly_ice[-1]
            continue
        # General case: searchsorted finds the right bracket.
        m_hi = int(np.searchsorted(mid_ord, d_ord, side="left"))
        # ``searchsorted(side='left')`` returns index of first elt >= d_ord.
        # Because d_ord > mid_ord[0] (strict) and d_ord < mid_ord[-1]
        # (strict), 1 <= m_hi <= 11.
        m_lo = m_hi - 1
        span = float(mid_ord[m_hi] - mid_ord[m_lo])
        if span <= 0:
            out[i] = monthly_ice[m_lo]
            continue
        alpha = float(d_ord - mid_ord[m_lo]) / span     # in [0, 1]
        lo = monthly_ice[m_lo]
        hi = monthly_ice[m_hi]
        # Linear blend, preserving NaN: if either side is NaN at a cell,
        # the output is NaN (land/missing cells stay land/missing). We
        # do this via simple arithmetic — NaN arithmetic is NaN.
        out[i] = (1.0 - alpha) * lo + alpha * hi

    # Clip to [0, 1] in case of tiny numerical fuzz.
    np.clip(out, 0.0, 1.0, out=out)

    # Date encoding: YYYYMMDD as int32 (fits in ~2^31 well past 2030/2050).
    dates_int = np.array(
        [int(d.strftime("%Y%m%d")) for d in days], dtype=np.int32,
    )
    return dates_int, out


# ---------------------------------------------------------------------------
# IO wrapper
# ---------------------------------------------------------------------------

def save_daily_ice(
    src_nc: Path,
    year: Optional[int] = None,
    dst_dir: Path = DEFAULT_DST,
) -> Path:
    """Read one regridded monthly file, interpolate to daily, save .npz.

    The output filename mirrors the source, with ``_nsidc`` -> ``_daily``
    (so the original "_nsidc" tag is removed and ``_daily`` added).
    """
    import xarray as xr

    src_nc = Path(src_nc)
    print(f"[interp_daily] reading {src_nc}")
    ds = xr.open_dataset(src_nc)
    if "siconc" not in ds.variables:
        raise KeyError(f"{src_nc} has no 'siconc' variable")

    if year is None:
        year = int(ds.attrs.get("year", -1))
        if year < 0:
            raise ValueError(
                f"{src_nc} has no 'year' attribute and --year was not given"
            )

    monthly = np.asarray(ds["siconc"].values, dtype=np.float32)  # (12, y, x)
    dates_int, daily = interpolate_to_daily(monthly, int(year))
    ds.close()

    # Output filename: strip "_nsidc" suffix if present, append "_daily".
    stem = src_nc.stem
    if stem.endswith("_nsidc"):
        stem = stem[: -len("_nsidc")]
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_path = dst_dir / f"{stem}_daily.npz"

    # Compress: zstd would be nice but numpy only has zip-compressed npz.
    # Daily ice over 365 frames at float32 -> ~200 MB raw; npz w/ DEFLATE
    # gets it to ~25-30 MB (siconc is highly compressible).
    np.savez_compressed(out_path, dates=dates_int, ice=daily)
    print(
        f"[interp_daily] wrote {out_path} "
        f"(N_days={len(dates_int)}, "
        f"size={out_path.stat().st_size / 1e6:.1f} MB)"
    )
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, required=True,
                   help="Input regridded monthly netCDF (one year).")
    p.add_argument("--year", type=int, default=None,
                   help="Year (otherwise read from the file's 'year' attribute).")
    p.add_argument("--dst", type=Path, default=DEFAULT_DST,
                   help="Output directory for the .npz (default data/climate/cmip6_daily/).")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    save_daily_ice(args.src, year=args.year, dst_dir=args.dst)
    print("[interp_daily] done.")


if __name__ == "__main__":
    main()
