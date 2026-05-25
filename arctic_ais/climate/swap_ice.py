"""Substitute projected (CMIP6) sea ice into a year of voyage points.

This is the key counterfactual step. Given a year of test voyages with
historical NSIDC ice already attached (the ``voyage_points_*_coarse_ice``
store), build a sibling store in which the ``ice_conc`` column has been
replaced by the value of the CMIP6 daily projection at the same
(latitude, longitude, day-of-year). All other columns — lat, lon, sog,
cog, ts, voyage_id, mmsi — are preserved untouched.

Calendar-day alignment ("doy")
------------------------------

The trained model was tested on 2019 voyages. We align by **day of year**:
a 2019-08-15 voyage point looks up ice on day-of-year 227 of the
projected year (2030 or 2050). This is exactly the same calendar-day
mapping a real-world counterfactual would use ("what if THIS voyage had
sailed in the same season, but in 2050's climate?").

Land cells (NaN in the projected map) are coerced to 0.0 — the same
convention used during training (the ``include_ice=True`` dataset path
in ``arctic_ais.models.common.dataset`` fills nulls with 0.0).

Output store layout
-------------------

Mirrors the source partitioning::

    data/parquet/voyage_points_labeled_coarse_ice_<scenario_tag>/
        year=YYYY/
            month=01/part-0.parquet
            ...
            month=12/part-0.parquet

CLI
---

::

    python -m arctic_ais.climate.swap_ice \\
        --src data/parquet/voyage_points_labeled_coarse_ice/year=2019/ \\
        --daily-ice data/climate/cmip6_daily/siconc_MPI-ESM1-2-HR_ssp585_r1i1p1f1_2050_daily.npz \\
        --dst data/parquet/voyage_points_labeled_coarse_ice_ssp585_2050/year=2019/
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl


# ---------------------------------------------------------------------------
# projected-ice lookup
# ---------------------------------------------------------------------------

def _load_daily_ice_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a daily-ice .npz produced by interp_daily.save_daily_ice.

    Returns
    -------
    doy_index : int16 [N_days]
        Day-of-year (1..366) for each frame, derived from the YYYYMMDD
        dates field. So if the file covers 2050, day 60 (Mar-1 non-leap)
        is at index 59 (Python 0-based).
    ice : float32 [N_days, 448, 304]
    """
    z = np.load(path)
    dates_int = z["dates"]
    ice = z["ice"].astype(np.float32, copy=False)
    if dates_int.shape[0] != ice.shape[0]:
        raise ValueError(
            f"daily ice file is malformed: {dates_int.shape[0]} dates but "
            f"{ice.shape[0]} ice frames"
        )
    doy = np.empty(dates_int.shape, dtype=np.int16)
    for i, dint in enumerate(dates_int.tolist()):
        # YYYYMMDD -> day-of-year via stdlib.
        y = dint // 10_000
        m = (dint // 100) % 100
        d = dint % 100
        doy[i] = date(y, m, d).timetuple().tm_yday
    return doy, ice


def _build_doy_to_frame(doy: np.ndarray) -> np.ndarray:
    """Return an array ``frame_for_doy[doy]`` of size 367 (1-indexed).

    Index 0 is unused (DoY is 1-based). For DoYs not present in the file
    (e.g. 366 in a non-leap projected year), we fall back to the
    chronologically nearest present DoY.
    """
    out = np.full(367, -1, dtype=np.int32)
    for frame_idx, d in enumerate(doy.tolist()):
        out[d] = frame_idx
    # Backfill missing days with the nearest present neighbour. For a
    # 365-day projected year queried with DoY=366 this maps to DoY=365.
    if (out == -1).any():
        present = np.flatnonzero(out >= 0)
        for d in range(1, 367):
            if out[d] >= 0:
                continue
            # Choose the closest present DoY.
            j = present[np.argmin(np.abs(present - d))]
            out[d] = out[j]
    return out


# ---------------------------------------------------------------------------
# point-to-cell lookup (NSIDC NH grid)
# ---------------------------------------------------------------------------

def _project_lats_lons_to_grid_idx(
    lats: np.ndarray, lons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (lat, lon) -> (row, col, inside_mask) on the NSIDC NH grid.

    Uses the same constants and pyproj transformer as the historical-ice
    attach step so we get the *same* cell choice for the same point.

    Returns
    -------
    row, col : int32 arrays
        Nearest-neighbour grid indices (already clamped — see ``inside``).
    inside : bool array
        True where the projected (x, y) is within the grid envelope.
    """
    from arctic_ais.sea_ice.grid import (
        _projected_xy, _xy_to_grid_index, NH_NX, NH_NY,
    )
    x_m, y_m = _projected_xy(lats, lons)
    col_f, row_f = _xy_to_grid_index(x_m, y_m, nx=NH_NX, ny=NH_NY)
    col = np.rint(col_f).astype(np.int32)
    row = np.rint(row_f).astype(np.int32)
    inside = (col >= 0) & (col < NH_NX) & (row >= 0) & (row < NH_NY)
    return row, col, inside


# ---------------------------------------------------------------------------
# main swap
# ---------------------------------------------------------------------------

def swap_ice_for_year(
    src_voyage_store: Path,   # .../year=2019/
    daily_ice_npz: Path,      # CMIP6 daily ice .npz for one projected year
    out_voyage_store: Path,   # .../year=2019/  (sibling tagged with scenario)
    *,
    calendar_align: str = "doy",
    log_every_rows: int = 500_000,
) -> dict[str, int]:
    """Replace ``ice_conc`` in every parquet partition of ``src_voyage_store``.

    The source store is expected to have the layout produced by
    ``arctic_ais.sea_ice.attach_to_voyages`` — i.e.
    ``year=YYYY/month=MM/part-0.parquet``. We read each month, look up the
    projected ice at every row's (lat, lon, doy), and write the same
    partition under ``out_voyage_store``.

    Parameters
    ----------
    calendar_align : {'doy'}
        Currently only day-of-year alignment is supported. Other policies
        (e.g. month-of-year alignment, or exact-calendar-year if available)
        could be added later — they would only change the row -> projected
        frame mapping in this function.
    log_every_rows : int
        Console progress is printed every this many rows.

    Returns
    -------
    counters : dict
        ``{'rows_in': N, 'rows_out': N, 'months_written': M, 'land_zero': K}``
        where ``land_zero`` is the count of rows whose projected ice cell
        was NaN (and was therefore replaced by 0.0).
    """
    if calendar_align != "doy":
        raise NotImplementedError(
            f"only calendar_align='doy' is implemented; got {calendar_align!r}"
        )

    src_voyage_store = Path(src_voyage_store)
    out_voyage_store = Path(out_voyage_store)
    if not src_voyage_store.exists():
        raise FileNotFoundError(src_voyage_store)
    out_voyage_store.mkdir(parents=True, exist_ok=True)

    # Load projected ice and build a (DoY -> frame index) lookup.
    print(f"[swap_ice] loading projected ice: {daily_ice_npz}")
    doy_arr, ice = _load_daily_ice_npz(Path(daily_ice_npz))
    doy_to_frame = _build_doy_to_frame(doy_arr)
    print(
        f"[swap_ice] projected ice shape = {ice.shape} "
        f"(min={float(np.nanmin(ice)):.3f}, max={float(np.nanmax(ice)):.3f}, "
        f"nan_frac={float(np.isnan(ice).mean()):.3f})"
    )

    counters = {"rows_in": 0, "rows_out": 0, "months_written": 0, "land_zero": 0}
    t0 = time.time()

    # Iterate month directories — keeps memory bounded.
    month_dirs = sorted(
        p for p in src_voyage_store.iterdir() if p.is_dir() and p.name.startswith("month=")
    )
    if not month_dirs:
        print(f"[swap_ice] no month=NN partitions under {src_voyage_store}")
        return counters

    for mdir in month_dirs:
        parts = sorted(mdir.glob("*.parquet"))
        if not parts:
            continue
        for part in parts:
            df = pl.read_parquet(part)
            counters["rows_in"] += df.height
            # Compute day-of-year for each row's timestamp.
            df = df.with_columns(
                pl.col("ts").dt.ordinal_day().cast(pl.Int16).alias("_doy"),
            )

            lats = df["lat"].to_numpy().astype(np.float64)
            lons = df["lon"].to_numpy().astype(np.float64)
            doys = df["_doy"].to_numpy().astype(np.int16)

            # Project to NSIDC indices.
            rows, cols, inside = _project_lats_lons_to_grid_idx(lats, lons)
            # Project DoY to the projected year's frame index.
            # Safety: clamp to [1, 366] before indexing the LUT.
            doys_c = np.clip(doys.astype(np.int32), 1, 366)
            frames = doy_to_frame[doys_c]            # [N], int32 in [0, N_days)

            ice_vals = np.zeros(df.height, dtype=np.float32)
            if inside.any():
                idx_in = np.flatnonzero(inside)
                ice_vals[idx_in] = ice[
                    frames[idx_in], rows[idx_in], cols[idx_in],
                ]
            # NaN cells (land/missing in the projected map) -> 0.0 to
            # match the training convention. Track how many.
            nan_mask = ~np.isfinite(ice_vals)
            n_nan = int(nan_mask.sum())
            counters["land_zero"] += n_nan
            ice_vals = np.where(nan_mask, 0.0, ice_vals).astype(np.float32)
            # Outside-grid points (very high southern latitudes from any
            # mis-filtered source row) are already 0.0 by construction.
            ice_vals = np.clip(ice_vals, 0.0, 1.0)

            # Replace the column. Drop the temp _doy.
            out_df = (
                df
                .drop("_doy")
                .with_columns(pl.Series("ice_conc", ice_vals, dtype=pl.Float32))
            )

            out_part_dir = out_voyage_store / mdir.name
            out_part_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_part_dir / part.name
            out_df.write_parquet(out_path, compression="zstd", statistics=True)
            counters["months_written"] += 1
            counters["rows_out"] += out_df.height

            if counters["rows_in"] // log_every_rows != (
                (counters["rows_in"] - df.height) // log_every_rows
            ):
                dt = max(time.time() - t0, 1e-6)
                rate = counters["rows_in"] / dt
                avg_ice = float(ice_vals.mean())
                print(
                    f"[swap_ice] {mdir.name}/{part.name}: "
                    f"rows_total={counters['rows_in']:,} "
                    f"({rate:,.0f} rows/s, avg projected ice = {avg_ice * 100:.1f}%)"
                )

    return counters


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, required=True,
                   help="Source voyage_points year=YYYY directory.")
    p.add_argument("--daily-ice", type=Path, required=True,
                   help="CMIP6 daily-ice .npz (from arctic_ais.climate.interp_daily).")
    p.add_argument("--dst", type=Path, required=True,
                   help="Destination voyage_points year=YYYY directory.")
    p.add_argument("--calendar-align", default="doy", choices=("doy",),
                   help="Calendar alignment policy (currently only 'doy').")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    counters = swap_ice_for_year(
        src_voyage_store=args.src,
        daily_ice_npz=args.daily_ice,
        out_voyage_store=args.dst,
        calendar_align=args.calendar_align,
    )
    print(
        f"[swap_ice] done. rows_in={counters['rows_in']:,} "
        f"rows_out={counters['rows_out']:,} "
        f"months_written={counters['months_written']} "
        f"land_zero={counters['land_zero']:,}"
    )


if __name__ == "__main__":
    main()
