"""CMIP6 bias correction against NSIDC observed climatology.

Sawada flagged this as required before any publishable comparison can be
drawn from the SSP5-8.5 projections we already generated for 2030 and
2050: raw CMIP6 sea-ice fields carry a model-specific bias against the
satellite record, and that bias must be removed pixel-by-pixel and month-
by-month before the projections are fed to the trajectory model as a
counterfactual.

Two methods implemented (both selectable via ``--method``):

Method A — **delta** (additive, the standard quick-look approach)
    For each pixel (i, j) and calendar month m:

        delta(i, j, m) = NSIDC_clim(i, j, m) - CMIP6_hist_clim(i, j, m)
        corrected(i, j, year, month) = raw(i, j, year, month) + delta(i, j, m)

    Output clipped to [0, 1] afterward. Cheap, well behaved, but does
    not preserve the projected variance — it just shifts the mean.

Method B — **quantile** (per-pixel-per-month empirical quantile mapping)
    For each (i, j, m) build the empirical CDF of CMIP6 historical
    monthly values and the empirical CDF of NSIDC observed monthly
    values across the reference period. Map each raw projected value
    through CMIP_CDF (-> quantile p) and then through inverse NSIDC_CDF
    (-> corrected value). Preserves higher-order moments at the cost of
    a more expensive build.

Reference period
----------------
Sawada suggested 1990-2014 for the reference, but we don't have that
long an NSIDC slice on disk (only 2011-2021 was downloaded for the
project). The compromise locked in this script:

* NSIDC reference period: **2011-2020** (full decade of overlap years).
* CMIP6 historical reference period: **2011-2014** by CMIP6 design.
  CMIP6's ``historical`` experiment ends at 2014-12 by convention
  (Eyring et al. 2016); the ``ssp585`` projections cover 2015-2100.

This 4-year overlap is short for a robust climatology — we extend the
CMIP6 reference window by additionally pulling 2015-2020 from the
matching SSP585 historical-overlap data (the early SSP years act as the
near-historical continuation). Both extensions are recorded in the
output netCDF/npz attributes so downstream consumers can audit it.

Concretely the script does, in order:

1. Build/cache a 12-monthly NSIDC climatology from
   ``data/sea_ice/raw/seaice_NH_YYYYMMDD.nc`` over the requested years.
   Cached at ``data/climate/bc_cache/nsidc_clim_<y0>_<y1>.npz``.

2. Pull the matching CMIP6 historical run for the same source_id/member
   on the same NSIDC grid. This reuses ``arctic_ais.climate.download``
   for the actual zarr access and ``arctic_ais.climate.regrid`` for the
   NSIDC regridding. The output is cached at
   ``data/climate/bc_cache/cmip6_hist_<src>_<mem>_<y0>_<y1>.npz``.

3. Build the bias-correction map (12 monthly deltas, or per-pixel-per-
   month quantile pair vectors) from those two climatologies.

4. Apply the correction to the regridded monthly projection
   (``data/climate/cmip6_regridded/...nsidc.nc``), then daily-interpolate
   using the existing ``interp_daily.interpolate_to_daily`` so the output
   shape matches the uncorrected daily npz consumed by the trajectory
   pipeline.

5. Save as ``data/climate/cmip6_corrected/siconc_<src>_<exp>_<mem>_<year>_<method>_daily.npz``.

CLI
---

::

    python -m arctic_ais.climate.bias_correct \\
        --method delta \\
        --year 2030 \\
        --reference-period 2011 2020 \\
        --projected-regridded data/climate/cmip6_regridded/siconc_MPI-ESM1-2-HR_ssp585_r1i1p1f1_2030_nsidc.nc \\
        --nsidc-dir data/sea_ice/raw \\
        --out data/climate/cmip6_corrected/

"""
from __future__ import annotations

import argparse
import calendar
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np

# Local imports — keep heavyweight ones (xarray, intake) inside functions
# so importing this module stays cheap.

PROJECT_ROOT = Path(r"D:\post_doc\arctic_ships")
DEFAULT_NSIDC_DIR = PROJECT_ROOT / "data" / "sea_ice" / "raw"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "climate" / "cmip6_corrected"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "climate" / "bc_cache"

# CMIP6 historical experiment officially ends at 2014-12. Pulling later
# years for the "historical" reference requires the ssp585 (or another)
# scenario run to extend.
CMIP6_HISTORICAL_END_YEAR = 2014

NH_NY, NH_NX = 448, 304  # NSIDC PSN25 NH grid


# ---------------------------------------------------------------------------
# 1. NSIDC monthly climatology builder
# ---------------------------------------------------------------------------

def _nsidc_path(year: int, month: int, day: int, nsidc_dir: Path) -> Path:
    return nsidc_dir / f"seaice_NH_{year}{month:02d}{day:02d}.nc"


def _load_nsidc_day(path: Path) -> Optional[np.ndarray]:
    """Read one NSIDC daily file as (448, 304) float32 in [0, 1] with NaN for missing."""
    import xarray as xr
    try:
        ds = xr.open_dataset(path)
    except (FileNotFoundError, OSError):
        return None
    try:
        arr = np.asarray(ds["cdr_seaice_conc"].values, dtype=np.float32).squeeze()
    except KeyError:
        ds.close()
        return None
    ds.close()
    if arr.shape != (NH_NY, NH_NX):
        return None
    # NSIDC encodes flag values >1 (land mask, missing, pole hole) as
    # 2.51, 2.52, 2.53, 2.54 in the raw float field. Anything outside
    # [0, 1] is NaN'd out.
    arr = np.where(np.isfinite(arr) & (arr >= 0.0) & (arr <= 1.0), arr, np.nan)
    return arr


def build_nsidc_climatology(
    year_start: int,
    year_end: int,
    nsidc_dir: Path = DEFAULT_NSIDC_DIR,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Build NSIDC monthly climatology over years [year_start, year_end] inclusive.

    Returns
    -------
    monthly_mean : float32 (12, 448, 304)
        Per-pixel monthly mean of NSIDC sea ice concentration.
    monthly_stack : float32 (12, N_years, 448, 304)
        Per-pixel monthly mean **per reference year** — used by the
        quantile-mapping method which needs the empirical sample, not
        just the mean.
    n_days_used : int
        Number of NSIDC daily files actually read (sanity check).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"nsidc_clim_{year_start}_{year_end}.npz"
    if use_cache and cache_path.exists():
        print(f"[bc] loading cached NSIDC climatology {cache_path}")
        z = np.load(cache_path)
        return (
            z["monthly_mean"].astype(np.float32),
            z["monthly_stack"].astype(np.float32),
            int(z["n_days_used"]),
        )

    years = list(range(year_start, year_end + 1))
    n_years = len(years)
    # Accumulators: sum and count per (month, year)
    month_sum = np.zeros((12, n_years, NH_NY, NH_NX), dtype=np.float64)
    month_cnt = np.zeros((12, n_years, NH_NY, NH_NX), dtype=np.int32)
    n_days_used = 0

    for yi, yr in enumerate(years):
        for m in range(1, 13):
            days_in_month = calendar.monthrange(yr, m)[1]
            for d in range(1, days_in_month + 1):
                p = _nsidc_path(yr, m, d, nsidc_dir)
                arr = _load_nsidc_day(p)
                if arr is None:
                    continue
                # Treat NaN as missing in this cell only.
                valid = np.isfinite(arr)
                np.add(month_sum[m - 1, yi], np.where(valid, arr, 0.0),
                       out=month_sum[m - 1, yi])
                month_cnt[m - 1, yi] += valid.astype(np.int32)
                n_days_used += 1
        print(f"[bc] NSIDC climatology: year {yr} done "
              f"(cumulative days={n_days_used})")

    # Per-year, per-month mean (keeps the year axis for QM).
    with np.errstate(invalid="ignore"):
        monthly_stack = np.where(
            month_cnt > 0, month_sum / np.maximum(month_cnt, 1), np.nan,
        ).astype(np.float32)

    # Climatology mean over years (ignoring NaN-years per pixel).
    monthly_mean = np.nanmean(monthly_stack, axis=1).astype(np.float32)

    np.savez_compressed(
        cache_path,
        monthly_mean=monthly_mean,
        monthly_stack=monthly_stack,
        n_days_used=np.int64(n_days_used),
        year_start=np.int32(year_start),
        year_end=np.int32(year_end),
    )
    print(f"[bc] wrote cache {cache_path} (n_days_used={n_days_used})")
    return monthly_mean, monthly_stack, n_days_used


# ---------------------------------------------------------------------------
# 2. CMIP6 historical climatology builder (Pangeo)
# ---------------------------------------------------------------------------

def _cmip6_hist_cache_path(
    source_id: str, member: str, year_start: int, year_end: int,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path:
    return cache_dir / (
        f"cmip6_hist_{source_id}_{member}_{year_start}_{year_end}.npz"
    )


def build_cmip6_hist_climatology(
    source_id: str,
    member: str,
    year_start: int,
    year_end: int,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, list[int]]:
    """Build CMIP6 historical (+ssp585 extension) climatology on NSIDC grid.

    CMIP6 ``historical`` ends at 2014-12. For years > 2014 we pull from
    ``ssp585`` for the same source/member (the SSPs start at 2015-01).
    Both runs are regridded onto NSIDC NH PSN25 25 km using the same
    nearest-neighbour scheme as the projection pipeline.

    Returns
    -------
    monthly_mean : float32 (12, 448, 304)
        Per-pixel monthly mean.
    monthly_stack : float32 (12, N_years, 448, 304)
        Per-(month, year) value (one snapshot per month per year).
    years_used : list[int]
        The years actually pulled (subset of [year_start, year_end]).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cmip6_hist_cache_path(source_id, member, year_start, year_end, cache_dir)
    if use_cache and cache_path.exists():
        print(f"[bc] loading cached CMIP6 historical climatology {cache_path}")
        z = np.load(cache_path)
        return (
            z["monthly_mean"].astype(np.float32),
            z["monthly_stack"].astype(np.float32),
            [int(y) for y in z["years_used"]],
        )

    import xarray as xr
    from arctic_ais.climate.download import (
        _build_search_query,
        _open_catalog,
        _resolve_zarr_url,
    )
    from arctic_ais.climate.regrid import (
        build_regridder,
        regrid_field,
        load_nsidc_grid_latlon,
    )

    # Resolve both zarr URLs (historical + ssp585 — we may need either).
    cat = _open_catalog()
    hist_zarr: Optional[str] = None
    ssp_zarr: Optional[str] = None
    if year_start <= CMIP6_HISTORICAL_END_YEAR:
        hist_query = _build_search_query(
            source_id=source_id, experiment="historical", member=member,
        )
        print(f"[bc] resolving CMIP6 historical zarr: {hist_query}")
        hist_zarr = _resolve_zarr_url(cat, hist_query)
    if year_end > CMIP6_HISTORICAL_END_YEAR:
        ssp_query = _build_search_query(
            source_id=source_id, experiment="ssp585", member=member,
        )
        print(f"[bc] resolving CMIP6 ssp585 zarr (for years > "
              f"{CMIP6_HISTORICAL_END_YEAR}): {ssp_query}")
        ssp_zarr = _resolve_zarr_url(cat, ssp_query)

    def _open_and_slice(zarr_url: str, y0: int, y1: int):
        ds = xr.open_zarr(zarr_url, consolidated=True, chunks="auto")
        sliced = ds.sel(time=slice(f"{y0}-01-01", f"{y1}-12-31"))
        rename_map = {}
        if "latitude" in sliced.coords:
            rename_map["latitude"] = "lat"
        if "longitude" in sliced.coords:
            rename_map["longitude"] = "lon"
        if rename_map:
            sliced = sliced.rename(rename_map)
        return sliced

    # Pull each chunk into memory. Native-grid (curvilinear j, i) months.
    raw_native_per_year: dict[int, np.ndarray] = {}
    cmip_lat = cmip_lon = None
    for split, zarr_url, y_lo, y_hi in [
        ("historical", hist_zarr,
         year_start,
         min(year_end, CMIP6_HISTORICAL_END_YEAR)),
        ("ssp585", ssp_zarr,
         max(year_start, CMIP6_HISTORICAL_END_YEAR + 1),
         year_end),
    ]:
        if zarr_url is None or y_lo > y_hi:
            continue
        print(f"[bc] opening {split} zarr {zarr_url}")
        sliced = _open_and_slice(zarr_url, y_lo, y_hi)
        if cmip_lat is None:
            cmip_lat = np.asarray(sliced["lat"].values)
            cmip_lon = np.asarray(sliced["lon"].values)
        print(f"[bc] loading {split} {y_lo}-{y_hi} siconc...")
        siconc = sliced["siconc"].load()           # (n_time, j, i)
        siconc_units = (siconc.attrs.get("units") or "").lower()
        arr = np.asarray(siconc.values, dtype=np.float32)
        if "%" in siconc_units or "percent" in siconc_units or np.nanmax(arr) > 1.5:
            arr = arr / 100.0
        # Coerce flag/fill values and clip.
        arr = np.where(np.isfinite(arr) & (arr <= 1.5), arr, np.nan)
        arr = np.clip(arr, 0.0, 1.0)
        times = np.asarray(sliced["time"].values)
        sliced.close()

        # Bin into (year, month) buckets.
        for t_idx, t in enumerate(times):
            t_py = (np.datetime64(t, "M").astype("datetime64[M]"))
            # Extract year and month.
            ym = str(t_py)   # 'YYYY-MM'
            y, m = int(ym[:4]), int(ym[5:7])
            if y < year_start or y > year_end:
                continue
            if y not in raw_native_per_year:
                raw_native_per_year[y] = np.full(
                    (12,) + arr.shape[1:], np.nan, dtype=np.float32,
                )
            raw_native_per_year[y][m - 1] = arr[t_idx]

    if not raw_native_per_year:
        raise RuntimeError(
            f"No CMIP6 monthly data assembled for {source_id}/{member} "
            f"over {year_start}-{year_end}. Check Pangeo catalog access."
        )

    # Regrid every (year, month) to NSIDC NH 448x304 using a single
    # KDTree (the native grid is invariant across years).
    nsidc_lat, nsidc_lon = load_nsidc_grid_latlon()
    print(f"[bc] building NN regridder ({cmip_lat.shape} -> "
          f"{nsidc_lat.shape})...")
    indices = build_regridder(
        cmip_lat, cmip_lon, nsidc_lat, nsidc_lon, only_northern=True,
    )

    years_used = sorted(raw_native_per_year.keys())
    n_years = len(years_used)
    monthly_stack = np.full((12, n_years, NH_NY, NH_NX), np.nan, dtype=np.float32)
    for yi, y in enumerate(years_used):
        per_year = raw_native_per_year[y]
        for m in range(12):
            snap = per_year[m]
            if not np.isfinite(snap).any():
                continue
            monthly_stack[m, yi] = regrid_field(snap, indices, (NH_NY, NH_NX)).astype(np.float32)
        print(f"[bc] CMIP6 hist regridded year {y}")

    monthly_mean = np.nanmean(monthly_stack, axis=1).astype(np.float32)

    np.savez_compressed(
        cache_path,
        monthly_mean=monthly_mean,
        monthly_stack=monthly_stack,
        years_used=np.array(years_used, dtype=np.int32),
        source_id=np.array([source_id]),
        member=np.array([member]),
    )
    print(f"[bc] wrote cache {cache_path}")
    return monthly_mean, monthly_stack, years_used


# ---------------------------------------------------------------------------
# 3. Bias correction methods
# ---------------------------------------------------------------------------

def delta_correct_monthly(
    raw_monthly: np.ndarray,             # (12, 448, 304) raw projection
    nsidc_monthly_mean: np.ndarray,      # (12, 448, 304)
    cmip6_hist_monthly_mean: np.ndarray, # (12, 448, 304)
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply per-(pixel, month) additive delta correction.

    Returns (corrected_monthly, delta_map). Both float32 (12, 448, 304).
    """
    if (raw_monthly.shape != nsidc_monthly_mean.shape
            or raw_monthly.shape != cmip6_hist_monthly_mean.shape):
        raise ValueError(
            f"shape mismatch: raw={raw_monthly.shape}, "
            f"nsidc={nsidc_monthly_mean.shape}, "
            f"cmip6_hist={cmip6_hist_monthly_mean.shape}"
        )
    delta = (nsidc_monthly_mean - cmip6_hist_monthly_mean).astype(np.float32)
    corrected = raw_monthly + delta
    corrected = np.clip(corrected, 0.0, 1.0)
    # Preserve NaN where the raw projection was NaN (land/missing cells).
    corrected = np.where(np.isfinite(raw_monthly), corrected, np.nan).astype(np.float32)
    return corrected, delta


def quantile_correct_monthly(
    raw_monthly: np.ndarray,             # (12, 448, 304) raw projection
    nsidc_monthly_stack: np.ndarray,     # (12, N_years_obs, 448, 304)
    cmip6_hist_monthly_stack: np.ndarray, # (12, N_years_cm,  448, 304)
    *,
    n_quantiles: int = 21,
) -> np.ndarray:
    """Per-(pixel, month) empirical quantile mapping correction.

    For each pixel (i, j) and month m:

        u = empirical_CDF_cmip(raw_value)  # interpolated rank in [0, 1]
        corrected_value = empirical_quantile_nsidc(u)

    This implementation builds a small (n_quantiles) lookup table per
    (pixel, month) instead of carrying both raw stacks around at full
    resolution — much faster for the per-pixel inner loop, and accurate
    for our short reference windows (4-10 years) which only yield
    4-10 sample points per pixel anyway.

    Parameters
    ----------
    raw_monthly : (12, 448, 304)
        Raw projection monthly fields (one year).
    nsidc_monthly_stack : (12, N_obs, 448, 304)
        NSIDC per-(month, year) values across the reference period.
    cmip6_hist_monthly_stack : (12, N_cm, 448, 304)
        CMIP6 historical per-(month, year) values across the reference
        period.
    n_quantiles : int
        Number of evenly spaced quantile breakpoints used for the
        mapping. Default 21 -> percentiles 0, 5, 10, ..., 100.

    Returns
    -------
    corrected_monthly : float32 (12, 448, 304), clipped to [0, 1].
    """
    if raw_monthly.shape != (12, NH_NY, NH_NX):
        raise ValueError(f"raw_monthly shape {raw_monthly.shape} != (12, {NH_NY}, {NH_NX})")
    if nsidc_monthly_stack.shape[0] != 12 or cmip6_hist_monthly_stack.shape[0] != 12:
        raise ValueError("stacks must have 12 in axis 0")

    probs = np.linspace(0.0, 1.0, n_quantiles, dtype=np.float64)
    corrected = np.empty_like(raw_monthly, dtype=np.float32)

    eps = 1e-9
    for m in range(12):
        raw_m = raw_monthly[m]                          # (Y, X)
        obs_m = nsidc_monthly_stack[m]                  # (No, Y, X)
        cm_m = cmip6_hist_monthly_stack[m]              # (Nc, Y, X)

        # Compute quantile breakpoints per pixel (along year axis).
        # nanquantile handles NaN-years cleanly.
        with np.errstate(invalid="ignore"):
            obs_q = np.nanquantile(obs_m, probs, axis=0)   # (Q, Y, X)
            cm_q = np.nanquantile(cm_m, probs, axis=0)     # (Q, Y, X)

        Y, X = raw_m.shape
        raw_flat = raw_m.reshape(-1).astype(np.float64)            # (P,)
        cm_q_flat = cm_q.reshape(n_quantiles, -1).astype(np.float64)   # (Q, P)
        obs_q_flat = obs_q.reshape(n_quantiles, -1).astype(np.float64) # (Q, P)
        P = raw_flat.size
        out_flat = np.full(P, np.nan, dtype=np.float64)

        # Per-pixel NaN handling: any quantile NaN at a pixel means we
        # cannot map there. Treat such pixels as "pass-through" (output =
        # raw value clipped to [0, 1]).
        cm_q_nan = ~np.isfinite(cm_q_flat)                 # (Q, P)
        obs_q_nan = ~np.isfinite(obs_q_flat)
        pixel_bad = (cm_q_nan.any(axis=0) | obs_q_nan.any(axis=0))   # (P,)
        pixel_raw_nan = ~np.isfinite(raw_flat)

        # Enforce strict monotonicity on cm_q along the quantile axis so
        # the inverse lookup is well-defined. For each pixel column,
        # accumulate maximum then add a tiny epsilon-times-rank to break
        # exact ties — vectorised cumulative-max + ramp.
        cm_q_mono = np.maximum.accumulate(cm_q_flat, axis=0)         # (Q, P)
        bump = (np.arange(n_quantiles, dtype=np.float64)
                .reshape(-1, 1) * eps)                              # (Q, 1)
        cm_q_mono = cm_q_mono + bump

        # Vectorised inverse CDF lookup.
        # For each pixel p with raw value v_p, find rank r in [0, Q-1]
        # such that cm_q_mono[r, p] is just below v_p; then linearly
        # interpolate between (cm_q_mono[r], obs_q_flat[r]) and
        # (cm_q_mono[r+1], obs_q_flat[r+1]).
        # Implement with searchsorted-per-column via a loop over the Q
        # dimension; cheaper than a Python pixel loop.
        # Equivalent: for each p, idx = sum(cm_q_mono[:, p] <= v_p) - 1.
        idx_int = (cm_q_mono <= raw_flat[None, :]).sum(axis=0) - 1   # (P,)
        idx_int = np.clip(idx_int, 0, n_quantiles - 2)
        rows = np.arange(P)
        x0 = cm_q_mono[idx_int, rows]
        x1 = cm_q_mono[idx_int + 1, rows]
        y0 = obs_q_flat[idx_int, rows]
        y1 = obs_q_flat[idx_int + 1, rows]
        # Linear interp. Where x1 == x0 (degenerate), output y0.
        denom = x1 - x0
        with np.errstate(invalid="ignore", divide="ignore"):
            alpha = np.where(denom > 0, (raw_flat - x0) / denom, 0.0)
        # Clamp alpha to [0, 1] — beyond-range values are pinned to the
        # endpoint of the observed CDF (standard QM convention).
        np.clip(alpha, 0.0, 1.0, out=alpha)
        out = (1.0 - alpha) * y0 + alpha * y1

        # Pixels with insufficient breakpoints: pass through raw.
        out = np.where(pixel_bad, raw_flat, out)
        # Pixels where raw is NaN: keep NaN.
        out = np.where(pixel_raw_nan, np.nan, out)

        corrected[m] = out.reshape(Y, X).astype(np.float32)

        print(f"[bc] quantile mapping: month {m + 1:02d} done")

    corrected = np.clip(corrected, 0.0, 1.0)
    # Preserve NaN where raw was NaN.
    corrected = np.where(np.isfinite(raw_monthly), corrected, np.nan).astype(np.float32)
    return corrected


# ---------------------------------------------------------------------------
# 4. Top-level driver
# ---------------------------------------------------------------------------

@dataclass
class BiasCorrectionResult:
    method: str
    year: int
    corrected_monthly: np.ndarray         # (12, Y, X)
    daily_dates: np.ndarray               # (N,)
    daily_ice: np.ndarray                 # (N, Y, X)
    delta_map: Optional[np.ndarray]       # (12, Y, X) — delta method only
    reference_period_nsidc: Tuple[int, int]
    reference_period_cmip6: Tuple[int, int]
    n_nsidc_days_used: int
    cmip6_years_used: list[int]
    nsidc_monthly_mean: np.ndarray
    cmip6_hist_monthly_mean: np.ndarray
    raw_monthly: np.ndarray


def run_bias_correction(
    *,
    method: str,
    projected_regridded_nc: Path,
    year: int,
    nsidc_year_start: int,
    nsidc_year_end: int,
    source_id: str,
    member: str,
    nsidc_dir: Path = DEFAULT_NSIDC_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> BiasCorrectionResult:
    """End-to-end bias correction for one year's regridded projection.

    See module docstring for the policy on the CMIP6 historical
    reference period (clamped at 2014 by CMIP6 design and extended into
    ssp585 if the requested range goes beyond).
    """
    import xarray as xr
    from arctic_ais.climate.interp_daily import interpolate_to_daily

    # --- 1. NSIDC climatology ----------------------------------------------
    print(f"[bc] === NSIDC climatology {nsidc_year_start}-{nsidc_year_end} ===")
    nsidc_mean, nsidc_stack, n_days_used = build_nsidc_climatology(
        nsidc_year_start, nsidc_year_end, nsidc_dir,
        cache_dir=cache_dir, use_cache=use_cache,
    )

    # --- 2. CMIP6 historical climatology (potentially extended via ssp585) -
    # Use the same window the user requested — that's the cleanest scientific
    # comparison even if it requires the ssp585 extension above 2014.
    print(f"[bc] === CMIP6 historical climatology {nsidc_year_start}-"
          f"{nsidc_year_end} ({source_id}, {member}) ===")
    cmip6_mean, cmip6_stack, cmip6_years_used = build_cmip6_hist_climatology(
        source_id, member, nsidc_year_start, nsidc_year_end,
        cache_dir=cache_dir, use_cache=use_cache,
    )

    # --- 3. Load raw projected monthly field --------------------------------
    print(f"[bc] reading raw projection {projected_regridded_nc}")
    ds = xr.open_dataset(projected_regridded_nc)
    raw_monthly = np.asarray(ds["siconc"].values, dtype=np.float32)
    ds.close()
    if raw_monthly.shape != (12, NH_NY, NH_NX):
        raise ValueError(
            f"projection {projected_regridded_nc} has shape "
            f"{raw_monthly.shape}; expected (12, {NH_NY}, {NH_NX})."
        )

    # --- 4. Apply correction -----------------------------------------------
    delta_map: Optional[np.ndarray] = None
    if method == "delta":
        corrected_monthly, delta_map = delta_correct_monthly(
            raw_monthly, nsidc_mean, cmip6_mean,
        )
    elif method == "quantile":
        corrected_monthly = quantile_correct_monthly(
            raw_monthly, nsidc_stack, cmip6_stack,
        )
    else:
        raise ValueError(f"unknown method {method!r}")

    # Preserve raw-projection NaN footprint (land/missing) — clip already
    # handled the [0, 1] range.

    # --- 5. Daily interpolation --------------------------------------------
    print(f"[bc] interpolating to daily for {year} ...")
    dates_int, daily = interpolate_to_daily(corrected_monthly, year)

    return BiasCorrectionResult(
        method=method,
        year=year,
        corrected_monthly=corrected_monthly,
        daily_dates=dates_int,
        daily_ice=daily,
        delta_map=delta_map,
        reference_period_nsidc=(nsidc_year_start, nsidc_year_end),
        reference_period_cmip6=(min(cmip6_years_used), max(cmip6_years_used))
            if cmip6_years_used else (nsidc_year_start, nsidc_year_end),
        n_nsidc_days_used=n_days_used,
        cmip6_years_used=cmip6_years_used,
        nsidc_monthly_mean=nsidc_mean,
        cmip6_hist_monthly_mean=cmip6_mean,
        raw_monthly=raw_monthly,
    )


def save_result_npz(
    res: BiasCorrectionResult,
    *,
    source_id: str,
    experiment: str,
    member: str,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> Path:
    """Write the daily corrected output mirroring the cmip6_daily npz layout."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (
        f"siconc_{source_id}_{experiment}_{member}_{res.year}_{res.method}_daily.npz"
    )
    np.savez_compressed(
        out_path,
        dates=res.daily_dates,
        ice=res.daily_ice,
        method=np.array([res.method]),
        reference_period_nsidc=np.array(res.reference_period_nsidc, dtype=np.int32),
        reference_period_cmip6=np.array(res.reference_period_cmip6, dtype=np.int32),
        cmip6_years_used=np.array(res.cmip6_years_used, dtype=np.int32),
        n_nsidc_days_used=np.int64(res.n_nsidc_days_used),
    )
    print(
        f"[bc] wrote {out_path} "
        f"(N_days={len(res.daily_dates)}, "
        f"size={out_path.stat().st_size / 1e6:.1f} MB)"
    )
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CMIP6 bias correction against NSIDC observed climatology."
    )
    p.add_argument("--method", choices=["delta", "quantile"], required=True,
                   help="Bias correction method.")
    p.add_argument("--year", type=int, required=True,
                   help="Calendar year of the projected ice to correct (e.g. 2030).")
    p.add_argument("--reference-period", nargs=2, type=int,
                   metavar=("Y0", "Y1"),
                   default=[2011, 2020],
                   help="NSIDC/CMIP6 reference window, inclusive (default 2011 2020).")
    p.add_argument("--projected-regridded", type=Path, required=True,
                   help="Input regridded monthly netCDF of the projection year.")
    p.add_argument("--nsidc-dir", type=Path, default=DEFAULT_NSIDC_DIR,
                   help=f"Directory of NSIDC daily files (default {DEFAULT_NSIDC_DIR}).")
    p.add_argument("--source-id", default="MPI-ESM1-2-HR",
                   help="CMIP6 source_id (default MPI-ESM1-2-HR).")
    p.add_argument("--member", default="r1i1p1f1",
                   help="CMIP6 member_id (default r1i1p1f1).")
    p.add_argument("--experiment", default="ssp585",
                   help="CMIP6 experiment_id for naming the output (default ssp585).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,
                   help=f"Output directory for corrected .npz (default {DEFAULT_OUT_DIR}).")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR,
                   help=f"Cache directory for climatologies (default {DEFAULT_CACHE_DIR}).")
    p.add_argument("--no-cache", action="store_true",
                   help="Ignore cached climatologies and rebuild from scratch.")
    p.add_argument("--cmip6-historical-pangeo", action="store_true",
                   help=(
                       "Compatibility flag; the historical climatology is "
                       "always pulled from Pangeo. Provided for the documented "
                       "CLI shape; safe to omit."
                   ))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    nsidc_y0, nsidc_y1 = int(args.reference_period[0]), int(args.reference_period[1])
    if nsidc_y1 < nsidc_y0:
        raise SystemExit(f"--reference-period {nsidc_y0} {nsidc_y1}: y1 < y0")

    res = run_bias_correction(
        method=args.method,
        projected_regridded_nc=Path(args.projected_regridded),
        year=int(args.year),
        nsidc_year_start=nsidc_y0,
        nsidc_year_end=nsidc_y1,
        source_id=args.source_id,
        member=args.member,
        nsidc_dir=Path(args.nsidc_dir),
        cache_dir=Path(args.cache_dir),
        use_cache=not args.no_cache,
    )
    out_path = save_result_npz(
        res, source_id=args.source_id, experiment=args.experiment,
        member=args.member, out_dir=Path(args.out),
    )

    # Tiny QC printout — does the corrected daily npz look sane?
    daily = res.daily_ice
    print(
        f"[bc] daily corrected ice stats: "
        f"min={np.nanmin(daily):.3f} max={np.nanmax(daily):.3f} "
        f"mean={np.nanmean(daily):.3f} nan_frac={np.isnan(daily).mean():.3f}"
    )
    print(f"[bc] done. wrote {out_path}")


if __name__ == "__main__":
    main()
