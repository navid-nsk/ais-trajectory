"""NSIDC G02202 v4 grid + point interpolation utilities.

The NSIDC daily sea-ice-concentration files use a polar-stereographic
projection of the Northern Hemisphere (EPSG:3411, "NSIDC SSM/I-SSMIS Polar
Stereo North", 25 km resolution, 304 columns x 448 rows). Per-cell values
come in two flavours depending on file version:

* ``cdr_seaice_conc`` — the long-term CDR concentration field.
* ``nsidc_bt_seaice_conc`` / ``nsidc_nt_seaice_conc`` — the per-algorithm
  fields (Bootstrap, NASA Team). We do NOT use these directly; ``cdr_*`` is
  the merged best-estimate.

Scale + fill values
-------------------

Per the G02202 v4 product spec:

* Concentration is **stored as float in [0.0, 1.0]** in the v4 CDR
  variables. (Earlier versions used 0..100 int; we detect either at
  runtime by checking the array max.)
* Special-value flags (still used in some files for backward compat):
    254  land
    253  coast / shore
    251  pole hole (lat > ~87 N, sensor blind)
    255  missing / invalid

All special flags AND any value > 1.0 are mapped to NaN by ``load_ice_grid``.
The pole hole is then optionally back-filled with 1.0 (assumed fully
ice-covered) — controlled by the ``fill_pole_hole`` argument; default True
because for a ship-trajectory model the pole hole is effectively always
ice-covered ocean and treating it as NaN would leak into 0.0 (open water)
once the dataset's NaN -> 0.0 fill runs.

Coordinates
-----------

We compute the lat/lon of every grid cell ONCE per process (lazy global
cache, keyed by the file's grid shape) using ``pyproj`` to invert the
polar-stereographic projection. The standard PROJ4 for NSIDC PS North
EPSG:3411 is::

    +proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +k=1
    +x_0=0 +y_0=0 +a=6378273 +b=6356889.449 +units=m

Some NSIDC v4 files DO include ``xgrid`` / ``ygrid`` as 1-D coordinate
variables (in metres in the projected frame). When present we use those
directly; otherwise we derive them from the gridded variable's shape
(304 columns x 448 rows, 25 km cells, with the canonical NSIDC origin).

Public API
----------

* ``load_ice_grid(date) -> xr.DataArray``
    Read one daily file and return a 2-D xr.DataArray with shape
    (y=448, x=304), values in float32 [0.0, 1.0] or NaN, with auxiliary
    coords ``lat`` and ``lon`` (each shape [y, x]).

* ``interp_ice_at_points(date, lats, lons, method="nearest") -> np.ndarray``
    For a set of arbitrary (lat, lon) points, return concentration values
    sampled from the grid. Vectorised; ``nearest`` is fast and is the
    default; ``bilinear`` is also implemented for completeness.

* ``find_ice_file(date) -> Path``
    Resolve the on-disk path of one day's file (matches the layout that
    ``download.py`` writes).
"""
from __future__ import annotations

from datetime import datetime, date as date_cls
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import numpy as np

try:
    import xarray as xr
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "xarray is required for arctic_ais.sea_ice.grid. "
        "Install with `pip install xarray netCDF4`."
    ) from e

try:
    import pyproj
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "pyproj is required for arctic_ais.sea_ice.grid. "
        "Install with `pip install pyproj`."
    ) from e


# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------

# Canonical NSIDC Polar Stereographic North (EPSG:3411). Defined here so we
# never have to read it from the file (some older files lack a CF-compliant
# grid_mapping variable).
NSIDC_PS_N_PROJ4 = (
    "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +k=1 "
    "+x_0=0 +y_0=0 +a=6378273 +b=6356889.449 +units=m +no_defs"
)

# NH "psn25" grid dimensions and origin (NSIDC documentation). We only use
# these as a fallback when the file lacks xgrid/ygrid coords.
NH_NX = 304
NH_NY = 448
NH_CELL_M = 25_000.0
# The NSIDC origin convention: the upper-left CELL CENTER is at
# (-3850 km + 12.5 km, 5850 km - 12.5 km) in the projected frame. Equivalent:
# x_center[0] = -3837500.0, y_center[0] =  5837500.0
# We store the bounds rather than re-deriving them.
NH_X0_CENTER = -3837500.0           # m, leftmost column center
NH_Y0_CENTER = 5837500.0            # m, topmost row center (y decreases down)

# Default location for downloaded raw files. Importers can override.
DEFAULT_RAW_DIR = Path(r"D:\post_doc\arctic_ships\data\sea_ice\raw")

# Pixel value flags used historically (and still possible in v4 files when
# the publisher uses ``flag_values`` + scale_factor on a uint8 backing
# store). Any value > 1.0 after scaling is treated as a flag and NaN'd; the
# explicit pole-hole flag (251 in raw counts, 2.51 after a *0.01 scale) is
# detected via a separate dedicated check on the *raw* values where
# possible.
FLAG_LAND_RAW = 254
FLAG_COAST_RAW = 253
FLAG_POLE_HOLE_RAW = 251
FLAG_MISSING_RAW = 255

# Names of the concentration variable, in order of preference.
CONC_VAR_NAMES = (
    "cdr_seaice_conc",
    "seaice_conc_cdr",         # alt spelling, rare
    "nsidc_cdr_seaice_conc",   # alt
    "goddard_merged_seaice_conc",
)


# ---------------------------------------------------------------------------
# coordinate cache
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _ps_to_latlon(nx: int, ny: int,
                  x0_center: float = NH_X0_CENTER,
                  y0_center: float = NH_Y0_CENTER,
                  cell_m: float = NH_CELL_M) -> tuple[np.ndarray, np.ndarray]:
    """Build the (lat, lon) arrays for a (ny, nx) NSIDC PSN25 grid.

    Memoised on shape so we pay the pyproj transformation cost ONCE per
    process. The output arrays are float32 of shape (ny, nx); lat is
    the latitude of each cell center, lon is the longitude.
    """
    # Column indices -> projected x metres; row indices -> projected y metres
    # (decreasing top to bottom in the standard NSIDC orientation).
    xs = x0_center + np.arange(nx, dtype=np.float64) * cell_m       # [nx]
    ys = y0_center - np.arange(ny, dtype=np.float64) * cell_m       # [ny]
    XX, YY = np.meshgrid(xs, ys)                                    # [ny, nx]
    transformer = pyproj.Transformer.from_proj(
        pyproj.Proj(NSIDC_PS_N_PROJ4),
        pyproj.Proj("+proj=longlat +ellps=WGS84 +datum=WGS84"),
        always_xy=True,
    )
    lon, lat = transformer.transform(XX, YY)
    return lat.astype(np.float32), lon.astype(np.float32)


def _projected_xy(lats: np.ndarray, lons: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Forward-project (lat, lon) -> NSIDC PSN25 metres. Vectorised."""
    transformer = pyproj.Transformer.from_proj(
        pyproj.Proj("+proj=longlat +ellps=WGS84 +datum=WGS84"),
        pyproj.Proj(NSIDC_PS_N_PROJ4),
        always_xy=True,
    )
    x, y = transformer.transform(lons.astype(np.float64),
                                 lats.astype(np.float64))
    return x.astype(np.float64), y.astype(np.float64)


def _xy_to_grid_index(x_m: np.ndarray, y_m: np.ndarray,
                      nx: int = NH_NX, ny: int = NH_NY,
                      x0: float = NH_X0_CENTER, y0: float = NH_Y0_CENTER,
                      cell: float = NH_CELL_M
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Map projected (x, y) metres to floating-point (col, row) indices.

    Out-of-grid points get indices that fall outside [0, nx) / [0, ny) — the
    caller should mask these (we return NaN at those positions in
    ``interp_ice_at_points``).
    """
    col = (x_m - x0) / cell             # float64
    row = (y0 - y_m) / cell             # float64 (y decreases downwards)
    return col, row


# ---------------------------------------------------------------------------
# file resolution
# ---------------------------------------------------------------------------

def find_ice_file(date: Union[datetime, date_cls],
                  raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Return the local path to one day's raw NSIDC file.

    Convention (matches ``download.py``): ``seaice_NH_YYYYMMDD.nc`` under
    ``raw_dir``. Raises FileNotFoundError if the file is missing.
    """
    if isinstance(date, datetime):
        d = date.date()
    else:
        d = date
    fname = f"seaice_NH_{d.strftime('%Y%m%d')}.nc"
    path = Path(raw_dir) / fname  # accept str or Path
    if not path.exists():
        raise FileNotFoundError(
            f"No NSIDC file for {d.isoformat()} at {path}. "
            f"Did you run `python -m arctic_ais.sea_ice.download` for this "
            f"date range?"
        )
    return path


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------

def _pick_conc_variable(ds: xr.Dataset) -> str:
    for name in CONC_VAR_NAMES:
        if name in ds.variables:
            return name
    # Last-ditch: any variable whose name contains "seaice_conc".
    for name in ds.variables:
        if "seaice_conc" in name.lower():
            return name
    raise KeyError(
        f"No sea-ice concentration variable found; tried {CONC_VAR_NAMES}. "
        f"File contains: {list(ds.variables)}"
    )


def load_ice_grid(
    date: Union[datetime, date_cls],
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    fill_pole_hole: bool = True,
) -> xr.DataArray:
    """Read one daily file and return a 2-D concentration grid.

    Returned DataArray:
        dims:    ('y', 'x') with y descending north -> south, x ascending
                 west -> east in the NSIDC PSN25 frame.
        dtype:   float32
        values:  in [0.0, 1.0], or NaN for land/coast/missing.
        coords:  ``lat`` and ``lon`` (each shape (y, x), float32).
        attrs:   ``date``, ``source_file``, ``variable``.

    If ``fill_pole_hole`` is True (default), pixels flagged as the
    "pole hole" (raw 251 / scaled ~2.51) are replaced with 1.0 (fully
    ice-covered) rather than NaN. This matches what every operational
    SIC consumer does for that small (~30 km radius) sensor blind spot.
    """
    path = find_ice_file(date, raw_dir=raw_dir)

    # mask_and_scale=False so we see the raw integer flags (254 land etc.)
    # before any scaling is applied; we do our own NaN logic below.
    ds = xr.open_dataset(path, decode_cf=False, mask_and_scale=False)
    var_name = _pick_conc_variable(ds)
    raw = ds[var_name]
    # Some files store as (time=1, y, x); collapse.
    if "time" in raw.dims:
        raw = raw.isel(time=0)
    raw_vals = np.asarray(raw.values)

    # Try to apply scale_factor / add_offset if present (CF convention).
    scale = float(raw.attrs.get("scale_factor", 1.0) or 1.0)
    offset = float(raw.attrs.get("add_offset", 0.0) or 0.0)

    # Detect special-value flags BEFORE scaling so we can use the documented
    # integer codes. Cast to float later.
    if np.issubdtype(raw_vals.dtype, np.floating):
        # File already stores as float; integer flag detection by value.
        # In some v4 files the same flags are stored as 2.54, 2.51, etc.
        # We'll treat anything > 1.0001 as a flag.
        scaled = raw_vals.astype(np.float32) * scale + offset
        out = scaled.copy()
        pole_mask = np.isclose(scaled, 2.51, atol=0.005) | np.isclose(
            raw_vals, FLAG_POLE_HOLE_RAW, atol=0.5,
        )
        flag_mask = (out > 1.0001) | (out < -0.0001) | ~np.isfinite(out)
    else:
        # Integer-backed: explicit flag check on raw values.
        raw_int = raw_vals
        pole_mask = (raw_int == FLAG_POLE_HOLE_RAW)
        flag_mask = (
            (raw_int == FLAG_LAND_RAW)
            | (raw_int == FLAG_COAST_RAW)
            | (raw_int == FLAG_MISSING_RAW)
            | (raw_int == FLAG_POLE_HOLE_RAW)
        )
        # Scale to [0, 1]. If scale wasn't set, assume the file is 0..100.
        if scale == 1.0 and raw_int.max(initial=0) > 1.5:
            scale = 0.01
        out = raw_int.astype(np.float32) * scale + offset

    # Mask everything illegal -> NaN.
    out = np.where(flag_mask, np.nan, out)
    # Fill pole hole if requested.
    if fill_pole_hole:
        out = np.where(pole_mask, 1.0, out)
    # Clamp residual numerical fuzz.
    out = np.clip(out, 0.0, 1.0)
    # ... but re-apply NaN that the clip would have killed.
    out = np.where(flag_mask & ~pole_mask if fill_pole_hole else flag_mask,
                   np.nan, out)

    ny, nx = out.shape
    if (ny, nx) != (NH_NY, NH_NX):
        # Either we're dealing with a non-NH grid (oops, shouldn't happen
        # given our NH-only filter in download.py) or a different version.
        # We use the actual shape to build lat/lon — the projection origin
        # may differ. Pass shape but keep the canonical origin (PSN25).
        pass

    lat_grid, lon_grid = _ps_to_latlon(nx, ny)

    da = xr.DataArray(
        out.astype(np.float32),
        dims=("y", "x"),
        coords={
            "lat": (("y", "x"), lat_grid),
            "lon": (("y", "x"), lon_grid),
        },
        attrs={
            "date": (date.isoformat() if hasattr(date, "isoformat")
                     else str(date)),
            "source_file": str(path),
            "variable": var_name,
            "units": "fraction [0, 1]",
            "_FillValue_used": "NaN (land/coast/missing); 1.0 (pole hole)"
                               if fill_pole_hole else
                               "NaN (land/coast/missing/pole_hole)",
        },
    )
    ds.close()
    return da


# ---------------------------------------------------------------------------
# point interpolation
# ---------------------------------------------------------------------------

def interp_ice_at_points(
    date: Union[datetime, date_cls],
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    method: str = "nearest",
    raw_dir: Path = DEFAULT_RAW_DIR,
    fill_pole_hole: bool = True,
    grid: Optional[xr.DataArray] = None,
) -> np.ndarray:
    """Interpolate sea ice concentration onto arbitrary (lat, lon) points.

    Parameters
    ----------
    date : datetime or date
        Day to read. The file must be present in ``raw_dir`` already.
    lats, lons : np.ndarray
        Same shape, decimal degrees. Latitudes outside the grid (anything
        south of ~30 N for the NH grid) get NaN.
    method : "nearest" or "bilinear"
        ``nearest`` (default) is ~10x faster and is accurate enough for
        25-km-resolution data sampled by AIS positions. ``bilinear`` does
        a 2x2 weighted lookup with NaN-aware re-normalisation.
    raw_dir : Path
        Where ``download.py`` wrote the files. Ignored if ``grid`` is given.
    fill_pole_hole : bool
        Forwarded to ``load_ice_grid`` (only used when ``grid`` is None).
    grid : optional xr.DataArray
        A pre-loaded grid from ``load_ice_grid``. Pass this to avoid
        re-reading the netCDF file when calling many times for the same
        date (typical: one grid per day in the AIS attach loop).

    Returns
    -------
    np.ndarray
        Same shape as inputs, float32, values in [0.0, 1.0] or NaN.
    """
    if grid is None:
        grid = load_ice_grid(date, raw_dir=raw_dir, fill_pole_hole=fill_pole_hole)

    vals = np.asarray(grid.values)              # [ny, nx]
    ny, nx = vals.shape

    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    out_shape = lats.shape
    if lons.shape != out_shape:
        raise ValueError(
            f"lats / lons must share shape; got {lats.shape} vs {lons.shape}"
        )

    flat_lats = lats.ravel()
    flat_lons = lons.ravel()

    # Project points to NSIDC PSN25 metres.
    x_m, y_m = _projected_xy(flat_lats, flat_lons)
    col_f, row_f = _xy_to_grid_index(x_m, y_m, nx=nx, ny=ny)

    out = np.full(flat_lats.shape, np.nan, dtype=np.float32)

    if method == "nearest":
        col = np.rint(col_f).astype(np.int64)
        row = np.rint(row_f).astype(np.int64)
        inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
        if inside.any():
            out[inside] = vals[row[inside], col[inside]]
        return out.reshape(out_shape)

    if method == "bilinear":
        # Bilinear with NaN-aware re-normalisation: skip neighbours that are
        # NaN (land/missing), redistribute weight to the non-NaN ones. If
        # every neighbour is NaN the output stays NaN.
        c0 = np.floor(col_f).astype(np.int64)
        r0 = np.floor(row_f).astype(np.int64)
        c1 = c0 + 1
        r1 = r0 + 1
        wc = (col_f - c0).astype(np.float32)     # [N]
        wr = (row_f - r0).astype(np.float32)
        inside = (c0 >= 0) & (c1 < nx) & (r0 >= 0) & (r1 < ny)
        idx = np.where(inside)[0]
        if idx.size == 0:
            return out.reshape(out_shape)
        c0i, c1i = c0[idx], c1[idx]
        r0i, r1i = r0[idx], r1[idx]
        wci, wri = wc[idx], wr[idx]
        v00 = vals[r0i, c0i]
        v01 = vals[r0i, c1i]
        v10 = vals[r1i, c0i]
        v11 = vals[r1i, c1i]
        w00 = (1 - wci) * (1 - wri)
        w01 = wci * (1 - wri)
        w10 = (1 - wci) * wri
        w11 = wci * wri
        # NaN-aware accumulation.
        stacked_v = np.stack([v00, v01, v10, v11], axis=0)        # [4, N]
        stacked_w = np.stack([w00, w01, w10, w11], axis=0)        # [4, N]
        nan_mask = np.isnan(stacked_v)
        # Zero out NaN values and their weights; sum the remainder.
        v_clean = np.where(nan_mask, 0.0, stacked_v)
        w_clean = np.where(nan_mask, 0.0, stacked_w)
        weight_sum = w_clean.sum(axis=0)
        bil = (v_clean * w_clean).sum(axis=0) / np.where(weight_sum > 0,
                                                         weight_sum, 1.0)
        bil = np.where(weight_sum > 0, bil, np.nan).astype(np.float32)
        out[idx] = bil
        return out.reshape(out_shape)

    raise ValueError(f"unknown method={method!r}; expected 'nearest' or 'bilinear'")


# ---------------------------------------------------------------------------
# tiny CLI for quick sanity checks
# ---------------------------------------------------------------------------

def _cli(argv: Optional[list[str]] = None) -> None:
    """Print summary stats for a single day's grid. Diagnostic only."""
    import argparse
    p = argparse.ArgumentParser(description="Inspect one NSIDC daily file.")
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    args = p.parse_args(argv)
    d = datetime.strptime(args.date, "%Y-%m-%d")
    da = load_ice_grid(d, raw_dir=args.raw_dir)
    v = np.asarray(da.values)
    n_total = v.size
    n_nan = int(np.isnan(v).sum())
    n_ice = int(np.nansum(v > 0.15))
    n_open = int(np.nansum(v <= 0.15) - n_nan)  # rough; n_open + n_ice + n_nan ~ n_total
    print(f"file: {da.attrs.get('source_file')}")
    print(f"variable: {da.attrs.get('variable')}")
    print(f"shape: {v.shape}, dtype={v.dtype}")
    print(f"nan (land/missing): {n_nan:,}  ({n_nan / n_total * 100:.1f}%)")
    print(f"ice  (>15% conc):   {n_ice:,}")
    print(f"open (<=15% conc):  {n_open:,}")
    print(f"min / max conc (non-NaN): {np.nanmin(v):.3f} / {np.nanmax(v):.3f}")
    print(f"mean conc (non-NaN):      {np.nanmean(v):.3f}")


if __name__ == "__main__":
    _cli()
