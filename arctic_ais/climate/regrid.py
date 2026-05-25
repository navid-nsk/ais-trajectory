"""Regrid CMIP6 monthly sea ice onto NSIDC's 448x304 polar-stereographic grid.

We avoid ``xesmf`` (it's a pain on Windows because of ESMF compilation) and
use a pure-scipy / pure-numpy nearest-neighbour scheme built on top of a
``scipy.spatial.cKDTree`` over the unit-sphere Cartesian embedding of the
source grid's (lat, lon) cell centers. For each NSIDC cell (the target),
we look up the single CMIP source cell whose center is closest in 3D
Euclidean distance — equivalent to the closest great-circle neighbour.

Accuracy expectations
---------------------

* MPI-ESM1-2-HR ocean is ~25-40 km in the Arctic on its tripolar TP04
  grid (Jungclaus et al. 2013); NSIDC PSN25 is exactly 25 km. So one
  CMIP source cell maps to ~1 NSIDC cell on average — nearest-neighbour
  is well-suited and avoids spuriously smoothing the marginal ice zone.
* Where CMIP cells are larger than 25 km (e.g. open Pacific edges of the
  Arctic), NN regridding creates visible "blockiness" of width
  cmip_cell / nsidc_cell. For ship trajectory prediction this is
  irrelevant — voyages are inside the Arctic and the marginal ice zone
  is what matters, where both grids are roughly matched.
* For a more "correct" regrid (conservative remapping or bilinear) we'd
  need xesmf or a hand-rolled barycentric interpolation. Both are
  defensible improvements but unnecessary for a proof-of-concept.

Output
------

For each input CMIP6 year-file, we produce one netCDF whose siconc
variable has dimensions ``(time, y, x) = (12, 448, 304)`` with the same
NSIDC ``lat(y, x)`` and ``lon(y, x)`` auxiliary coords used everywhere
else in the project.

CLI
---

::

    python -m arctic_ais.climate.regrid \\
        --src data/climate/cmip6/ \\
        --dst data/climate/cmip6_regridded/

(Processes every ``siconc_*.nc`` in ``--src`` whose regridded counterpart
doesn't already exist.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(r"D:\post_doc\arctic_ships")
DEFAULT_SRC = PROJECT_ROOT / "data" / "climate" / "cmip6"
DEFAULT_DST = PROJECT_ROOT / "data" / "climate" / "cmip6_regridded"


# ---------------------------------------------------------------------------
# NSIDC target grid
# ---------------------------------------------------------------------------

def load_nsidc_grid_latlon() -> Tuple[np.ndarray, np.ndarray]:
    """Return (lat, lon) of every NSIDC PSN25 cell center.

    Both arrays are float32 of shape (448, 304). This delegates to the
    sea_ice helper that already memoises the pyproj inversion globally.
    """
    from arctic_ais.sea_ice.grid import _ps_to_latlon, NH_NX, NH_NY
    lat, lon = _ps_to_latlon(NH_NX, NH_NY)
    return np.asarray(lat), np.asarray(lon)


# ---------------------------------------------------------------------------
# regridder
# ---------------------------------------------------------------------------

def _latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """(lat, lon) in degrees -> (N, 3) on the unit sphere."""
    lat = np.deg2rad(lat_deg.astype(np.float64).ravel())
    lon = np.deg2rad(lon_deg.astype(np.float64).ravel())
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def build_regridder(
    cmip_lat: np.ndarray,
    cmip_lon: np.ndarray,
    nsidc_lat: np.ndarray,
    nsidc_lon: np.ndarray,
    *,
    only_northern: bool = True,
) -> np.ndarray:
    """Build a nearest-neighbour regridder from a CMIP curvilinear grid to NSIDC.

    Parameters
    ----------
    cmip_lat, cmip_lon : 2D arrays (j, i)
        Source cell centers in degrees.
    nsidc_lat, nsidc_lon : 2D arrays (y, x)
        Target cell centers in degrees. Typically 448 x 304.
    only_northern : bool
        If True (default), restrict the source KDTree to cells with
        lat >= 0. This cuts the tree size roughly in half (the NSIDC NH
        grid never queries southern-hemisphere CMIP cells) and means a
        tropical / SH CMIP cell never accidentally wins a tie.

    Returns
    -------
    indices : int64 [n_target_cells]
        For each NSIDC cell (flat row-major), the **flat** index into the
        CMIP source grid of its single nearest neighbour. The caller
        then does ``cmip_flat[indices].reshape(nsidc_lat.shape)`` to
        regrid one snapshot.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError as e:  # pragma: no cover
        raise ImportError("scipy is required for arctic_ais.climate.regrid") from e

    src_xyz = _latlon_to_unit_xyz(cmip_lat, cmip_lon)        # (N_src, 3)
    n_src = src_xyz.shape[0]

    # Optionally restrict to the northern hemisphere of the source grid.
    if only_northern:
        src_lat_flat = cmip_lat.astype(np.float64).ravel()
        keep = src_lat_flat >= 0.0
        keep_idx = np.flatnonzero(keep)         # original flat indices
        src_xyz = src_xyz[keep]
    else:
        keep_idx = np.arange(n_src)

    tree = cKDTree(src_xyz)
    tgt_xyz = _latlon_to_unit_xyz(nsidc_lat, nsidc_lon)      # (N_tgt, 3)
    # Query single nearest neighbour per target cell.
    _, idx_local = tree.query(tgt_xyz, k=1)
    # Translate the local (subset) indices back into the full source grid's
    # flat index space.
    return keep_idx[idx_local].astype(np.int64)


def regrid_field(field_cmip: np.ndarray, indices: np.ndarray,
                 target_shape: Tuple[int, int]) -> np.ndarray:
    """Apply a prebuilt regridder to one 2D source field.

    Parameters
    ----------
    field_cmip : np.ndarray of shape (j, i) (or any 2D)
        Source field to regrid. NaN propagates through correctly.
    indices : int64 [n_target]
        Output of ``build_regridder``.
    target_shape : (ny, nx)
        Shape of the target grid (e.g. (448, 304) for NSIDC NH).

    Returns
    -------
    np.ndarray of shape (ny, nx), same dtype as input.
    """
    flat = np.asarray(field_cmip).ravel()
    out = flat[indices]
    return out.reshape(target_shape)


# ---------------------------------------------------------------------------
# file-level processing
# ---------------------------------------------------------------------------

def regrid_year_file(
    src_nc: Path,
    dst_nc: Path,
    *,
    regridder_indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Regrid one CMIP6 monthly year-file onto the NSIDC NH grid.

    Returns the regridder index array so a caller looping over many
    year-files (all with the same source grid) can pass it back in and
    skip the KDTree build cost on subsequent files.
    """
    import xarray as xr

    print(f"[regrid] opening {src_nc}")
    ds = xr.open_dataset(src_nc)

    if "siconc" not in ds.variables:
        raise KeyError(f"{src_nc} has no 'siconc' variable; got {list(ds.variables)}")

    siconc = ds["siconc"]
    if "lat" not in ds.coords or "lon" not in ds.coords:
        raise KeyError(
            f"{src_nc} lacks 2D lat/lon coords; can't regrid. "
            f"Re-download with arctic_ais.climate.download."
        )

    cmip_lat = np.asarray(ds["lat"].values)
    cmip_lon = np.asarray(ds["lon"].values)
    # Some CMIP6 source grids publish lon in [-180, 180] and some in [0, 360].
    # KDTree on (x, y, z) doesn't care since it's the same unit sphere.
    if cmip_lat.ndim != 2 or cmip_lon.ndim != 2:
        raise ValueError(
            f"Expected 2D lat/lon in {src_nc}; got "
            f"lat.shape={cmip_lat.shape}, lon.shape={cmip_lon.shape}"
        )

    nsidc_lat, nsidc_lon = load_nsidc_grid_latlon()
    if regridder_indices is None:
        print(f"[regrid] building KDTree regridder "
              f"(source {cmip_lat.shape}, target {nsidc_lat.shape})...")
        regridder_indices = build_regridder(
            cmip_lat, cmip_lon, nsidc_lat, nsidc_lon, only_northern=True,
        )
    target_shape = nsidc_lat.shape  # (448, 304)

    n_time = siconc.sizes.get("time", 1)
    out_arr = np.empty((n_time, target_shape[0], target_shape[1]), dtype=np.float32)
    print(f"[regrid] regridding {n_time} monthly snapshots ...")
    for t in range(n_time):
        snap = np.asarray(siconc.isel(time=t).values, dtype=np.float32)
        out_arr[t] = regrid_field(snap, regridder_indices, target_shape).astype(np.float32)

    # Build the output dataset.
    time_coord = ds["time"]
    out_da = xr.DataArray(
        out_arr,
        dims=("time", "y", "x"),
        coords={
            "time": time_coord,
            "lat": (("y", "x"), nsidc_lat.astype(np.float32)),
            "lon": (("y", "x"), nsidc_lon.astype(np.float32)),
        },
        name="siconc",
        attrs={
            "units": "fraction [0, 1]",
            "long_name": "sea ice area fraction",
            "regrid_method": "nearest-neighbour on unit sphere (scipy.cKDTree)",
            "source_file": str(src_nc),
            "target_grid": "NSIDC PSN25 NH (448 x 304, EPSG:3411)",
            "produced_by": "arctic_ais.climate.regrid",
        },
    )
    out_ds = out_da.to_dataset()
    # Round-trip the year/source attrs so consumers can read provenance from
    # the regridded file alone.
    for k in ("title", "source_id", "experiment", "member_id", "year",
              "ice_units", "source_url"):
        if k in ds.attrs:
            out_ds.attrs[k] = ds.attrs[k]
    out_ds.attrs["regrid_method"] = out_da.attrs["regrid_method"]
    out_ds.attrs["target_grid"] = out_da.attrs["target_grid"]

    dst_nc.parent.mkdir(parents=True, exist_ok=True)
    encoding = {"siconc": {"zlib": True, "complevel": 4, "dtype": "float32"}}
    out_ds.to_netcdf(dst_nc, encoding=encoding)
    print(f"[regrid] wrote {dst_nc} ({dst_nc.stat().st_size / 1e6:.1f} MB)")
    ds.close()
    return regridder_indices


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, default=DEFAULT_SRC,
                   help=f"Input directory of CMIP6 year-files (default {DEFAULT_SRC}).")
    p.add_argument("--dst", type=Path, default=DEFAULT_DST,
                   help=f"Output directory for regridded files (default {DEFAULT_DST}).")
    p.add_argument("--pattern", default="siconc_*.nc",
                   help="Filename glob to pick year-files (default 'siconc_*.nc').")
    p.add_argument("--force", action="store_true",
                   help="Re-regrid even if the destination already exists.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    src_dir = Path(args.src)
    dst_dir = Path(args.dst)
    if not src_dir.exists():
        sys.exit(f"[regrid] source directory not found: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    src_files = sorted(src_dir.glob(args.pattern))
    if not src_files:
        sys.exit(f"[regrid] no files matched {args.pattern} under {src_dir}")

    # Re-use the regridder across files (we trust they share a source grid).
    indices: Optional[np.ndarray] = None
    for src in src_files:
        # Output name: insert "_nsidc" before the suffix.
        dst = dst_dir / f"{src.stem}_nsidc.nc"
        if dst.exists() and not args.force:
            print(f"[regrid] {dst.name} already exists; skipping.")
            continue
        indices = regrid_year_file(src, dst, regridder_indices=indices)

    print("[regrid] done.")


if __name__ == "__main__":
    main()
