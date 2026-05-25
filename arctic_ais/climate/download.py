"""Download CMIP6 monthly sea-ice-concentration (siconc) slices from Pangeo.

We pull from the Pangeo Cloud catalog (public, no auth) using ``intake-esm``
and the ``cmip6`` zarr store on Google Cloud Storage. For each requested
year we slice a single calendar year out of the global zarr, ``.load()`` it
into memory, and write a small per-year netCDF to disk.

Defaults match the proof-of-concept scope locked by the user:
    source_id    = MPI-ESM1-2-HR
    experiment   = ssp585
    member_id    = r1i1p1f1
    grid_label   = gn   (native ocean grid — preserves the CMIP curvilinear
                          (j, i) layout and the 2D lat(j,i) / lon(j,i) coords)
    table_id     = SImon  (sea ice monthly)
    variable_id  = siconc
    years        = 2030, 2050

CMIP6 ``siconc`` is published in **percent (0-100)**. We normalise to
**fraction [0, 1]** at write time and record this in the file's ``units``
and ``history`` attributes so the next stage in the pipeline can rely on
the same convention as NSIDC's CDR field.

CLI
---

::

    python -m arctic_ais.climate.download \\
        --source-id MPI-ESM1-2-HR --experiment ssp585 \\
        --member r1i1p1f1 --years 2030 2050 \\
        --out data/climate/cmip6/

Outputs (one file per source x year):

    data/climate/cmip6/siconc_MPI-ESM1-2-HR_ssp585_r1i1p1f1_2030.nc
    data/climate/cmip6/siconc_MPI-ESM1-2-HR_ssp585_r1i1p1f1_2050.nc

The download is **idempotent** — if the target file already exists, the
year is skipped. Delete the .nc to force a re-fetch.

Notes
-----

* MPI-ESM1-2-HR ocean uses the TP04 tripolar grid (~0.4 deg in mid-
  latitudes, finer near the Arctic pole). Pangeo serves it on the native
  ``(time, j, i)`` axes with 2D ``latitude(j, i)`` / ``longitude(j, i)``
  coordinate variables. We preserve all three of these — the regridding
  stage needs them.
* Pangeo's catalog file lives at
  ``https://storage.googleapis.com/cmip6/pangeo-cmip6.json``. It's a small
  JSON manifest pointing at zarr URLs.
* SImon ``siconc`` has the time stamp on the **middle of the month** (per
  CMIP6 CMOR conventions). We don't shift the time axis here — the daily
  interpolation stage (``interp_daily``) treats each timestamp as the
  representative of its month and interpolates linearly between month
  midpoints.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Optional

PROJECT_ROOT = Path(r"D:\post_doc\arctic_ships")
DEFAULT_OUT = PROJECT_ROOT / "data" / "climate" / "cmip6"

# Pangeo CMIP6 ESM datastore catalog URL.
PANGEO_CATALOG_URL = (
    "https://storage.googleapis.com/cmip6/pangeo-cmip6.json"
)


def _build_search_query(
    *,
    source_id: str,
    experiment: str,
    member: str,
) -> dict:
    """Build the intake-esm search filter dict for SImon/siconc on native grid."""
    return dict(
        variable_id="siconc",
        experiment_id=experiment,
        table_id="SImon",
        source_id=source_id,
        member_id=member,
        grid_label="gn",
    )


def _open_catalog():
    """Open the Pangeo CMIP6 intake-esm catalog. Lazy import."""
    try:
        import intake
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "intake (and intake-esm) are required. "
            "They are pre-installed in the gpubench env."
        ) from e
    return intake.open_esm_datastore(PANGEO_CATALOG_URL)


def _resolve_zarr_url(cat, query: dict) -> str:
    """Search the catalog with ``query`` and return the (single) zarr URL.

    Raises ValueError if zero or more than one row matches — the caller
    should pin the search until exactly one zarr is selected.
    """
    sub = cat.search(**query)
    df = sub.df
    if df.empty:
        raise ValueError(
            f"No CMIP6 entries match query={query!r}. "
            f"Try checking the source_id spelling or member_id."
        )
    if len(df) > 1:
        # In practice each (source_id, experiment, member, grid_label,
        # variable, table) combo has one zarr — but ScenarioMIP sometimes
        # publishes multiple ``version`` entries. Pick the most recent.
        df = df.sort_values("version", ascending=False)
        print(
            f"[download] {len(df)} entries match {query!r}; "
            f"picking latest version={df.iloc[0]['version']}",
            file=sys.stderr,
        )
    return str(df.iloc[0]["zstore"])


def _download_year(
    *,
    zarr_url: str,
    year: int,
    out_path: Path,
    source_id: str,
    experiment: str,
    member: str,
) -> None:
    """Download one calendar year of monthly siconc into ``out_path`` (.nc)."""
    import numpy as np
    import xarray as xr

    # Open the zarr lazily — no data transferred yet.
    # ``consolidated=True`` is the Pangeo default but xarray < 2025 needs it
    # explicit when fsspec doesn't auto-detect.
    print(f"[download] opening zarr: {zarr_url}")
    ds = xr.open_zarr(zarr_url, consolidated=True, chunks="auto")

    # Slice the year. CMIP6 SImon time is monthly with the timestamp at
    # mid-month; slicing inclusive of Jan-1 .. Dec-31 captures all 12 months.
    sliced = ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
    if sliced.time.size != 12:
        print(
            f"[download] WARNING: expected 12 months for {year}, got "
            f"{sliced.time.size}. Proceeding with what's available.",
            file=sys.stderr,
        )

    # Keep only siconc plus the 2D lat/lon coord variables. CMIP6 publishes
    # them under either ``latitude``/``longitude`` or ``lat``/``lon`` —
    # accept both and rename to the canonical pair used by the rest of this
    # package.
    var_da = sliced["siconc"]

    rename_map = {}
    if "latitude" in sliced.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in sliced.coords:
        rename_map["longitude"] = "lon"
    if rename_map:
        sliced = sliced.rename(rename_map)
        var_da = sliced["siconc"]

    # Sanity: we need 2D lat/lon over (j, i) (or the model's native dim
    # names). Capture them so the regridder downstream can ingest a flat
    # file rather than re-doing this dance.
    if "lat" not in sliced.coords or "lon" not in sliced.coords:
        raise RuntimeError(
            f"Expected 2D lat/lon coords in the CMIP6 zarr; got "
            f"coords={list(sliced.coords)}. The next pipeline stage cannot "
            f"regrid without them."
        )

    # Eager load — this is the actual network transfer.
    print(f"[download] loading 12 monthly snapshots for {year}...")
    siconc = var_da.load()  # shape (time=12, j, i)

    # CMIP6 siconc unit: percent (0-100). Convert to fraction [0, 1].
    siconc_units = (siconc.attrs.get("units") or "").lower()
    if "%" in siconc_units or "percent" in siconc_units:
        siconc = siconc / 100.0
        siconc.attrs["units"] = "fraction [0, 1]"
        siconc.attrs["history"] = (
            siconc.attrs.get("history", "")
            + " | normalised from percent to fraction by arctic_ais.climate.download"
        )
    elif siconc.attrs.get("units") in ("1", "fraction", ""):
        # Already a fraction — but double-check the max to be safe.
        mx = float(np.nanmax(np.asarray(siconc.values)))
        if mx > 1.5:
            print(
                f"[download] WARNING: units='{siconc_units}' but max={mx:.2f}; "
                "treating as percent and dividing by 100.",
                file=sys.stderr,
            )
            siconc = siconc / 100.0
            siconc.attrs["units"] = "fraction [0, 1]"

    # Coerce any non-finite to NaN (zarr sometimes carries _FillValue=1e20).
    siconc_np = np.asarray(siconc.values, dtype=np.float32)
    siconc_np = np.where(np.isfinite(siconc_np) & (siconc_np <= 1.5),
                         siconc_np, np.nan)
    siconc_np = np.clip(siconc_np, 0.0, 1.0)
    siconc = siconc.copy(data=siconc_np)

    # Strip non-essential variables to keep the netCDF small.
    keep_coords = [c for c in ("time", "lat", "lon") if c in siconc.coords]
    out_ds = siconc.to_dataset(name="siconc")
    # Preserve dim coords (j, i) by leaving them; xarray writes them implicitly.
    out_ds.attrs.update({
        "title": f"CMIP6 SImon siconc — {source_id} {experiment} {member} {year}",
        "source_url": zarr_url,
        "source_id": source_id,
        "experiment": experiment,
        "member_id": member,
        "year": int(year),
        "ice_units": "fraction [0, 1] (normalised from CMIP6 percent)",
        "produced_by": "arctic_ais.climate.download",
    })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # netCDF4 with zlib gives ~4-5x compression on monthly siconc.
    encoding = {
        "siconc": {"zlib": True, "complevel": 4, "dtype": "float32"},
    }
    out_ds.to_netcdf(out_path, encoding=encoding)
    print(f"[download] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source-id", default="MPI-ESM1-2-HR",
                   help="CMIP6 source_id (default: MPI-ESM1-2-HR).")
    p.add_argument("--experiment", default="ssp585",
                   help="CMIP6 experiment_id (default: ssp585).")
    p.add_argument("--member", default="r1i1p1f1",
                   help="CMIP6 member_id (default: r1i1p1f1).")
    p.add_argument("--years", type=int, nargs="+", default=[2030, 2050],
                   help="Calendar years to download (default: 2030 2050).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"Output directory (default: {DEFAULT_OUT}).")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build search query and resolve the zarr URL ONCE per source/experiment/
    # member (the zarr already contains all years).
    query = _build_search_query(
        source_id=args.source_id,
        experiment=args.experiment,
        member=args.member,
    )
    print(f"[download] catalog query: {query}")
    cat = _open_catalog()
    zarr_url = _resolve_zarr_url(cat, query)
    print(f"[download] resolved zarr: {zarr_url}")

    for year in sorted(set(int(y) for y in args.years)):
        out_path = (
            out_dir
            / f"siconc_{args.source_id}_{args.experiment}_{args.member}_{year}.nc"
        )
        if out_path.exists():
            print(f"[download] {out_path.name} already exists; skipping.")
            continue
        _download_year(
            zarr_url=zarr_url,
            year=year,
            out_path=out_path,
            source_id=args.source_id,
            experiment=args.experiment,
            member=args.member,
        )

    print("[download] done.")


if __name__ == "__main__":
    main()
