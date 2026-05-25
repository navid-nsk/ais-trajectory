"""Geographic voyage classifiers for the Arctic / NW Passage / NSR study.

This module provides four boolean "is this voyage in region X?" filters and a
batch driver that runs them over a voyage-points parquet store and writes a
small classification table.

Definitions
-----------

Per-voyage boolean classifiers:

* ``is_arctic_transit``      — voyage crosses 75 N at any point.
* ``is_canadian_arctic``     — voyage has any point in lat [60,83] N AND lon [-141,-50].
* ``is_northwest_passage``   — voyage *transits* the Canadian Arctic box: the
                               first AND last points fall on opposite
                               longitude-sides of the box (one west of -141,
                               one east of -50, in either order).
* ``is_northern_sea_route``  — voyage has any point in lat [70,80] N AND lon [30,180].

All bounding boxes are inclusive. Longitudes are assumed to be stored as
signed degrees in [-180, 180] (the SPIRE convention); the four boxes above do
not straddle the dateline so a simple ``lon >= a AND lon <= b`` test is
correct.

Public API
----------

``is_arctic_transit(df)``, ``is_canadian_arctic(df)``,
``is_northwest_passage(df)``, ``is_northern_sea_route(df)``
    Take a polars DataFrame of voyage points (with ``voyage_id``, ``lat``,
    ``lon``, ``ts``) and return a single Python ``bool`` for that voyage.
    Intended for unit tests / interactive use. Production code should call
    ``classify_voyages``, which is vectorised over all voyages at once.

``classify_voyages(voyage_store, out_path)``
    Read every voyage in ``voyage_store`` (one parquet directory, e.g.
    ``year=2019/``), classify each voyage with all four filters in a single
    vectorised pass, and write a parquet with columns::

        voyage_id, mmsi, is_arctic_transit, is_canadian_arctic,
        is_northwest_passage, is_northern_sea_route

CLI
---

::

    python -m arctic_ais.eval.arctic_transit \\
        --voyage-points data/parquet/voyage_points_labeled_coarse/year=2019 \\
        --out data/parquet/voyage_classifications/year=2019.parquet

    # Or sweep multiple years (writes year=YYYY.parquet under --out-dir):
    python -m arctic_ais.eval.arctic_transit \\
        --voyage-store-root data/parquet/voyage_points_labeled_coarse \\
        --years 2011-2019 \\
        --out-dir data/parquet/voyage_classifications
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Optional

import polars as pl


# ---------------------------------------------------------------------------
# Region definitions (bounding boxes are inclusive)
# ---------------------------------------------------------------------------

ARCTIC_TRANSIT_LAT = 75.0           # latitude that voyage must cross

CANADIAN_ARCTIC_LAT = (60.0, 83.0)
CANADIAN_ARCTIC_LON = (-141.0, -50.0)

NORTHERN_SEA_ROUTE_LAT = (70.0, 80.0)
NORTHERN_SEA_ROUTE_LON = (30.0, 180.0)


# ---------------------------------------------------------------------------
# Single-voyage helpers (mostly for unit tests / interactive use)
# ---------------------------------------------------------------------------

def _validate_points(df: pl.DataFrame) -> None:
    needed = {"lat", "lon", "ts"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"voyage_points missing columns: {missing}")


def is_arctic_transit(voyage_points: pl.DataFrame) -> bool:
    """True if any point in the voyage has latitude >= 75 N."""
    _validate_points(voyage_points)
    if voyage_points.height == 0:
        return False
    return bool(voyage_points.select(
        (pl.col("lat") >= ARCTIC_TRANSIT_LAT).any()
    ).item())


def is_canadian_arctic(voyage_points: pl.DataFrame) -> bool:
    """True if any point falls inside the Canadian Arctic bounding box."""
    _validate_points(voyage_points)
    if voyage_points.height == 0:
        return False
    lat_lo, lat_hi = CANADIAN_ARCTIC_LAT
    lon_lo, lon_hi = CANADIAN_ARCTIC_LON
    return bool(voyage_points.select(
        (
            (pl.col("lat") >= lat_lo)
            & (pl.col("lat") <= lat_hi)
            & (pl.col("lon") >= lon_lo)
            & (pl.col("lon") <= lon_hi)
        ).any()
    ).item())


def is_northwest_passage(voyage_points: pl.DataFrame) -> bool:
    """True if the voyage transits the Canadian Arctic.

    Definition: the *first* point (earliest ts) and the *last* point (latest
    ts) of the voyage are on opposite longitude-sides of the Canadian Arctic
    box — one west of -141 and one east of -50 (in either order). This
    distinguishes a transit from local activity (e.g. Hudson Bay shipping
    that stays inside the box).
    """
    _validate_points(voyage_points)
    if voyage_points.height < 2:
        return False
    pts = voyage_points.sort("ts").select(["lon"])
    first_lon = pts.row(0)[0]
    last_lon = pts.row(-1)[0]
    if first_lon is None or last_lon is None:
        return False
    lon_w, lon_e = CANADIAN_ARCTIC_LON  # -141, -50
    west_then_east = (first_lon < lon_w) and (last_lon > lon_e)
    east_then_west = (first_lon > lon_e) and (last_lon < lon_w)
    return bool(west_then_east or east_then_west)


def is_northern_sea_route(voyage_points: pl.DataFrame) -> bool:
    """True if any point falls inside the Northern Sea Route bounding box."""
    _validate_points(voyage_points)
    if voyage_points.height == 0:
        return False
    lat_lo, lat_hi = NORTHERN_SEA_ROUTE_LAT
    lon_lo, lon_hi = NORTHERN_SEA_ROUTE_LON
    return bool(voyage_points.select(
        (
            (pl.col("lat") >= lat_lo)
            & (pl.col("lat") <= lat_hi)
            & (pl.col("lon") >= lon_lo)
            & (pl.col("lon") <= lon_hi)
        ).any()
    ).item())


# ---------------------------------------------------------------------------
# Vectorised batch driver
# ---------------------------------------------------------------------------

def _classify_dataframe(points: pl.DataFrame) -> pl.DataFrame:
    """Vectorised classification of *all* voyages in ``points``.

    ``points`` must have columns ``voyage_id``, ``mmsi``, ``ts``, ``lat``,
    ``lon``. Returns a DataFrame with one row per voyage_id and the four
    boolean columns plus ``mmsi`` (taken as the first ``mmsi`` seen per
    voyage — voyage_id is unique per ship in this project).
    """
    needed = {"voyage_id", "mmsi", "ts", "lat", "lon"}
    missing = needed - set(points.columns)
    if missing:
        raise ValueError(f"voyage_points missing columns: {missing}")

    lat_lo_ca, lat_hi_ca = CANADIAN_ARCTIC_LAT
    lon_w_ca, lon_e_ca = CANADIAN_ARCTIC_LON
    lat_lo_nsr, lat_hi_nsr = NORTHERN_SEA_ROUTE_LAT
    lon_lo_nsr, lon_hi_nsr = NORTHERN_SEA_ROUTE_LON

    # Per-point membership flags. We add them as columns, then aggregate
    # ANY-per-voyage in a single groupby.
    enriched = points.with_columns(
        # Arctic transit: any point >= 75 N
        (pl.col("lat") >= ARCTIC_TRANSIT_LAT).alias("_in_arctic"),
        # Canadian Arctic box (inclusive)
        (
            (pl.col("lat") >= lat_lo_ca)
            & (pl.col("lat") <= lat_hi_ca)
            & (pl.col("lon") >= lon_w_ca)
            & (pl.col("lon") <= lon_e_ca)
        ).alias("_in_ca"),
        # NSR box (inclusive)
        (
            (pl.col("lat") >= lat_lo_nsr)
            & (pl.col("lat") <= lat_hi_nsr)
            & (pl.col("lon") >= lon_lo_nsr)
            & (pl.col("lon") <= lon_hi_nsr)
        ).alias("_in_nsr"),
    )

    # Per-voyage: first/last lon (by ts) for the NW-passage transit test.
    agg = enriched.group_by("voyage_id").agg(
        pl.col("mmsi").first().alias("mmsi"),
        pl.col("_in_arctic").any().alias("is_arctic_transit"),
        pl.col("_in_ca").any().alias("is_canadian_arctic"),
        pl.col("_in_nsr").any().alias("is_northern_sea_route"),
        pl.col("lon").sort_by("ts").first().alias("_first_lon"),
        pl.col("lon").sort_by("ts").last().alias("_last_lon"),
        pl.col("ts").count().alias("_n_pts"),
    )

    # NW Passage transit: first and last lon on opposite sides of the box.
    nwp = (
        (pl.col("_n_pts") >= 2)
        & (
            ((pl.col("_first_lon") < lon_w_ca) & (pl.col("_last_lon") > lon_e_ca))
            | ((pl.col("_first_lon") > lon_e_ca) & (pl.col("_last_lon") < lon_w_ca))
        )
    )
    agg = agg.with_columns(nwp.alias("is_northwest_passage"))

    return agg.select(
        "voyage_id",
        "mmsi",
        "is_arctic_transit",
        "is_canadian_arctic",
        "is_northwest_passage",
        "is_northern_sea_route",
    ).sort("voyage_id")


def classify_voyages(voyage_store: Path, out_path: Path) -> pl.DataFrame:
    """Classify every voyage in ``voyage_store`` and write to ``out_path``.

    Parameters
    ----------
    voyage_store
        Directory of voyage-points parquet files, e.g.
        ``data/parquet/voyage_points_labeled_coarse/year=2019``. Read with
        ``pl.scan_parquet`` so the entire directory is treated as one table.
    out_path
        Where to write the per-voyage classification table. Parent dirs are
        created if needed.

    Returns
    -------
    A polars DataFrame with one row per voyage and columns::

        voyage_id (UInt64), mmsi (Int32),
        is_arctic_transit, is_canadian_arctic,
        is_northwest_passage, is_northern_sea_route   (all Bool)
    """
    voyage_store = Path(voyage_store)
    out_path = Path(out_path)
    if not voyage_store.exists():
        raise FileNotFoundError(voyage_store)

    # We need lat/lon for membership and ts for the first/last test. Project
    # only those columns to keep this cheap even on multi-GB stores.
    lazy = pl.scan_parquet(str(voyage_store / "*.parquet")).select(
        "voyage_id", "mmsi", "ts", "lat", "lon"
    )
    points = lazy.collect()

    if points.height == 0:
        # Write an empty table with the right schema.
        empty = pl.DataFrame(
            schema={
                "voyage_id": pl.UInt64,
                "mmsi": pl.Int32,
                "is_arctic_transit": pl.Boolean,
                "is_canadian_arctic": pl.Boolean,
                "is_northwest_passage": pl.Boolean,
                "is_northern_sea_route": pl.Boolean,
            }
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        empty.write_parquet(out_path)
        return empty

    result = _classify_dataframe(points)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(out_path)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_years_arg(spec: str) -> list[int]:
    """Parse ``'2011-2019'``, ``'2015'``, or ``'2011-2013,2015'`` into a list of ints."""
    out: list[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(chunk))
    return sorted(set(out))


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description=(
            "Classify voyages by geographic region (Arctic transit / "
            "Canadian Arctic / NW Passage / Northern Sea Route)."
        ),
    )
    p.add_argument(
        "--voyage-points",
        type=Path,
        default=None,
        help="Single voyage-points directory to classify (e.g. "
             "data/parquet/voyage_points_labeled_coarse/year=2019).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output parquet for --voyage-points mode.",
    )
    p.add_argument(
        "--voyage-store-root",
        type=Path,
        default=None,
        help="Root of a year-partitioned voyage-points store (e.g. "
             "data/parquet/voyage_points_labeled_coarse). Used with --years.",
    )
    p.add_argument(
        "--years",
        type=str,
        default=None,
        help="Year spec to sweep (e.g. '2011-2019'). Requires --voyage-store-root + --out-dir.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output dir for sweep mode. Files written as year=YYYY.parquet.",
    )
    args = p.parse_args(argv)

    # Mode 1: single store
    if args.voyage_points is not None:
        if args.out is None:
            p.error("--out is required with --voyage-points")
        print(f"[classify] reading {args.voyage_points}")
        result = classify_voyages(args.voyage_points, args.out)
        _print_counts(args.voyage_points.name, result)
        print(f"[classify] wrote {args.out}  ({result.height} voyages)")
        return

    # Mode 2: sweep
    if args.voyage_store_root is None or args.years is None or args.out_dir is None:
        p.error(
            "Provide either --voyage-points + --out, or "
            "--voyage-store-root + --years + --out-dir."
        )
    years = _parse_years_arg(args.years)
    for year in years:
        in_dir = args.voyage_store_root / f"year={year}"
        out_path = args.out_dir / f"year={year}.parquet"
        if not in_dir.exists():
            print(f"[classify] WARN missing {in_dir}, skipping")
            continue
        print(f"[classify] {year}: reading {in_dir}")
        result = classify_voyages(in_dir, out_path)
        _print_counts(str(year), result)
        print(f"[classify] {year}: wrote {out_path}  ({result.height} voyages)")


def _print_counts(tag: str, df: pl.DataFrame) -> None:
    n = df.height
    if n == 0:
        print(f"[classify] {tag}: 0 voyages")
        return
    counts = df.select(
        pl.col("is_arctic_transit").sum().alias("arctic"),
        pl.col("is_canadian_arctic").sum().alias("ca"),
        pl.col("is_northwest_passage").sum().alias("nwp"),
        pl.col("is_northern_sea_route").sum().alias("nsr"),
    ).row(0)
    print(
        f"[classify] {tag}: total={n}  arctic_transit={counts[0]}  "
        f"canadian_arctic={counts[1]}  nw_passage={counts[2]}  nsr={counts[3]}"
    )


if __name__ == "__main__":
    main()
