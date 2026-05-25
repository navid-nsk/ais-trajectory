"""Build pre-sparsified voyage-points parquet stores.

For each (year, downsample rate) combination this CLI reads the dense
``voyage_points_{labeled|labeled_ice}_<resolution>`` partition and writes
a sibling store with an extra ``is_sparse_input`` / ``is_holdout`` flag
on every row. Both the kept and the held-out vertices are persisted
together so downstream training code can:

* load the full partition with one ``scan_parquet`` call;
* filter ``is_sparse_input == true`` to get the model input;
* filter ``is_holdout == true`` to get the supervised target;
* never need to re-run the sparsifier on every epoch.

Output layout
-------------

``data/parquet/voyage_points_labeled_xcoarse_sparse_<RATE>/year=YYYY/part-0.parquet``

where ``<RATE>`` is one of ``1h``, ``6h``, ``12h``, ``24h``. If
``--with-ice`` is passed (or both variants are requested), the parallel
``voyage_points_labeled_xcoarse_ice_sparse_<RATE>`` stores are written
in addition (only for years that exist in the ice store).

Columns in each output partition
--------------------------------

All columns from the source partition (voyage_id, ts, mmsi, lat, lon,
sog, cog, [destination,] [ice_conc]) PLUS:

* ``is_sparse_input``  : bool — True if this row is part of the model
                         input.
* ``is_holdout``       : bool — True if this row was held out for
                         supervision.

Exactly one of the two flags is True per row. Voyages that have fewer
than ``min_kept_points`` kept vertices after sparsifying are dropped
from the output (their rows are not written).

CLI
---

::

    python -m arctic_ais.eval.sparsify_voyages \\
        --years 2011-2019 --rates 1h 6h 12h 24h --resolution xcoarse

    # Plain (non-ice) AND ice-aware stores. Skip ice years that don't
    # exist on disk yet.
    python -m arctic_ais.eval.sparsify_voyages \\
        --years 2011-2019 --rates 1h 6h 12h 24h \\
        --resolution xcoarse --include-ice

Default ``--seed=42``, ``--holdout-fraction=0.5``, ``--strategy=regular``,
``--min-kept-points=10`` so re-runs are reproducible.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import polars as pl

from arctic_ais.paths import PARQUET_DIR
from arctic_ais.models.common.sparsify import SparsifyConfig, SparsifyTransform


# ---------------------------------------------------------------------------
# Rate <-> minutes mapping. Strings used in directory names.
# ---------------------------------------------------------------------------

RATE_TO_MINUTES: dict[str, int] = {
    "1h": 60,
    "6h": 360,
    "12h": 720,
    "24h": 1440,
}


def _resolve_rate(rate: str) -> int:
    rate = rate.strip().lower()
    if rate not in RATE_TO_MINUTES:
        raise ValueError(
            f"unknown rate {rate!r}; expected one of {sorted(RATE_TO_MINUTES)}"
        )
    return RATE_TO_MINUTES[rate]


def _parse_year_arg(years_arg: list[str]) -> list[int]:
    """Expand mixed args like ['2011-2013', '2015', '2018-2019']."""
    out: list[int] = []
    for tok in years_arg:
        tok = tok.strip()
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(tok))
    return sorted(set(out))


# ---------------------------------------------------------------------------
# Source / dest path resolution
# ---------------------------------------------------------------------------

def _source_dir(resolution: str, with_ice: bool) -> Path:
    suffix = "_ice" if with_ice else ""
    return PARQUET_DIR / f"voyage_points_labeled_{resolution}{suffix}"


def _dest_dir(resolution: str, with_ice: bool, rate: str) -> Path:
    suffix = "_ice" if with_ice else ""
    return PARQUET_DIR / f"voyage_points_labeled_{resolution}{suffix}_sparse_{rate}"


# ---------------------------------------------------------------------------
# Per-(year, rate, ice) writer
# ---------------------------------------------------------------------------

def sparsify_one_partition(
    *,
    source_dir: Path,
    dest_dir: Path,
    year: int,
    cfg: SparsifyConfig,
    verbose: bool = True,
) -> dict[str, int]:
    """Read one year of dense voyage points, sparsify, write the output.

    Returns a small stats dict (counts).
    """
    src = source_dir / f"year={year}"
    dst = dest_dir / f"year={year}"
    if not src.exists():
        if verbose:
            print(f"  [skip] {src} does not exist")
        return {"voyages_in": 0, "voyages_out": 0, "rows_in": 0, "rows_out": 0}

    t0 = time.time()
    df = (
        pl.scan_parquet(src / "**/*.parquet")
        .collect()
        .sort(["voyage_id", "ts"])
    )
    if df.height == 0:
        if verbose:
            print(f"  [skip] {src} is empty")
        return {"voyages_in": 0, "voyages_out": 0, "rows_in": 0, "rows_out": 0}

    voyage_id_arr = df["voyage_id"].to_numpy()
    ts_arr = df["ts"].to_numpy().astype("datetime64[ns]")

    sparsifier = SparsifyTransform(cfg)

    # Identify per-voyage row spans (the dataframe is sorted by voyage_id).
    changes = np.flatnonzero(np.diff(voyage_id_arr) != 0) + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes, [len(voyage_id_arr)]])

    # Allocate the masks we'll add as columns: True where kept (sparse).
    sparse_mask_all = np.zeros(len(voyage_id_arr), dtype=bool)
    keep_voyage = np.zeros(len(voyage_id_arr), dtype=bool)

    n_voyages_in = len(starts)
    n_voyages_out = 0
    for s, e in zip(starts, ends):
        vid = int(voyage_id_arr[s])
        n = int(e - s)
        ts0 = ts_arr[s]
        ts_min = ((ts_arr[s:e] - ts0).astype("timedelta64[s]")
                  .astype(np.float64) / 60.0).astype(np.float32)
        # We only need the index split, not the per-feature copy, so pass
        # a dummy [n, 1] array (the transform is column-agnostic).
        dummy = np.zeros((n, 1), dtype=np.float32)
        split = sparsifier(dummy, ts_min=ts_min, voyage_id=vid)
        n_sparse = int(split["sparse_idx"].size)
        if n_sparse < cfg.min_kept_points:
            # Drop voyage: leave keep_voyage False for this span.
            continue
        n_voyages_out += 1
        sparse_mask_all[s:e] = split["sparse_mask"]
        keep_voyage[s:e] = True

    is_holdout = ~sparse_mask_all & keep_voyage
    is_sparse_input = sparse_mask_all & keep_voyage

    out_df = (
        df.with_columns([
            pl.Series("is_sparse_input", is_sparse_input),
            pl.Series("is_holdout", is_holdout),
        ])
        .filter(pl.col("is_sparse_input") | pl.col("is_holdout"))
    )

    dst.mkdir(parents=True, exist_ok=True)
    out_path = dst / "part-0.parquet"
    out_df.write_parquet(out_path, compression="zstd")

    dt = time.time() - t0
    if verbose:
        print(
            f"  wrote {out_path.relative_to(PARQUET_DIR)}: "
            f"{n_voyages_out}/{n_voyages_in} voyages, "
            f"{out_df.height}/{df.height} rows ({dt:.1f}s)"
        )
    return {
        "voyages_in": n_voyages_in,
        "voyages_out": n_voyages_out,
        "rows_in": int(df.height),
        "rows_out": int(out_df.height),
    }


def sparsify_voyages(
    *,
    years: Iterable[int],
    rates: Iterable[str],
    resolution: str = "xcoarse",
    include_ice: bool = False,
    only_ice: bool = False,
    holdout_fraction: float = 0.5,
    seed: int = 42,
    strategy: str = "regular",
    min_kept_points: int = 10,
    verbose: bool = True,
) -> None:
    """Top-level driver: iterate (rate, year[, with_ice]) and write stores."""
    rates = list(rates)
    years = list(years)

    variants: list[bool] = []
    if not only_ice:
        variants.append(False)
    if include_ice or only_ice:
        variants.append(True)
    if not variants:
        raise ValueError("nothing to do: pass --include-ice or drop --only-ice")

    for with_ice in variants:
        label = "ice" if with_ice else "plain"
        src_dir = _source_dir(resolution, with_ice)
        if not src_dir.exists():
            if verbose:
                print(f"[{label}] source dir {src_dir} missing - skipping")
            continue
        for rate in rates:
            rate_min = _resolve_rate(rate)
            cfg = SparsifyConfig(
                target_step_minutes=rate_min,
                holdout_fraction=holdout_fraction,
                seed=seed,
                strategy=strategy,  # type: ignore[arg-type]
                min_kept_points=min_kept_points,
            )
            dst_dir = _dest_dir(resolution, with_ice, rate)
            if verbose:
                print(f"[{label}] rate={rate} -> {dst_dir.name}")
            for year in years:
                # Only emit ice-store rows where the source has them.
                year_src = src_dir / f"year={year}"
                if with_ice and not year_src.exists():
                    if verbose:
                        print(f"  [skip] ice year={year} not yet attached")
                    continue
                sparsify_one_partition(
                    source_dir=src_dir, dest_dir=dst_dir,
                    year=year, cfg=cfg, verbose=verbose,
                )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arctic_ais.eval.sparsify_voyages",
        description=(
            "Build pre-sparsified voyage-points parquet stores for the "
            "missing-point reconstruction experiment."
        ),
    )
    p.add_argument(
        "--years", nargs="+", default=["2011-2019"],
        help="Years to process. Accepts mixed list/range tokens, "
             "e.g. '2011-2013 2015 2018-2019'.",
    )
    p.add_argument(
        "--rates", nargs="+", default=list(RATE_TO_MINUTES.keys()),
        choices=list(RATE_TO_MINUTES.keys()),
        help="Down-sample rates to emit.",
    )
    p.add_argument(
        "--resolution", default="xcoarse", choices=["coarse", "xcoarse"],
        help="Source voyage-points resolution.",
    )
    p.add_argument(
        "--include-ice", action="store_true",
        help="Also emit the *_ice_sparse_<RATE> sibling stores "
             "(only for years where the ice store exists).",
    )
    p.add_argument(
        "--only-ice", action="store_true",
        help="Skip the non-ice stores and only emit ice-aware sparsified "
             "stores. Useful for incremental re-runs after attach_to_voyages.",
    )
    p.add_argument(
        "--holdout-fraction", type=float, default=0.5,
        help="Maximum fraction of vertices to hold out (cap on holdout).",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Base RNG seed (combined with voyage_id per-voyage).",
    )
    p.add_argument(
        "--strategy", default="regular", choices=["regular", "random"],
        help="Down-sample strategy.",
    )
    p.add_argument(
        "--min-kept-points", type=int, default=10,
        help="Drop voyages with fewer than this many sparse input vertices.",
    )
    p.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-partition progress prints.",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    years = _parse_year_arg(args.years)
    sparsify_voyages(
        years=years,
        rates=args.rates,
        resolution=args.resolution,
        include_ice=args.include_ice,
        only_ice=args.only_ice,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
        strategy=args.strategy,
        min_kept_points=args.min_kept_points,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
