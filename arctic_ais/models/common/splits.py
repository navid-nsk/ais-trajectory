"""Train/val/test split — by MMSI, not by time or voyage.

Why by MMSI:
    A trajectory model that sees voyages from the same vessel in both train
    and test learns ship-specific patterns and looks artificially good.
    Splitting at the vessel level is the standard practice in the AIS
    forecasting literature.

Output:
    data/parquet/splits/mmsi_splits.parquet
        mmsi   Int32
        split  Utf8 (train|val|test)

Seed = 42, fractions 70/15/15.

Run as:
    python -m arctic_ais.models.common.splits
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from arctic_ais.paths import PARQUET_DIR, STATIC_CSV

LABELED_VOYAGES = PARQUET_DIR / "voyages_labeled_coarse"
LABELED_YEARS = range(2011, 2020)

SPLITS_DIR = PARQUET_DIR / "splits"
SPLITS_PARQUET = SPLITS_DIR / "mmsi_splits.parquet"

SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15  # implied; sums to 1.0


# ---- public API -----------------------------------------------------------

def load_mmsi_splits() -> pl.DataFrame:
    """Read the precomputed splits table. Raises if not yet built."""
    if not SPLITS_PARQUET.exists():
        raise FileNotFoundError(
            f"{SPLITS_PARQUET} not found. "
            f"Run `python -m arctic_ais.models.common.splits` first."
        )
    return pl.read_parquet(SPLITS_PARQUET)


def validate_split(splits: Optional[pl.DataFrame] = None) -> dict:
    """Sanity-check the split.

    Checks:
      - No MMSI is in more than one split.
      - All voyages in voyages_labeled_coarse have a covering MMSI.
      - Voyage and vessel-type distributions per split (printed).

    Returns a dict of the stats so callers can assert / log them.
    """
    if splits is None:
        splits = load_mmsi_splits()

    # Check uniqueness
    n_unique = splits["mmsi"].n_unique()
    assert n_unique == splits.height, (
        f"duplicate MMSI in splits: {splits.height - n_unique} extras"
    )

    # Per-split vessel counts
    vessel_counts = (
        splits.group_by("split").len().rename({"len": "n_vessels"})
        .sort("split")
    )

    # Voyage counts — join voyages onto splits
    voyages = _load_labeled_voyages()
    joined = voyages.join(splits, on="mmsi", how="left")
    n_missing = joined.filter(pl.col("split").is_null()).height
    voyage_counts = (
        joined.filter(pl.col("split").is_not_null())
        .group_by("split").len().rename({"len": "n_voyages"})
        .sort("split")
    )

    # Vessel-type distribution (uses static metadata if present).
    type_dist: Optional[pl.DataFrame] = None
    if STATIC_CSV.exists():
        static = _load_static_for_split()
        joined_static = splits.join(static, on="mmsi", how="left")
        type_dist = (
            joined_static.group_by(["split", "ntype"]).len()
            .rename({"len": "n"})
            .sort(["split", "n"], descending=[False, True])
        )

    print("=== mmsi_splits validation ===")
    print(vessel_counts)
    print(voyage_counts)
    if n_missing:
        print(f"  (warning) {n_missing:,} voyages have an MMSI not in splits")
    if type_dist is not None:
        print("Vessel-type distribution per split (top 8 per split):")
        for split in sorted(type_dist["split"].unique().to_list()):
            sub = type_dist.filter(pl.col("split") == split).head(8)
            print(sub)

    return {
        "n_vessels_total": splits.height,
        "vessel_counts": vessel_counts,
        "voyage_counts": voyage_counts,
        "voyages_missing_mmsi": n_missing,
        "type_dist": type_dist,
    }


# ---- build pipeline -------------------------------------------------------

def _load_labeled_voyages() -> pl.DataFrame:
    """Just mmsi and voyage_id for counting."""
    frames = []
    for year in LABELED_YEARS:
        src = LABELED_VOYAGES / f"year={year}"
        if not src.exists():
            continue
        frames.append(
            pl.scan_parquet(src / "**/*.parquet")
            .select([pl.col("voyage_id"), pl.col("mmsi").cast(pl.Int32)])
            .collect()
        )
    if not frames:
        raise RuntimeError(
            f"No voyages found in {LABELED_VOYAGES}. "
            f"Build them with `python -m arctic_ais.voyages all` first."
        )
    return pl.concat(frames)


def _load_static_for_split() -> pl.DataFrame:
    """Load static vessel metadata (mmsi, ntype) for the split-report only."""
    df = pl.read_csv(
        STATIC_CSV,
        infer_schema_length=10_000,
        ignore_errors=True,
    ).select([
        pl.col("mmsi").cast(pl.Int32, strict=False),
        pl.col("NTYPE").alias("ntype").cast(pl.Utf8),
    ])
    # Keep the first occurrence per mmsi.
    return df.unique(subset=["mmsi"], keep="first")


def build() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    print("[splits] loading labeled voyages to discover MMSIs...")
    voyages = _load_labeled_voyages()
    mmsis = np.array(sorted(voyages["mmsi"].unique().to_list()), dtype=np.int32)
    n = len(mmsis)
    print(f"  {n:,} unique MMSIs in voyages_labeled_coarse (2011-2019)")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    shuffled = mmsis[perm]

    n_train = int(round(TRAIN_FRAC * n))
    n_val = int(round(VAL_FRAC * n))
    # last bucket eats any rounding error
    train_mmsis = shuffled[:n_train]
    val_mmsis = shuffled[n_train:n_train + n_val]
    test_mmsis = shuffled[n_train + n_val:]

    print(f"  train={len(train_mmsis):,}  val={len(val_mmsis):,}  "
          f"test={len(test_mmsis):,}  (total={n:,})")

    splits = pl.DataFrame({
        "mmsi": np.concatenate([train_mmsis, val_mmsis, test_mmsis]),
        "split": (
            ["train"] * len(train_mmsis)
            + ["val"] * len(val_mmsis)
            + ["test"] * len(test_mmsis)
        ),
    }).with_columns(pl.col("mmsi").cast(pl.Int32))

    splits.write_parquet(SPLITS_PARQUET, compression="zstd")
    print(f"  wrote {SPLITS_PARQUET}")

    # Run validation report.
    validate_split(splits)


if __name__ == "__main__":
    build()
