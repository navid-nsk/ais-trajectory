"""Print a per-year table of voyage counts at coarse vs xcoarse resolution.

Used in phase 7c to document how many voyages survive the stricter 24h-
horizon length filter at 10-min resampling vs the legacy 5-min coarse store.
"""
from __future__ import annotations

import polars as pl

from arctic_ais.paths import PARQUET_DIR


YEARS = list(range(2011, 2022))


def _count(store_root, year: int) -> int:
    path = PARQUET_DIR / store_root / f"year={year}"
    if not path.exists():
        return -1
    try:
        return pl.scan_parquet(str(path / "**/*.parquet")).select(
            pl.len()
        ).collect()[0, 0]
    except Exception:                                              # noqa: BLE001
        return -1


def main() -> None:
    print(f"{'year':>4} | {'coarse':>10} | {'xcoarse':>10} | {'ratio':>6}")
    print("-" * 42)
    for year in YEARS:
        labeled = year < 2020
        tag = "labeled" if labeled else "unlabeled"
        coarse = _count(f"voyages_{tag}_coarse", year)
        xcoarse = _count(f"voyages_{tag}_xcoarse", year)
        if coarse > 0 and xcoarse >= 0:
            ratio = f"{100 * xcoarse / coarse:5.1f}%"
        else:
            ratio = "  n/a"
        print(f"{year:>4} | {coarse:>10,} | {xcoarse:>10,} | {ratio:>6}")


if __name__ == "__main__":
    main()
