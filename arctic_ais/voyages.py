"""Voyage segmentation: positions -> (voyages, voyage_points).

Inputs:
  data/parquet/m123/year=YYYY/      (Class A positions, 2011-2019)
  data/parquet/m5/year=YYYY/        (voyage data with destination, 2011-2019)
  data/parquet/combined/year=YYYY/  (2020-2021 unified format, no destination)

Outputs (FOUR stores per resolution, one row per voyage in voyages_*, one per resampled point in voyage_points_*):

  data/parquet/voyages_labeled_fine/year=YYYY/        2011-2019, 1-min resample, with destination
  data/parquet/voyages_labeled_coarse/year=YYYY/      2011-2019, 5-min resample, with destination
  data/parquet/voyages_labeled_xcoarse/year=YYYY/     2011-2019, 10-min resample, with destination (24h horizon)
  data/parquet/voyages_unlabeled_fine/year=YYYY/      2020-2021, 1-min resample
  data/parquet/voyages_unlabeled_coarse/year=YYYY/    2020-2021, 5-min resample
  data/parquet/voyages_unlabeled_xcoarse/year=YYYY/   2020-2021, 10-min resample (24h horizon)
  (and voyage_points_* for each)

Segmentation rules:
  - New voyage when: time gap > GAP_HOURS, OR destination changes (labeled only),
    OR stationary (SOG < STATIONARY_SOG kn) for > STATIONARY_MIN minutes after motion.
  - Resample within voyage to FINE_PERIOD / COARSE_PERIOD / XCOARSE_PERIOD.
    lon/lat/sog interpolate linearly; cog is circular so nearest-neighbour.
  - Drop voyages with < MIN_POINTS resampled points,
    total distance < MIN_DISTANCE_NM nautical miles,
    or duration < MIN_DURATION_MIN minutes.
  - Same voyage_id used across fine, coarse, and xcoarse stores: segmentation is
    done once on raw timestamps, then each surviving voyage is resampled.
  - xcoarse uses a 24h-horizon min-length filter (MIN_POINTS_XCOARSE = 150 =
    6 encoder + 144 decoder at 10-min resampling); fine/coarse keep the legacy
    6h-horizon-compatible MIN_POINTS = 10.

CLI:
  python -m arctic_ais.voyages 2015           # one year, fine+coarse only (legacy)
  python -m arctic_ais.voyages 2015 2016 2017
  python -m arctic_ais.voyages all
  python -m arctic_ais.voyages all --resolution xcoarse   # only xcoarse stores
  python -m arctic_ais.voyages all --resolution all       # fine + coarse + xcoarse
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from arctic_ais.paths import PARQUET_DIR


# ---------- segmentation parameters ----------------------------------------

GAP_HOURS = 6                    # split a voyage if gap > this
STATIONARY_SOG = 0.5             # knots below which we consider stopped
STATIONARY_MIN = 30              # min minutes stopped before splitting
MIN_POINTS = 10                  # resampled points required to keep a voyage
MIN_DISTANCE_NM = 5.0            # total nautical miles travelled
MIN_DURATION_MIN = 30            # voyage duration in minutes
MAX_AVG_SPEED_KN = 50.0          # drop voyages whose mean speed exceeds this
                                  # (no real ship moves at 50+ knots; flags GPS-teleport rows)
FINE_PERIOD = "1m"               # polars duration string
COARSE_PERIOD = "5m"
XCOARSE_PERIOD = "10m"           # 10-min resampling for 24h decoder horizon

# Minimum-points filter is resolution-dependent. The legacy fine/coarse stores
# use MIN_POINTS (10) so they remain compatible with the 6h decoder horizon at
# 5-min resampling (12 enc + 72 dec = 84 points; the 10-point floor is a
# looser, historical filter and stays for backwards compatibility).
#
# The xcoarse store is intended for the 24h decoder horizon at 10-min
# resampling: 60min / 10 + 1440min / 10 = 6 + 144 = 150 points minimum. We
# apply this stricter cut only to the xcoarse stores so the fine/coarse stores
# (and the 6h `gru_ice_headline` / `transformer_headline` checkpoints that
# read them) are NOT changed.
MIN_POINTS_XCOARSE = 150

# Latitude floor (for cross-year geographic uniformity — combined years
# include some 50-60 N data that older years don't).
LAT_FLOOR = 60.0

OLD_FORMAT_YEARS = set(range(2011, 2020))
COMBINED_FORMAT_YEARS = {2020, 2021}
ALL_YEARS = sorted(OLD_FORMAT_YEARS | COMBINED_FORMAT_YEARS)


@dataclass
class YearStats:
    year: int
    n_raw_positions: int
    n_voyages_kept: int
    n_voyages_dropped_short: int
    n_voyages_dropped_distance: int
    n_voyages_dropped_duration: int
    n_voyages_dropped_speed: int
    n_points_fine: int
    n_points_coarse: int
    duration_s: float
    # Optional fields for xcoarse store. Populated only when xcoarse was
    # requested; otherwise zeros. We keep them on the same dataclass so the
    # CLI can summarise everything in one place.
    n_voyages_kept_xcoarse: int = 0
    n_points_xcoarse: int = 0

    def __str__(self) -> str:
        xc = (
            f" voyages_xcoarse={self.n_voyages_kept_xcoarse:>8,} "
            f"pts_xcoarse={self.n_points_xcoarse:>10,}"
            if self.n_voyages_kept_xcoarse or self.n_points_xcoarse else ""
        )
        return (
            f"[voyages {self.year}] "
            f"raw_pos={self.n_raw_positions:>12,} "
            f"voyages={self.n_voyages_kept:>8,} "
            f"drop(short/dist/dur/speed)={self.n_voyages_dropped_short:,}/"
            f"{self.n_voyages_dropped_distance:,}/"
            f"{self.n_voyages_dropped_duration:,}/"
            f"{self.n_voyages_dropped_speed:,} "
            f"pts_fine={self.n_points_fine:>10,} "
            f"pts_coarse={self.n_points_coarse:>10,}"
            f"{xc}"
            f" in {self.duration_s:>6.1f}s"
        )


# ---------- IO -------------------------------------------------------------

def _is_old_format(year: int) -> bool:
    return year in OLD_FORMAT_YEARS


def _load_positions(year: int) -> pl.DataFrame:
    """Load all position records for a year, with uniform schema:
    [mmsi, ts, lon, lat, sog, cog]. >= LAT_FLOOR enforced.
    """
    if _is_old_format(year):
        src = PARQUET_DIR / "m123" / f"year={year}"
        df = pl.scan_parquet(src / "**/*.parquet").select([
            pl.col("mmsi").cast(pl.Int32),
            pl.col("ts"),
            pl.col("longitude").alias("lon").cast(pl.Float32),
            pl.col("latitude").alias("lat").cast(pl.Float32),
            pl.col("sog").cast(pl.Float32),
            pl.col("cog").cast(pl.Float32),
        ]).filter(pl.col("lat") >= LAT_FLOOR).collect()
    else:
        src = PARQUET_DIR / "combined" / f"year={year}"
        df = pl.scan_parquet(src / "**/*.parquet").select([
            pl.col("mmsi").cast(pl.Int32),
            pl.col("ts"),
            pl.col("longitude").alias("lon").cast(pl.Float32),
            pl.col("latitude").alias("lat").cast(pl.Float32),
            pl.col("sog").cast(pl.Float32),
            pl.col("cog").cast(pl.Float32),
        ]).filter(pl.col("lat") >= LAT_FLOOR).collect()
    # Drop NaN positions and clearly bad values
    df = df.filter(
        pl.col("lon").is_not_null()
        & pl.col("lat").is_not_null()
        & (pl.col("lon").abs() <= 180.0)
        & (pl.col("lat") <= 90.0)
    )
    # Sort by (mmsi, ts) — required for asof join and segmentation
    return df.sort(["mmsi", "ts"])


def _load_m5(year: int) -> pl.DataFrame | None:
    """Voyage data with destination. None for combined-format years.

    Also pulls the December of the previous year so voyages spanning new-year
    can still find the prior destination broadcast.
    """
    if not _is_old_format(year):
        return None

    src = PARQUET_DIR / "m5" / f"year={year}"
    if not src.exists():
        return None

    df = pl.scan_parquet(src / "**/*.parquet").select([
        pl.col("mmsi").cast(pl.Int32),
        pl.col("ts"),
        pl.col("destination"),
    ]).collect()

    # Optionally include December of the prior year (for voyages crossing
    # the new-year boundary). Skipped if not present.
    prior = PARQUET_DIR / "m5" / f"year={year - 1}" / "month=12"
    if prior.exists():
        prior_df = pl.scan_parquet(prior / "**/*.parquet").select([
            pl.col("mmsi").cast(pl.Int32),
            pl.col("ts"),
            pl.col("destination"),
        ]).collect()
        df = pl.concat([prior_df, df])

    # Strip whitespace, treat empty/length<2 destinations as null.
    df = df.with_columns(
        pl.col("destination").str.strip_chars().alias("destination")
    ).with_columns(
        pl.when(
            pl.col("destination").is_null() | (pl.col("destination").str.len_chars() < 2)
        ).then(None).otherwise(pl.col("destination")).alias("destination")
    )

    return df.sort(["mmsi", "ts"])


# ---------- segmentation ---------------------------------------------------

def _attach_destination(positions: pl.DataFrame, m5: pl.DataFrame | None) -> pl.DataFrame:
    """For each position, attach the most recent prior m5 destination per MMSI.
    No-op if m5 is None (combined years).
    """
    if m5 is None or m5.height == 0:
        return positions.with_columns(pl.lit(None, dtype=pl.Utf8).alias("destination"))

    return positions.join_asof(
        m5,
        left_on="ts",
        right_on="ts",
        by="mmsi",
        strategy="backward",
    )


def _assign_voyage_ids(df: pl.DataFrame, labeled: bool) -> pl.DataFrame:
    """Add a `voyage_seq` column (sequential per mmsi) splitting on:
      - gap > GAP_HOURS
      - destination change (labeled only)
      - stationary (sog < STATIONARY_SOG for > STATIONARY_MIN minutes) preceding motion.
    """
    df = df.with_columns(
        # time gap to previous row (per mmsi)
        (pl.col("ts").diff().over("mmsi").dt.total_seconds() / 3600.0).alias("_gap_h"),
        # is the row stopped?
        (pl.col("sog").fill_null(0.0) < STATIONARY_SOG).alias("_stopped"),
    )

    # Stationary-run detection. A "split" occurs at the FIRST moving row after
    # a continuous stretch of stopped rows whose duration exceeds STATIONARY_MIN.
    # Implementation: group consecutive _stopped values, then for each transition
    # from stopped->moving check the previous run's duration.
    #
    # Note (polars >= 1.30): we materialise the per-mmsi shift in its own
    # ``with_columns`` so the subsequent ``cum_sum().over("mmsi")`` doesn't
    # see a windowed-expression input (which polars 1.30+ rejects with
    # "window expression not allowed in aggregation").
    df = df.with_columns(
        pl.col("_stopped").shift(1).over("mmsi").alias("_stopped_prev")
    )
    df = df.with_columns(
        (pl.col("_stopped") != pl.col("_stopped_prev"))
        .fill_null(True)
        .alias("_state_change")
    )
    df = df.with_columns(
        pl.col("_state_change").cum_sum().over("mmsi").alias("_run_id")
    )
    # Duration of each stopped run per mmsi
    stop_dur = (
        df.filter(pl.col("_stopped"))
        .group_by(["mmsi", "_run_id"])
        .agg(
            ((pl.col("ts").max() - pl.col("ts").min()).dt.total_seconds() / 60.0)
            .alias("_stop_min")
        )
    )
    df = df.join(stop_dur, on=["mmsi", "_run_id"], how="left").with_columns(
        pl.col("_stop_min").fill_null(0.0)
    )
    # `_resume` is True at the first moving row AFTER a long stop.
    df = df.with_columns(
        (
            (~pl.col("_stopped"))
            & (pl.col("_stopped").shift(1).over("mmsi").fill_null(False))
            & (pl.col("_stop_min").shift(1).over("mmsi").fill_null(0.0) > STATIONARY_MIN)
        ).alias("_resume")
    )

    # Destination change (labeled only)
    if labeled:
        dest_change = (
            pl.col("destination") != pl.col("destination").shift(1).over("mmsi")
        ) & pl.col("destination").is_not_null() & pl.col("destination").shift(1).over("mmsi").is_not_null()
    else:
        dest_change = pl.lit(False)

    df = df.with_columns(
        (
            (pl.col("_gap_h") > GAP_HOURS)
            | dest_change
            | pl.col("_resume")
        ).fill_null(True).alias("_new_voyage")
    )

    # Cumulative sum of new-voyage flag per mmsi gives a sequential voyage number.
    df = df.with_columns(
        pl.col("_new_voyage").cum_sum().over("mmsi").alias("voyage_seq")
    )
    return df.drop([
        "_gap_h", "_stopped", "_stopped_prev", "_state_change",
        "_run_id", "_stop_min", "_resume", "_new_voyage",
    ])


# ---------- resample + voyage summary -------------------------------------

def _resample_voyage(group: pl.DataFrame, period: str) -> pl.DataFrame | None:
    """Resample a single voyage's points to the given period.

    lon/lat/sog: linear interpolation. cog: nearest (circular).
    """
    if group.height < 2:
        return None
    g = group.sort("ts")
    # group_by_dynamic + agg: mean of lat/lon/sog, last value of cog as fallback,
    # plus linear interpolation between bucket edges.
    resampled = g.group_by_dynamic("ts", every=period, closed="left").agg([
        pl.col("lon").mean().alias("lon"),
        pl.col("lat").mean().alias("lat"),
        pl.col("sog").mean().alias("sog"),
        pl.col("cog").last().alias("cog"),
        pl.col("voyage_id").first().alias("voyage_id"),
        pl.col("mmsi").first().alias("mmsi"),
    ])
    if resampled.height < 2:
        return None
    return resampled


def _voyage_summary(points: pl.DataFrame, labeled: bool) -> pl.DataFrame:
    """One row per voyage: start/end ts, distance, etc."""
    # Haversine distance per consecutive point per voyage
    points = points.with_columns([
        pl.col("lat").shift(-1).over("voyage_id").alias("_lat_n"),
        pl.col("lon").shift(-1).over("voyage_id").alias("_lon_n"),
    ])
    R_NM = 3440.065  # earth radius in nautical miles
    lat1 = points["lat"].to_numpy().astype(np.float64) * np.pi / 180
    lat2 = points["_lat_n"].to_numpy().astype(np.float64) * np.pi / 180
    lon1 = points["lon"].to_numpy().astype(np.float64) * np.pi / 180
    lon2 = points["_lon_n"].to_numpy().astype(np.float64) * np.pi / 180
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    seg_nm = (2 * R_NM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))).astype(np.float32)
    seg_nm = np.nan_to_num(seg_nm, nan=0.0)
    points = points.with_columns(pl.Series("_seg_nm", seg_nm))

    agg_cols = [
        pl.col("ts").min().alias("start_ts"),
        pl.col("ts").max().alias("end_ts"),
        pl.col("lat").first().alias("start_lat"),
        pl.col("lon").first().alias("start_lon"),
        pl.col("lat").last().alias("end_lat"),
        pl.col("lon").last().alias("end_lon"),
        pl.col("_seg_nm").sum().alias("total_distance_nm"),
        pl.col("voyage_id").count().alias("n_points"),
        pl.col("mmsi").first().alias("mmsi"),
    ]
    if labeled:
        agg_cols.append(pl.col("destination").drop_nulls().first().alias("declared_destination"))

    summary = points.group_by("voyage_id").agg(agg_cols)
    summary = summary.with_columns(
        ((pl.col("end_ts") - pl.col("start_ts")).dt.total_seconds() / 60.0).alias("duration_min")
    )
    return summary


def _filter_voyages(
    summary: pl.DataFrame, *, min_points: int = MIN_POINTS,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Apply min_points / MIN_DISTANCE_NM / MIN_DURATION_MIN / MAX_AVG_SPEED
    filters.

    The default ``min_points`` is the legacy ``MIN_POINTS`` (10), which is the
    cut applied to fine and coarse stores. The xcoarse store passes
    ``min_points=MIN_POINTS_XCOARSE`` so it carries the 24h-horizon length
    requirement.

    Returns (kept_summary, drop_reasons_dict).
    """
    # Compute avg speed in knots: nm / hours
    summary = summary.with_columns(
        (pl.col("total_distance_nm") / (pl.col("duration_min") / 60.0)).alias("avg_speed_kn")
    )

    drop_short = summary.filter(pl.col("n_points") < min_points).height
    drop_dist = summary.filter(
        (pl.col("n_points") >= min_points)
        & (pl.col("total_distance_nm") < MIN_DISTANCE_NM)
    ).height
    drop_dur = summary.filter(
        (pl.col("n_points") >= min_points)
        & (pl.col("total_distance_nm") >= MIN_DISTANCE_NM)
        & (pl.col("duration_min") < MIN_DURATION_MIN)
    ).height
    drop_speed = summary.filter(
        (pl.col("n_points") >= min_points)
        & (pl.col("total_distance_nm") >= MIN_DISTANCE_NM)
        & (pl.col("duration_min") >= MIN_DURATION_MIN)
        & (pl.col("avg_speed_kn") > MAX_AVG_SPEED_KN)
    ).height
    kept = summary.filter(
        (pl.col("n_points") >= min_points)
        & (pl.col("total_distance_nm") >= MIN_DISTANCE_NM)
        & (pl.col("duration_min") >= MIN_DURATION_MIN)
        & (pl.col("avg_speed_kn") <= MAX_AVG_SPEED_KN)
    )
    return kept, {
        "short": drop_short,
        "distance": drop_dist,
        "duration": drop_dur,
        "speed": drop_speed,
    }


# ---------- per-year orchestrator ------------------------------------------

# Set of resolution names a single process_year() invocation can write.
# - 'fine' and 'coarse' write the legacy stores (used by the 6h-horizon
#   headline checkpoints).
# - 'xcoarse' writes the new 10-min store used by the 24h-horizon models.
# - 'legacy' is the convenience alias for {fine, coarse} (the historical
#   default — nothing breaks if you don't pass --resolution).
ALL_RESOLUTIONS = ("fine", "coarse", "xcoarse")
LEGACY_RESOLUTIONS = ("fine", "coarse")


def process_year(
    year: int,
    *,
    resolutions: tuple[str, ...] = LEGACY_RESOLUTIONS,
) -> YearStats:
    """Process a single year. ``resolutions`` selects which stores to write.

    By default writes the legacy fine + coarse stores (no change from
    pre-7c behaviour). Pass ``resolutions=('xcoarse',)`` to write only the
    new 10-min store, or ``ALL_RESOLUTIONS`` to write all three.
    """
    t0 = time.time()
    labeled = _is_old_format(year)
    label_tag = "labeled" if labeled else "unlabeled"

    print(f"\n>> voyages {year} ({label_tag}) resolutions={resolutions}")
    pos = _load_positions(year)
    n_raw = pos.height
    print(f"   loaded {n_raw:,} positions >= {LAT_FLOOR} N")

    m5 = _load_m5(year)
    pos = _attach_destination(pos, m5)
    if m5 is not None:
        n_with_dest = pos.filter(pl.col("destination").is_not_null()).height
        print(f"   joined m5 destinations: {n_with_dest:,} of {n_raw:,} positions "
              f"({100*n_with_dest/n_raw:.1f}%)")

    pos = _assign_voyage_ids(pos, labeled=labeled)
    # Global voyage_id: (mmsi << 32) | voyage_seq -- unique across the year.
    pos = pos.with_columns(
        (pl.col("mmsi").cast(pl.UInt64) * 1_000_000 + pl.col("voyage_seq").cast(pl.UInt64))
        .alias("voyage_id")
    )

    # ---- shared resampler ------------------------------------------------
    def _resample_all(period: str) -> pl.DataFrame:
        # group_by_dynamic per voyage_id
        cols_to_resample = pos.select(["voyage_id", "mmsi", "ts", "lat", "lon", "sog", "cog"])
        # Polars group_by_dynamic must be called on a sorted ts; we sort within voyage.
        sorted_pos = cols_to_resample.sort(["voyage_id", "ts"])
        resampled = sorted_pos.group_by_dynamic(
            "ts", every=period, closed="left", group_by="voyage_id"
        ).agg([
            pl.col("mmsi").first().alias("mmsi"),
            pl.col("lat").mean().alias("lat"),
            pl.col("lon").mean().alias("lon"),
            pl.col("sog").mean().alias("sog"),
            pl.col("cog").last().alias("cog"),
        ])
        # carry destination through to points table for downstream convenience
        if labeled:
            voyage_dest = (
                pos.group_by("voyage_id")
                .agg(pl.col("destination").drop_nulls().first().alias("destination"))
            )
            resampled = resampled.join(voyage_dest, on="voyage_id", how="left")
        return resampled

    want_fine = "fine" in resolutions
    want_coarse = "coarse" in resolutions
    want_xcoarse = "xcoarse" in resolutions

    # ---- fine + coarse path (legacy: intersect kept ids) -----------------
    fine_points_kept = pl.DataFrame()
    coarse_points_kept = pl.DataFrame()
    drops_fine: dict[str, int] = {"short": 0, "distance": 0, "duration": 0, "speed": 0}
    n_kept = 0

    if want_fine or want_coarse:
        print("   resampling fine (1m)...")
        fine_points = _resample_all(FINE_PERIOD)
        print(f"   fine raw points: {fine_points.height:,}")

        print("   resampling coarse (5m)...")
        coarse_points = _resample_all(COARSE_PERIOD)
        print(f"   coarse raw points: {coarse_points.height:,}")

        # Voyage summary (use fine as the source; same voyage_ids in both)
        summary_fine = _voyage_summary(fine_points, labeled=labeled)
        kept_fine, drops_fine = _filter_voyages(summary_fine, min_points=MIN_POINTS)

        summary_coarse = _voyage_summary(coarse_points, labeled=labeled)
        kept_coarse, _drops_coarse = _filter_voyages(summary_coarse, min_points=MIN_POINTS)

        # Intersect kept voyage_ids (a voyage must survive both filters to be in both stores)
        kept_ids_fine = set(kept_fine["voyage_id"].to_list())
        kept_ids_coarse = set(kept_coarse["voyage_id"].to_list())
        kept_ids = kept_ids_fine & kept_ids_coarse
        n_kept = len(kept_ids)
        print(f"   voyages kept (legacy fine+coarse): {n_kept:,}  "
              f"(dropped: short={drops_fine['short']:,}, dist={drops_fine['distance']:,}, "
              f"dur={drops_fine['duration']:,}, speed={drops_fine['speed']:,})")

        kept_id_series = pl.Series(
            "voyage_id", list(kept_ids), dtype=pl.UInt64
        ).implode()
        if want_fine:
            fine_points_kept = fine_points.filter(pl.col("voyage_id").is_in(kept_id_series))
            summary_fine_kept = kept_fine.filter(pl.col("voyage_id").is_in(kept_id_series))
            _write_store(f"voyages_{label_tag}_fine", year, summary_fine_kept)
            _write_store(f"voyage_points_{label_tag}_fine", year, fine_points_kept)
        if want_coarse:
            coarse_points_kept = coarse_points.filter(pl.col("voyage_id").is_in(kept_id_series))
            summary_coarse_kept = kept_coarse.filter(pl.col("voyage_id").is_in(kept_id_series))
            _write_store(f"voyages_{label_tag}_coarse", year, summary_coarse_kept)
            _write_store(f"voyage_points_{label_tag}_coarse", year, coarse_points_kept)

    # ---- xcoarse path (independent: 10-min, 24h-horizon filter) ----------
    xcoarse_points_kept = pl.DataFrame()
    n_kept_xcoarse = 0
    if want_xcoarse:
        print("   resampling xcoarse (10m)...")
        xcoarse_points = _resample_all(XCOARSE_PERIOD)
        print(f"   xcoarse raw points: {xcoarse_points.height:,}")

        summary_xcoarse = _voyage_summary(xcoarse_points, labeled=labeled)
        kept_xcoarse, drops_xcoarse = _filter_voyages(
            summary_xcoarse, min_points=MIN_POINTS_XCOARSE,
        )
        n_kept_xcoarse = kept_xcoarse.height
        print(f"   voyages kept (xcoarse, >= {MIN_POINTS_XCOARSE} pts): "
              f"{n_kept_xcoarse:,}  "
              f"(dropped: short={drops_xcoarse['short']:,}, "
              f"dist={drops_xcoarse['distance']:,}, "
              f"dur={drops_xcoarse['duration']:,}, "
              f"speed={drops_xcoarse['speed']:,})")

        kept_id_series_x = pl.Series(
            "voyage_id", kept_xcoarse["voyage_id"].to_list(), dtype=pl.UInt64
        ).implode()
        xcoarse_points_kept = xcoarse_points.filter(
            pl.col("voyage_id").is_in(kept_id_series_x)
        )
        _write_store(f"voyages_{label_tag}_xcoarse", year, kept_xcoarse)
        _write_store(f"voyage_points_{label_tag}_xcoarse", year, xcoarse_points_kept)

    stats = YearStats(
        year=year,
        n_raw_positions=n_raw,
        n_voyages_kept=n_kept,
        n_voyages_dropped_short=drops_fine["short"],
        n_voyages_dropped_distance=drops_fine["distance"],
        n_voyages_dropped_duration=drops_fine["duration"],
        n_voyages_dropped_speed=drops_fine["speed"],
        n_points_fine=fine_points_kept.height if want_fine else 0,
        n_points_coarse=coarse_points_kept.height if want_coarse else 0,
        n_voyages_kept_xcoarse=n_kept_xcoarse,
        n_points_xcoarse=xcoarse_points_kept.height if want_xcoarse else 0,
        duration_s=time.time() - t0,
    )
    print(stats)
    return stats


def _write_store(name: str, year: int, df: pl.DataFrame) -> None:
    if df.height == 0:
        return
    out = PARQUET_DIR / name / f"year={year}"
    out.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out / "part-0.parquet", compression="zstd", compression_level=3)


# ---------- CLI ------------------------------------------------------------

def _parse_cli(argv: list[str]) -> tuple[list[int], tuple[str, ...]]:
    """Parse a small bespoke CLI: positional years (or 'all') plus an optional
    ``--resolution <fine|coarse|xcoarse|legacy|all>`` flag.

    We deliberately don't use argparse here because the original CLI accepted
    arbitrary positional year arguments and we want to keep that contract
    intact.
    """
    resolutions: tuple[str, ...] = LEGACY_RESOLUTIONS
    positional: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--resolution":
            if i + 1 >= len(argv):
                raise SystemExit("--resolution requires a value "
                                 "(fine|coarse|xcoarse|legacy|all)")
            v = argv[i + 1].lower()
            if v in ("fine", "coarse", "xcoarse"):
                resolutions = (v,)
            elif v == "legacy":
                resolutions = LEGACY_RESOLUTIONS
            elif v == "all":
                resolutions = ALL_RESOLUTIONS
            else:
                raise SystemExit(f"unknown --resolution value: {v!r}")
            i += 2
            continue
        if a.startswith("--"):
            raise SystemExit(f"unknown flag: {a}")
        positional.append(a)
        i += 1

    if not positional:
        raise SystemExit(
            "usage: python -m arctic_ais.voyages YEAR [YEAR ...] | all "
            "[--resolution fine|coarse|xcoarse|legacy|all]"
        )
    if len(positional) == 1 and positional[0] == "all":
        years = ALL_YEARS
    else:
        years = [int(p) for p in positional]
    return years, resolutions


if __name__ == "__main__":
    years, resolutions = _parse_cli(sys.argv[1:])
    for y in years:
        process_year(y, resolutions=resolutions)
