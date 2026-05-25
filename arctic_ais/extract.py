"""Stream encrypted S-AIS zips → partitioned parquet, per AIS message type.

Spire packs each yearly Arctic zip with FIVE CSVs, one per AIS message type:
  m123  Class A position reports          (cargo, tanker, passenger — main trajectory signal)
  m18   Class B position reports          (small / leisure / fishing)
  m27   Long-range position reports       (low-precision satellite-optimised)
  m5    Class A static + voyage data      (name, IMO, destination, ETA, draught) — voyage labels
  m24   Class B static data               (name, ship_type, vessel dimensions)

Each has a different schema, so we write to separate per-msg-type stores:
  data/parquet/m123/year=YYYY/month=MM/*.parquet
  data/parquet/m5/year=YYYY/*.parquet     (no monthly partition — m5 is sparse)
  ...

Design:
- Never extract CSVs to disk. Stream from the zip via stdlib zipfile +
  pyarrow's streaming CSV reader.
- Sentinel positions (lon=181, lat=91) are dropped at write time for position-bearing types.
- Timestamps are real timestamps, not strings.
- Schema is enforced per type so years stack cleanly.
"""
from __future__ import annotations

import re
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from arctic_ais.paths import PARQUET_DIR, RAW_ARCTIC_DIR, ZIP_PASSWORD


# 2011-2019: per-message-type files like `arctic_m123_2015.csv`
CONSTELLATION_RE = re.compile(r"arctic_(m\d+)_(\d{4})\.csv", re.IGNORECASE)

# 2020+: Spire switched to a unified Arctic export format with one combined CSV
# per year, e.g. `AIS_arctic_2020-01-01_2021-01-01.csv` or `AIS_2021-01-01_2022-01-01.csv`.
# This schema is a *subset* of the old one (no destination, no nav_status, no
# heading) and merges Class A / Class B / long-range into one stream.
COMBINED_RE = re.compile(
    r"AIS_(?:arctic_)?(\d{4})-(\d{2})-(\d{2})_(\d{4})-(\d{2})-(\d{2})\.csv",
    re.IGNORECASE,
)


# ---------- per-msg-type configuration --------------------------------------

@dataclass
class MsgTypeConfig:
    """How to parse and clean one AIS message type's CSV."""
    name: str                                  # e.g. "m123"
    column_types: dict[str, pa.DataType]       # subset; unknown cols get pyarrow's inferred type
    drop_columns: tuple[str, ...] = ()         # raw cols to drop after parse
    has_position: bool = True                  # if True, filter sentinel lon/lat
    rename: dict[str, str] = field(default_factory=dict)  # rename map (e.g. millisecond -> ms)
    partition_by: tuple[str, ...] = ("year", "month")     # parquet partitioning


# Common types shared by all messages.
_COMMON = {
    "unq_id_prefix": pa.string(),
    "lineno": pa.int32(),
    "mmsi": pa.int32(),
    "message_id": pa.int8(),
    "repeat_indicator": pa.int8(),
    "time": pa.string(),         # parsed to timestamp[ms] downstream
    "millisecond": pa.int16(),
}

# m123: Class A position (msg 1, 2, 3) — 20 cols
M123 = MsgTypeConfig(
    name="m123",
    column_types={
        **_COMMON,
        "navigational_status": pa.int8(),
        "rot": pa.float32(),
        "sog": pa.float32(),
        "accuracy": pa.bool_(),
        "longitude": pa.float32(),
        "latitude": pa.float32(),
        "cog": pa.float32(),
        "heading": pa.int16(),
        "maneuver": pa.int8(),
        "raim_flag": pa.bool_(),
        "communication_state": pa.int32(),
        "utc_second": pa.int8(),
        # spare is junk
    },
    drop_columns=("lineno", "spare"),
    has_position=True,
    rename={"millisecond": "ms"},
)

# m18: Class B position (msg 18) — 25 cols
# We drop the AIS protocol flag bits (unit_flag/display/dsc/band/msg22/mode/communication_flag)
# because Spire encodes them inconsistently (mix of t/f and 0/1) and they don't aid
# trajectory prediction.
M18 = MsgTypeConfig(
    name="m18",
    column_types={
        **_COMMON,
        "sog": pa.float32(),
        "accuracy": pa.bool_(),
        "longitude": pa.float32(),
        "latitude": pa.float32(),
        "cog": pa.float32(),
        "heading": pa.int16(),
        "utc_second": pa.int8(),
        "raim_flag": pa.bool_(),
        "communication_state": pa.int32(),
    },
    drop_columns=(
        "lineno", "spare", "spare2",
        "unit_flag", "display", "dsc", "band", "msg22", "mode", "communication_flag",
    ),
    has_position=True,
    rename={"millisecond": "ms"},
)

# m27: Long-range position (msg 27) — 16 cols, NO heading
M27 = MsgTypeConfig(
    name="m27",
    column_types={
        **_COMMON,
        "navigational_status": pa.int8(),
        "sog": pa.float32(),
        "accuracy": pa.bool_(),
        "longitude": pa.float32(),
        "latitude": pa.float32(),
        "cog": pa.float32(),
        "raim_flag": pa.bool_(),
    },
    drop_columns=("lineno", "spare", "gnss_status"),
    has_position=True,
    rename={"millisecond": "ms"},
)

# m5: Class A static + VOYAGE data (msg 5) — 29 cols. THIS IS WHERE DESTINATION LIVES.
# No lon/lat; sparse (~once per voyage).
#
# Note: vessel_name and destination can contain unquoted commas in some rows,
# shifting subsequent fields. Strictly-typed numeric columns then fail.
# Mitigation: keep eta_* as strings here and parse during voyage segmentation,
# where we can reject bad rows alongside other QC.
M5 = MsgTypeConfig(
    name="m5",
    column_types={
        **_COMMON,
        "vessel_name": pa.string(),
        "call_sign": pa.string(),
        "imo": pa.int32(),
        "ship_type": pa.int16(),
        "dim_bow": pa.int16(),
        "dim_stern": pa.int16(),
        "dim_port": pa.int16(),
        "dim_star": pa.int16(),
        "draught": pa.float32(),
        "destination": pa.string(),
        # All of these are 1-2 digit ints in AIS spec, but Spire's row-shift
        # bug occasionally puts non-numeric junk here. Parse as strings; cast
        # downstream in voyage segmentation where we can drop bad rows cleanly.
        "eta_month": pa.string(),
        "eta_day": pa.string(),
        "eta_hour": pa.string(),
        "eta_minute": pa.string(),
        # ais_version, sequence, fixing_device dropped — low information value
        # and same row-shift fragility.
    },
    drop_columns=(
        "lineno", "spare", "spare2",
        "ais_version", "sequence", "fixing_device",
        "trans_control", "dte", "mode",
    ),
    has_position=False,
    rename={"millisecond": "ms"},
)

# m24: Class B static (msg 24) — 20 cols
M24 = MsgTypeConfig(
    name="m24",
    column_types={
        **_COMMON,
        "vessel_name": pa.string(),
        "call_sign": pa.string(),
        "imo": pa.int32(),
        "ship_type": pa.int16(),
        "dim_bow": pa.int16(),
        "dim_stern": pa.int16(),
        "dim_port": pa.int16(),
        "dim_star": pa.int16(),
        "mother_ship_mmsi": pa.int32(),
    },
    drop_columns=("lineno", "spare", "fixing_device", "part_number", "vendor_id"),
    has_position=False,
    rename={"millisecond": "ms"},
)

# combined: 2020+ unified export. 14 cols:
#   mmsi, imo, vessel_name, datetime, time, lon, lat, cog, sog,
#   dim_bow, dim_stern, dim_star, dim_port, ship_type
# Notes:
#   - `time` is Unix epoch seconds (int); `datetime` is ISO string.
#     We use `datetime` for partitioning to match the old pipeline.
#   - vessel_name / imo / ship_type / dims are sparse — most rows are
#     position-only with these blank. Static info appears only on a subset.
#   - No destination, no navigational_status. Reduced feature set.
MCOMBINED = MsgTypeConfig(
    name="combined",
    column_types={
        "mmsi": pa.int32(),
        "imo": pa.int32(),
        "vessel_name": pa.string(),
        "datetime": pa.string(),     # parsed to `ts` in _clean_batch
        "time": pa.int64(),          # Unix epoch (kept as backup)
        "lon": pa.float32(),
        "lat": pa.float32(),
        "cog": pa.float32(),
        "sog": pa.float32(),
        "dim_bow": pa.int16(),
        "dim_stern": pa.int16(),
        "dim_star": pa.int16(),
        "dim_port": pa.int16(),
        # ship_type is a string label in 2020+ ("Fishing", "Tanker", ...),
        # not the AIS-spec integer code that older years used.
        "ship_type": pa.string(),
    },
    has_position=True,
    rename={"lon": "longitude", "lat": "latitude"},  # match m123 column names
)

CONFIGS: dict[str, MsgTypeConfig] = {
    c.name: c for c in (M123, M18, M27, M5, M24, MCOMBINED)
}


# ---------- core transform --------------------------------------------------

@dataclass
class ExtractStats:
    zip_name: str
    csv_name: str
    msg_type: str
    raw_rows: int
    kept_rows: int
    duration_s: float

    def __str__(self) -> str:
        drop_pct = 100 * (1 - self.kept_rows / max(self.raw_rows, 1))
        return (
            f"  {self.csv_name:<28} raw={self.raw_rows:>10,d} "
            f"kept={self.kept_rows:>10,d} ({drop_pct:>5.1f}% dropped) "
            f"in {self.duration_s:>6.1f}s"
        )


def _clean_batch(batch: pa.RecordBatch, cfg: MsgTypeConfig) -> pa.Table | None:
    table = pa.Table.from_batches([batch])

    # Parse timestamp. Two paths:
    #   - Old format (m123/m5/etc.): `time` is the only timestamp, ISO string.
    #   - New combined format (2020+): `datetime` is ISO string,
    #     `time` is also present as Unix epoch (int) — drop it after parsing.
    if "datetime" in table.column_names:
        ts = pc.strptime(table["datetime"], format="%Y-%m-%d %H:%M:%S", unit="ms")
        table = table.drop(["datetime"]).append_column("ts", ts)
        if "time" in table.column_names:
            # Unix-epoch backup column — redundant once we have `ts`.
            table = table.drop(["time"])
    elif "time" in table.column_names and pa.types.is_string(table["time"].type):
        ts = pc.strptime(table["time"], format="%Y-%m-%d %H:%M:%S", unit="ms")
        table = table.drop(["time"]).append_column("ts", ts)

    # Drop sentinel positions (lon=181, lat=91) for position-bearing types.
    # Combined format uses `lon`/`lat`; old format uses `longitude`/`latitude`.
    lon_col = "longitude" if "longitude" in table.column_names else "lon"
    lat_col = "latitude" if "latitude" in table.column_names else "lat"
    if cfg.has_position and lon_col in table.column_names and lat_col in table.column_names:
        lon, lat = table[lon_col], table[lat_col]
        mask = pc.and_(
            pc.and_(pc.greater_equal(lon, -180.0), pc.less_equal(lon, 180.0)),
            pc.and_(pc.greater_equal(lat, -90.0), pc.less_equal(lat, 90.0)),
        )
        # Also drop the (0,0) sentinel that some Spire combined files emit.
        mask = pc.and_(mask, pc.or_(pc.not_equal(lon, 0.0), pc.not_equal(lat, 0.0)))
        table = table.filter(mask)

    # Drop junk columns.
    drop = [c for c in cfg.drop_columns if c in table.column_names]
    if drop:
        table = table.drop(drop)

    # Rename (e.g. millisecond -> ms).
    if cfg.rename:
        new_names = [cfg.rename.get(n, n) for n in table.column_names]
        table = table.rename_columns(new_names)

    # Partition keys.
    if "ts" in table.column_names:
        year = pc.cast(pc.year(table["ts"]), pa.int16())
        month = pc.cast(pc.month(table["ts"]), pa.int8())
        table = table.append_column("year", year).append_column("month", month)

    return table if table.num_rows else None


def _read_options() -> pacsv.ReadOptions:
    return pacsv.ReadOptions(block_size=64 * 1024 * 1024)


_invalid_row_count: int = 0  # incremented by the handler, reset per CSV


def _invalid_row_handler(row) -> str:
    """Skip malformed rows (e.g. unquoted commas in vessel_name) rather than aborting.

    Spire's CSVs are not strictly quoted: ~1 row in 10^5 has an unquoted comma
    inside a string field, shifting all later columns. The data loss is negligible;
    aborting the whole year is catastrophic.
    """
    global _invalid_row_count
    _invalid_row_count += 1
    return "skip"


def _parse_options() -> pacsv.ParseOptions:
    return pacsv.ParseOptions(
        delimiter=",",
        invalid_row_handler=_invalid_row_handler,
    )


def _convert_options(cfg: MsgTypeConfig) -> pacsv.ConvertOptions:
    # `include_columns` makes pyarrow read ONLY these columns from the CSV;
    # everything else (including the AIS bit-flag mess in m18 / m24 / m5)
    # is skipped before parsing, so type-inference errors on those cols cannot happen.
    keep = list(cfg.column_types.keys())
    return pacsv.ConvertOptions(
        column_types=cfg.column_types,
        include_columns=keep,
        true_values=["t", "T", "true"],
        false_values=["f", "F", "false"],
        strings_can_be_null=True,
    )


def _msg_type_for_csv(csv_name: str) -> str | None:
    """Resolve the AIS message-type key for a given CSV name.

    Handles both the old per-msg-type format (`arctic_m123_2015.csv`) and
    the 2020+ combined format (`AIS_arctic_2020-01-01_2021-01-01.csv`).
    """
    m = CONSTELLATION_RE.match(csv_name)
    if m:
        return m.group(1).lower()
    if COMBINED_RE.match(csv_name):
        return "combined"
    return None


def _process_csv_in_zip(
    zf: zipfile.ZipFile,
    csv_name: str,
    output_root: Path,
) -> ExtractStats:
    global _invalid_row_count
    _invalid_row_count = 0
    t0 = time.time()
    msg_type = _msg_type_for_csv(csv_name)
    if msg_type is None:
        raise ValueError(f"Unexpected CSV name: {csv_name!r}")
    cfg = CONFIGS.get(msg_type)
    if cfg is None:
        raise ValueError(f"No config for AIS msg type {msg_type!r}")

    raw_rows = 0
    kept_rows = 0
    out_root = output_root / cfg.name

    # Accumulate per-partition batches, flush when large.
    pending: dict[tuple, list[pa.RecordBatch]] = {}
    FLUSH_ROWS = 2_000_000

    def _partition_key(year: int, month: int) -> tuple:
        if cfg.partition_by == ("year", "month"):
            return (year, month)
        if cfg.partition_by == ("year",):
            return (year,)
        raise NotImplementedError(cfg.partition_by)

    def _partition_dir(key: tuple) -> Path:
        if cfg.partition_by == ("year", "month"):
            return out_root / f"year={key[0]}" / f"month={key[1]:02d}"
        return out_root / f"year={key[0]}"

    def _flush(key: tuple) -> None:
        batches = pending.pop(key, None)
        if not batches:
            return
        table = pa.Table.from_batches(batches)
        # Drop partition columns from the file body (encoded in the path).
        for c in cfg.partition_by:
            if c in table.column_names:
                table = table.drop([c])
        out_dir = _partition_dir(key)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"part-{int(time.time()*1000):d}.parquet"
        pq.write_table(
            table,
            out_dir / fname,
            compression="zstd",
            compression_level=3,
            use_dictionary=True,
            data_page_size=1 * 1024 * 1024,
        )

    with zf.open(csv_name, "r", pwd=ZIP_PASSWORD) as raw:
        with pacsv.open_csv(
            raw,
            read_options=_read_options(),
            parse_options=_parse_options(),
            convert_options=_convert_options(cfg),
        ) as reader:
            for batch in reader:
                raw_rows += batch.num_rows
                tbl = _clean_batch(batch, cfg)
                if tbl is None or tbl.num_rows == 0:
                    continue

                if "year" not in tbl.column_names:
                    # Type without timestamps — write everything to a single "no_ts" partition.
                    key = (-1,) if cfg.partition_by == ("year",) else (-1, 0)
                    pending.setdefault(key, []).extend(tbl.to_batches())
                    kept_rows += tbl.num_rows
                    continue

                # Fast path: rows are usually time-sorted, so a batch is usually one (y, m).
                years_arr = tbl["year"].to_numpy(zero_copy_only=False)
                months_arr = tbl["month"].to_numpy(zero_copy_only=False)
                if years_arr.size == 0:
                    continue
                y0, m0 = int(years_arr[0]), int(months_arr[0])
                if (years_arr == y0).all() and (months_arr == m0).all():
                    key = _partition_key(y0, m0)
                    pending.setdefault(key, []).extend(tbl.to_batches())
                    kept_rows += tbl.num_rows
                    if sum(b.num_rows for b in pending[key]) >= FLUSH_ROWS:
                        _flush(key)
                else:
                    unique = sorted({(int(y), int(mn)) for y, mn in zip(years_arr, months_arr)})
                    for y, mn in unique:
                        mask = pc.and_(pc.equal(tbl["year"], y), pc.equal(tbl["month"], mn))
                        sub = tbl.filter(mask)
                        if sub.num_rows:
                            key = _partition_key(y, mn)
                            pending.setdefault(key, []).extend(sub.to_batches())
                            kept_rows += sub.num_rows
                            if sum(b.num_rows for b in pending[key]) >= FLUSH_ROWS:
                                _flush(key)

    for key in list(pending.keys()):
        _flush(key)

    stats = ExtractStats(
        zip_name=Path(zf.filename).name,
        csv_name=csv_name,
        msg_type=cfg.name,
        raw_rows=raw_rows,
        kept_rows=kept_rows,
        duration_s=time.time() - t0,
    )
    if _invalid_row_count:
        print(f"    (skipped {_invalid_row_count:,} malformed rows)")
    return stats


# ---------- public API ------------------------------------------------------

def process_zip(
    zip_path: Path,
    output_root: Path = PARQUET_DIR,
    only: Iterable[str] | None = None,
) -> list[ExtractStats]:
    """Process every (selected) CSV inside one yearly Arctic zip.

    Args:
        zip_path: path to arctic_YYYY.zip
        output_root: parquet root (default data/parquet)
        only: optional whitelist of msg types e.g. ('m123', 'm5'). None = all.
    """
    zip_path = Path(zip_path)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    only_set = set(only) if only else None
    print(f"\n[{zip_path.name}]  size={zip_path.stat().st_size / 1024**3:.2f} GB")
    all_stats: list[ExtractStats] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".csv"):
                continue
            info = zf.getinfo(name)
            if info.file_size == 0:
                print(f"  skipping empty CSV: {name}")
                continue
            msg_type = _msg_type_for_csv(name)
            if msg_type is None:
                print(f"  skipping unrecognised CSV name: {name}")
                continue
            if only_set is not None and msg_type not in only_set:
                continue
            if msg_type not in CONFIGS:
                print(f"  skipping (no config): {name}")
                continue
            stats = _process_csv_in_zip(zf, name, output_root)
            print(stats)
            all_stats.append(stats)
    return all_stats


def process_years(
    years: Iterable[int],
    output_root: Path = PARQUET_DIR,
    only: Iterable[str] | None = None,
) -> None:
    for y in years:
        zp = RAW_ARCTIC_DIR / f"arctic_{y}.zip"
        if not zp.exists():
            print(f"!! missing: {zp}")
            continue
        process_zip(zp, output_root=output_root, only=only)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("usage: python -m arctic_ais.extract YEAR [YEAR ...] [--only m123,m5]")
        sys.exit(1)
    only = None
    pos: list[str] = []
    for a in args:
        if a.startswith("--only="):
            only = tuple(x.strip() for x in a.split("=", 1)[1].split(","))
        else:
            pos.append(a)
    years: list[int] = []
    zips: list[Path] = []
    for a in pos:
        if a.isdigit() and len(a) == 4:
            years.append(int(a))
        else:
            zips.append(Path(a))
    if years:
        process_years(years, only=only)
    for z in zips:
        process_zip(z, only=only)
