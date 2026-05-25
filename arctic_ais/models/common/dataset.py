"""PyTorch Dataset for Arctic ship voyages.

Downstream models import ``VoyageDataset`` from this module. Stability of
this contract matters: a GRU seq2seq and a Transformer both consume it.

The dataset returns dicts containing:

    encoder_input   Float32 [encoder_len, C]   normalized [y_km, x_km, sog, sin_cog, cos_cog (, ice_conc)]
    decoder_target  Float32 [decoder_len, C]

where C = 5 by default and C = 6 when ``include_ice=True`` (the optional
sea-ice channel is in [0, 1], 0 = open water, 1 = fully ice-covered).
    encoder_dt      Float32 [encoder_len]      minutes since voyage start
    decoder_dt      Float32 [decoder_len]
    destination_id  Int64 scalar               cluster_id, or -1 for UNK
    static          Float32 [n_static_features] vessel metadata
    mmsi            Int64 scalar
    voyage_id       Int64 scalar

Two normalizations are supported via the ``normalize`` argument:
    'relative_to_start' : (lat, lon) -> (km north, km east) from the first
        encoder point. SOG/COG are passed through (SOG in knots, COG as
        sin/cos pair). This is the recommended setting for model training
        because it removes absolute-position bias.
    'world_scaled'      : lat -> (lat - 60) / 30, lon -> lon / 180.
        Stays in [-1, 1]ish for the Arctic.

Static features are exposed by ``StaticVesselFeatures``:
    [ntype_id (Long), length, gt, width, draught, length_nan, gt_nan, width_nan]
    -> floats packed into one Tensor, with ntype_id as the FIRST element.
    Models that use a categorical embedding read element 0; floats are at
    indices 1..7.

Voyage points are loaded lazily and cached per split/resolution to avoid
re-scanning the parquet store on every __getitem__. The cache structure is:

    self._points_by_voyage : dict[int (voyage_id), VoyagePoints]
    self._voyage_meta      : pl.DataFrame  (voyage_id, mmsi, n_points, ...)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import polars as pl

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "PyTorch is required for arctic_ais.models.common.dataset"
    ) from e

from arctic_ais.paths import PARQUET_DIR, STATIC_CSV
from arctic_ais.models.common.destinations import (
    assign_clusters,
    load_clusters,
    load_dest_string_to_cluster,
)
from arctic_ais.models.common.splits import load_mmsi_splits
from arctic_ais.models.common.sparsify import SparsifyConfig, SparsifyTransform

# ---- module-level cached vocab -------------------------------------------

# NTYPE vocab — populated lazily on first StaticVesselFeatures load.
# Index 0 is reserved for UNK / missing.
NTYPE_VOCAB: dict[str, int] = {"<UNK>": 0}


def _ntype_to_id(value: Optional[str]) -> int:
    if value is None or value == "":
        return 0
    if value not in NTYPE_VOCAB:
        NTYPE_VOCAB[value] = len(NTYPE_VOCAB)
    return NTYPE_VOCAB[value]


# ---- static vessel features ----------------------------------------------

@dataclass
class StaticVesselFeatures:
    """Per-MMSI vessel metadata for embeddings + numeric inputs.

    Build once with ``from_csv()``; call ``lookup(mmsi)`` to get a Float32
    tensor of length ``n_features`` (default 8: ntype_id, 4 floats,
    3 nan-flags).

    Float columns are NaN-imputed to 0.0 with a paired nan-flag bit so the
    model can tell "this is genuinely zero" from "we don't know".
    """
    n_features: int
    _ntype_by_mmsi: dict[int, int]
    _floats_by_mmsi: dict[int, np.ndarray]   # length 7: 4 floats + 3 nan-flags
    _default: np.ndarray                     # length n_features

    FLOAT_COLS = ("MT_LENGTH", "MT_GT", "MT_WIDTH", "MT_DRAUGHT_MAX")
    NAN_FLAG_COLS = ("MT_LENGTH", "MT_GT", "MT_WIDTH")  # draught usually present, less informative

    @classmethod
    def from_csv(cls, path: Path = STATIC_CSV) -> "StaticVesselFeatures":
        """Read static_data_sais_N60_*.csv and build the lookup tables.

        If the CSV is missing we still return an empty instance that hands
        out an all-zero default vector — useful for unit tests.
        """
        n_features = 1 + len(cls.FLOAT_COLS) + len(cls.NAN_FLAG_COLS)  # 8
        default = np.zeros(n_features, dtype=np.float32)

        if not path.exists():
            return cls(n_features=n_features, _ntype_by_mmsi={}, _floats_by_mmsi={},
                       _default=default)

        df = pl.read_csv(
            path,
            infer_schema_length=10_000,
            ignore_errors=True,
        )

        # Keep only the columns we need and a single row per mmsi (first).
        keep_cols = ["mmsi", "NTYPE"] + list(cls.FLOAT_COLS)
        df = df.select([c for c in keep_cols if c in df.columns])
        df = df.with_columns(pl.col("mmsi").cast(pl.Int32, strict=False))
        df = df.unique(subset=["mmsi"], keep="first")

        ntype_by_mmsi: dict[int, int] = {}
        floats_by_mmsi: dict[int, np.ndarray] = {}

        # Pre-populate NTYPE_VOCAB deterministically (sorted by string).
        ntypes_sorted = (
            df.select(pl.col("NTYPE").drop_nulls().unique().sort()).to_series().to_list()
            if "NTYPE" in df.columns else []
        )
        for nt in ntypes_sorted:
            _ntype_to_id(nt)

        for row in df.iter_rows(named=True):
            mmsi = row.get("mmsi")
            if mmsi is None:
                continue
            mmsi = int(mmsi)
            ntype_by_mmsi[mmsi] = _ntype_to_id(row.get("NTYPE"))

            # Floats: imputed 0.0 with NaN flags
            floats = np.zeros(len(cls.FLOAT_COLS) + len(cls.NAN_FLAG_COLS),
                              dtype=np.float32)
            for i, col in enumerate(cls.FLOAT_COLS):
                v = row.get(col)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    pass  # leave 0.0
                else:
                    floats[i] = float(v)
            for j, col in enumerate(cls.NAN_FLAG_COLS):
                v = row.get(col)
                is_nan = v is None or (isinstance(v, float) and np.isnan(v))
                floats[len(cls.FLOAT_COLS) + j] = 1.0 if is_nan else 0.0
            floats_by_mmsi[mmsi] = floats

        return cls(
            n_features=n_features,
            _ntype_by_mmsi=ntype_by_mmsi,
            _floats_by_mmsi=floats_by_mmsi,
            _default=default,
        )

    def lookup(self, mmsi: int) -> np.ndarray:
        """Return [n_features] float32. First element is the ntype_id (cast to
        float for tensor packing; model embeds it as int)."""
        ntype = self._ntype_by_mmsi.get(int(mmsi), 0)
        floats = self._floats_by_mmsi.get(int(mmsi))
        if floats is None:
            return self._default.copy()
        out = np.empty(self.n_features, dtype=np.float32)
        out[0] = float(ntype)
        out[1:] = floats
        return out


# ---- helpers --------------------------------------------------------------

def _voyages_dir(resolution: str, labeled: bool) -> Path:
    if resolution not in ("coarse", "fine", "xcoarse"):
        raise ValueError(
            f"resolution must be 'coarse', 'fine', or 'xcoarse', got {resolution!r}"
        )
    tag = "labeled" if labeled else "unlabeled"
    return PARQUET_DIR / f"voyages_{tag}_{resolution}"


def _points_dir(resolution: str, labeled: bool,
                with_ice: bool = False) -> Path:
    """Return the voyage-points parquet dir for a (resolution, labeled,
    with_ice) combo.

    ``with_ice=True`` -> the ``_ice`` sibling produced by
    ``arctic_ais.sea_ice.attach_to_voyages``. The original (non-ice) store
    is untouched.
    """
    tag = "labeled" if labeled else "unlabeled"
    suffix = "_ice" if with_ice else ""
    return PARQUET_DIR / f"voyage_points_{tag}_{resolution}{suffix}"


def _resolution_minutes(resolution: str) -> float:
    """Minutes per step for each resampling resolution.

    fine    = 1 min  (legacy, used by voyage_points_*_fine)
    coarse  = 5 min  (legacy, used by voyage_points_*_coarse, 6h-horizon models)
    xcoarse = 10 min (added in 7c, used by voyage_points_*_xcoarse, 24h-horizon)
    """
    if resolution == "fine":
        return 1.0
    if resolution == "coarse":
        return 5.0
    if resolution == "xcoarse":
        return 10.0
    raise ValueError(f"unknown resolution: {resolution!r}")


def _world_scale(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map Arctic lat/lon to roughly [-1, 1]."""
    return (lat - 60.0) / 30.0, lon / 180.0


def _relative_to_start_km(
    lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Small-displacement equirectangular: km north, km east from (lat0, lon0)."""
    k_lat = 111.0
    k_lon = 111.0 * np.cos(np.radians(lat0))
    return (lat - lat0) * k_lat, (lon - lon0) * k_lon


# ---- the Dataset ----------------------------------------------------------

SAMPLE_STRATEGY = Literal["random", "voyage_start"]
NORMALIZE = Literal["relative_to_start", "world_scaled"]
RESOLUTION = Literal["coarse", "fine", "xcoarse"]
SPLIT = Literal["train", "val", "test"]


class VoyageDataset(Dataset):
    """Per-voyage trajectory dataset for encoder/decoder training.

    Each item is a single (encoder_window, decoder_window) pair drawn from
    one voyage. Voyages shorter than encoder+decoder are dropped at index
    time.

    Args:
        split: 'train' | 'val' | 'test'.
        resolution: 'coarse' (5 min) or 'fine' (1 min). Coarse is the
            default — fine has ~5x more points and isn't recommended for
            early experiments.
        encoder_horizon_min: input window length in minutes. Default 60
            (12 coarse points / 60 fine points).
        decoder_horizon_min: prediction window length in minutes. Default
            360 (= 6 h ahead).
        sample_strategy: 'random' picks a random valid (encoder, decoder)
            window inside each voyage; 'voyage_start' anchors the encoder
            at the voyage start. Random is the right call for training;
            voyage_start is useful for validation/visualisation.
        normalize: 'relative_to_start' or 'world_scaled' (see module
            docstring).
        include_unlabeled: when True, also include voyages_unlabeled_*
            from 2020-2021. They will all be assigned ``destination_id =
            -1`` (UNK). Use this for self-supervised pre-training.
        years: optional iterable restricting which years to load (handy
            for debugging). None = all available.
        static_features: an already-built StaticVesselFeatures, or None
            to build on demand from the default CSV.
        seed: only used when sample_strategy='random'.
        max_voyages: cap on number of voyages (for smoke tests). None =
            no cap.
        include_ice: when True, load from the ``voyage_points_*_<resolution>
            _ice`` sibling parquet store (produced by
            ``arctic_ais.sea_ice.attach_to_voyages``) and expose
            ``ice_conc`` as the 6th per-step channel in ``encoder_input``
            and ``decoder_target``. ``n_input_features`` then returns 6.
            Default False (preserves the baseline 5-channel contract).

    Lazy IO:
        Voyage-point parquet files are read once per (year, split,
        resolution) on first access and held in memory as dict-of-arrays
        per voyage_id. For coarse 2011-2019 + 2020-2021 this is roughly
        4-5 GB; if that's too much, instantiate with
        ``include_unlabeled=False`` and a single year via ``years=``.
    """

    def __init__(
        self,
        split: SPLIT,
        resolution: RESOLUTION = "coarse",
        encoder_horizon_min: int = 60,
        decoder_horizon_min: int = 360,
        sample_strategy: SAMPLE_STRATEGY = "random",
        normalize: NORMALIZE = "relative_to_start",
        include_unlabeled: bool = False,
        years: Optional[list[int]] = None,
        static_features: Optional[StaticVesselFeatures] = None,
        seed: int = 0,
        max_voyages: Optional[int] = None,
        include_ice: bool = False,
        mmsi_subset: Optional[list[int]] = None,
        sparsify: Optional[SparsifyConfig] = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.split = split
        self.resolution = resolution
        self.encoder_horizon_min = int(encoder_horizon_min)
        self.decoder_horizon_min = int(decoder_horizon_min)
        self.sample_strategy = sample_strategy
        self.normalize = normalize
        self.include_unlabeled = include_unlabeled
        self.include_ice = bool(include_ice)
        self._rng = np.random.default_rng(seed)
        # Optional per-MMSI restriction (e.g. a single NTYPE class). The set
        # is intersected with each split's MMSIs in ``_load_split``.
        self._mmsi_subset: Optional[set[int]] = (
            {int(m) for m in mmsi_subset} if mmsi_subset is not None else None
        )

        step = _resolution_minutes(resolution)
        self.encoder_len = max(2, int(round(encoder_horizon_min / step)))
        self.decoder_len = max(1, int(round(decoder_horizon_min / step)))
        self._step_min = step

        # Optional missing-point-reconstruction transform. When set, the
        # voyage's dense vertices are split into (sparse_input, holdout)
        # at __getitem__ time and the dataset return-dict gains four
        # extra fields. The held-out vertices NEVER appear in the
        # ``encoder_input`` / ``sparse_input`` tensor — guaranteed by the
        # SparsifyTransform contract. Default ``None`` preserves the
        # baseline (encoder, decoder) behaviour bit-for-bit.
        self.sparsify_config: Optional[SparsifyConfig] = sparsify
        self._sparsifier: Optional[SparsifyTransform] = (
            SparsifyTransform(sparsify) if sparsify is not None else None
        )

        # Static features: built once, shared by the whole dataset.
        self._static = static_features or StaticVesselFeatures.from_csv()

        # Splits + destinations.
        self._mmsi_splits = load_mmsi_splits()
        try:
            self._dest_str_to_cluster = load_dest_string_to_cluster()
        except FileNotFoundError:
            self._dest_str_to_cluster = pl.DataFrame(
                {"declared_destination": [], "cluster_id": []},
                schema={"declared_destination": pl.Utf8, "cluster_id": pl.Int32},
            )
        try:
            _ = load_clusters()  # warm assign_clusters() cache
        except FileNotFoundError:
            pass  # OK for include_unlabeled=True on a fresh setup; cluster=-1

        # Voyage metadata + per-voyage point arrays.
        self._voyage_meta, self._points_by_voyage = self._load_split(
            years=years, max_voyages=max_voyages,
        )

        # Per-voyage cluster id (precomputed once).
        self._cluster_by_voyage = self._compute_voyage_clusters()

    # ---- loading ----------------------------------------------------------

    def _voyage_meta_for_year(
        self, year: int, labeled: bool
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Load voyages_* and voyage_points_* parquets for one year."""
        v_path = _voyages_dir(self.resolution, labeled) / f"year={year}"
        p_path = _points_dir(
            self.resolution, labeled, with_ice=self.include_ice
        ) / f"year={year}"
        if not v_path.exists() or not p_path.exists():
            return pl.DataFrame(), pl.DataFrame()

        v_cols = [
            pl.col("voyage_id"),
            pl.col("mmsi").cast(pl.Int32),
            pl.col("end_lat").cast(pl.Float32),
            pl.col("end_lon").cast(pl.Float32),
            pl.col("n_points").cast(pl.UInt32),
        ]
        if labeled:
            v_cols.append(pl.col("declared_destination"))

        voyages = pl.scan_parquet(v_path / "**/*.parquet").select(v_cols).collect()

        p_cols = [
            pl.col("voyage_id"),
            pl.col("mmsi").cast(pl.Int32),
            pl.col("ts"),
            pl.col("lat").cast(pl.Float32),
            pl.col("lon").cast(pl.Float32),
            pl.col("sog").cast(pl.Float32),
            pl.col("cog").cast(pl.Float32),
        ]
        if self.include_ice:
            p_cols.append(pl.col("ice_conc").cast(pl.Float32))
        points = pl.scan_parquet(p_path / "**/*.parquet").select(p_cols).collect()
        return voyages, points

    def _load_split(
        self, years: Optional[list[int]], max_voyages: Optional[int]
    ) -> tuple[pl.DataFrame, dict[int, dict[str, np.ndarray]]]:
        """Read all voyages + points for this split, returning:
            meta: pl.DataFrame  (voyage_id, mmsi, end_lat, end_lon,
                                 declared_destination_or_null)
            points: dict[voyage_id, dict] with keys ts_min, lat, lon, sog, cog
                where ts_min = minutes since voyage start (Float32).
        """
        target_mmsis = set(
            self._mmsi_splits.filter(pl.col("split") == self.split)["mmsi"].to_list()
        )
        # Intersect with mmsi_subset (if supplied). Empty intersection ->
        # empty dataset, which is fine (downstream will raise/skip naturally).
        if self._mmsi_subset is not None:
            target_mmsis = target_mmsis & self._mmsi_subset

        labeled_years = (
            [y for y in range(2011, 2020) if (years is None or y in years)]
        )
        meta_frames: list[pl.DataFrame] = []
        points_frames: list[pl.DataFrame] = []

        for year in labeled_years:
            v, p = self._voyage_meta_for_year(year, labeled=True)
            if v.height == 0:
                continue
            v = v.filter(pl.col("mmsi").is_in(list(target_mmsis)))
            if v.height == 0:
                continue
            keep_ids = v["voyage_id"]
            p = p.filter(pl.col("voyage_id").is_in(keep_ids))
            meta_frames.append(v)
            points_frames.append(p)

        if self.include_unlabeled:
            unlabeled_years = (
                [y for y in (2020, 2021) if (years is None or y in years)]
            )
            for year in unlabeled_years:
                v, p = self._voyage_meta_for_year(year, labeled=False)
                if v.height == 0:
                    continue
                v = v.filter(pl.col("mmsi").is_in(list(target_mmsis)))
                if v.height == 0:
                    continue
                v = v.with_columns(pl.lit(None, dtype=pl.Utf8).alias("declared_destination"))
                keep_ids = v["voyage_id"]
                p = p.filter(pl.col("voyage_id").is_in(keep_ids))
                meta_frames.append(v)
                points_frames.append(p)

        if not meta_frames:
            meta = pl.DataFrame(schema={
                "voyage_id": pl.UInt64, "mmsi": pl.Int32,
                "end_lat": pl.Float32, "end_lon": pl.Float32,
                "n_points": pl.UInt32, "declared_destination": pl.Utf8,
            })
        else:
            meta = pl.concat(meta_frames, how="diagonal_relaxed")

        # Apply min-length filter so __getitem__ never needs to retry.
        min_pts = self.encoder_len + self.decoder_len
        meta = meta.filter(pl.col("n_points") >= min_pts)

        if max_voyages is not None and meta.height > max_voyages:
            meta = meta.head(max_voyages)

        # Build the per-voyage point cache as a dict.
        points_by_voyage: dict[int, dict[str, np.ndarray]] = {}
        keep_ids_set = set(meta["voyage_id"].to_list())
        if points_frames:
            all_points = pl.concat(points_frames, how="diagonal_relaxed")
            all_points = all_points.filter(pl.col("voyage_id").is_in(list(keep_ids_set)))
            # Sort once per voyage_id then split.
            all_points = all_points.sort(["voyage_id", "ts"])
            # Convert to numpy once and slice per voyage by group offsets.
            arr_voyage = all_points["voyage_id"].to_numpy()
            arr_lat = all_points["lat"].to_numpy()
            arr_lon = all_points["lon"].to_numpy()
            arr_sog = all_points["sog"].fill_null(0.0).to_numpy()
            arr_cog = all_points["cog"].fill_null(0.0).to_numpy()
            arr_ts = all_points["ts"].to_numpy().astype("datetime64[ns]")
            # Optional ice channel. Filled with 0.0 for NaN (matches the
            # write-time convention in attach_to_voyages, but be defensive
            # against any leftover NaN that survived the parquet round-trip).
            if self.include_ice and "ice_conc" in all_points.columns:
                arr_ice = all_points["ice_conc"].fill_null(0.0).to_numpy()
            else:
                arr_ice = None

            # Find boundaries (sorted by voyage_id).
            # For polars sort([voyage_id, ts]), adjacent same-voyage rows are
            # contiguous.
            changes = np.flatnonzero(np.diff(arr_voyage) != 0) + 1
            starts = np.concatenate([[0], changes])
            ends = np.concatenate([changes, [len(arr_voyage)]])
            for s, e in zip(starts, ends):
                vid = int(arr_voyage[s])
                ts_seg = arr_ts[s:e]
                # Convert to minutes since voyage start as float32.
                ts0 = ts_seg[0]
                dt_min = ((ts_seg - ts0).astype("timedelta64[s]").astype(np.float64) / 60.0
                          ).astype(np.float32)
                entry = {
                    "ts_min": dt_min,
                    "lat": arr_lat[s:e].astype(np.float32),
                    "lon": arr_lon[s:e].astype(np.float32),
                    "sog": arr_sog[s:e].astype(np.float32),
                    "cog": arr_cog[s:e].astype(np.float32),
                }
                if arr_ice is not None:
                    entry["ice"] = arr_ice[s:e].astype(np.float32)
                points_by_voyage[vid] = entry

        # Final pass: drop voyages that didn't make it into the points cache
        # (defensive — happens if some voyage_id is in meta but not points).
        present = list(points_by_voyage.keys())
        meta = meta.filter(pl.col("voyage_id").is_in(present))
        return meta, points_by_voyage

    # ---- destination -> cluster_id  --------------------------------------

    def _compute_voyage_clusters(self) -> dict[int, int]:
        """Per-voyage cluster id. Priority:
            1. declared_destination string -> majority cluster (if known).
            2. else snap end_lat/end_lon to nearest cluster center.
            3. else -1 (UNK).
        """
        if self._voyage_meta.height == 0:
            return {}

        # String-based lookup.
        try:
            cluster_df = load_clusters()
            _ = cluster_df  # touched to ensure file exists for assign_clusters
            has_clusters = True
        except FileNotFoundError:
            has_clusters = False

        voyage_ids = self._voyage_meta["voyage_id"].to_numpy()
        end_lat = self._voyage_meta["end_lat"].to_numpy()
        end_lon = self._voyage_meta["end_lon"].to_numpy()
        dest_strs = self._voyage_meta["declared_destination"].to_list()

        cluster_by_voyage: dict[int, int] = {}

        if not has_clusters:
            for vid in voyage_ids:
                cluster_by_voyage[int(vid)] = -1
            return cluster_by_voyage

        # String table for fast dict lookup.
        if self._dest_str_to_cluster.height > 0:
            str_to_cluster: dict[str, int] = dict(zip(
                self._dest_str_to_cluster["declared_destination"].to_list(),
                self._dest_str_to_cluster["cluster_id"].to_list(),
            ))
        else:
            str_to_cluster = {}

        # Spatial fallback in one vectorised call.
        spatial_ids = assign_clusters(end_lat, end_lon)

        for i, vid in enumerate(voyage_ids):
            cid = -1
            ds = dest_strs[i]
            if ds is not None:
                key = ds.strip().upper()
                if key in str_to_cluster:
                    cid = int(str_to_cluster[key])
            if cid < 0:
                cid = int(spatial_ids[i])
            cluster_by_voyage[int(vid)] = cid

        return cluster_by_voyage

    # ---- pytorch interface -----------------------------------------------

    def __len__(self) -> int:
        return self._voyage_meta.height

    # ---- sparsify (reconstruction-experiment) path -----------------------

    def _build_sparsify_item(
        self,
        vid: int,
        mmsi: int,
        points: dict[str, np.ndarray],
    ) -> dict[str, "torch.Tensor"]:
        """Item path for the missing-point reconstruction experiment.

        Splits the full voyage into (sparse_input, holdout_target) via
        ``SparsifyTransform`` and returns both, plus the per-vertex
        timestamps needed by an interpolation-style decoder. The held-out
        vertices are written ONLY into ``decoder_target`` / ``holdout_*``
        keys — never into ``encoder_input`` / ``sparse_input``.
        """
        assert self._sparsifier is not None  # for type-checkers; gated by caller

        lat = points["lat"]
        lon = points["lon"]
        sog = points["sog"]
        cog = points["cog"]
        ts_min = points["ts_min"]
        n = lat.shape[0]

        # Stack per-step channels in the same order the baseline returns
        # them so models can share the input projection layer.
        cog_rad = np.radians(cog.astype(np.float32))
        chans = [
            lat.astype(np.float32),                  # 0: lat (raw, for back-projection)
            lon.astype(np.float32),                  # 1: lon (raw)
            sog.astype(np.float32),                  # 2: sog
            np.sin(cog_rad).astype(np.float32),      # 3: sin(cog)
            np.cos(cog_rad).astype(np.float32),      # 4: cos(cog)
        ]
        if self.include_ice:
            ice = points.get("ice")
            if ice is None:
                chans.append(np.zeros(n, dtype=np.float32))
            else:
                chans.append(ice.astype(np.float32))
        dense = np.stack(chans, axis=-1)  # [n, C]

        split = self._sparsifier(dense, ts_min=ts_min, voyage_id=vid)
        sparse_raw = split["sparse_input"]
        holdout_raw = split["holdout_target"]
        sparse_ts = split["sparse_ts"]
        holdout_ts = split["holdout_ts"]
        sparse_mask = split["sparse_mask"]

        # Anchor for normalisation = first KEPT vertex's lat/lon. This is
        # what the model actually sees first, so all relative offsets are
        # measured from there.
        if sparse_raw.shape[0] == 0:
            # Pathological voyage: keep at least the first dense vertex
            # so downstream tensor ops don't crash. The caller's
            # min_kept_points filter should have prevented this.
            lat0_val = float(lat[0])
            lon0_val = float(lon[0])
        else:
            lat0_val = float(sparse_raw[0, 0])
            lon0_val = float(sparse_raw[0, 1])

        def _normalize(arr: np.ndarray) -> np.ndarray:
            if arr.shape[0] == 0:
                return arr.copy()
            out = arr.copy()
            if self.normalize == "world_scaled":
                y, x = _world_scale(arr[:, 0], arr[:, 1])
            else:
                y, x = _relative_to_start_km(arr[:, 0], arr[:, 1], lat0_val, lon0_val)
            out[:, 0] = y.astype(np.float32)
            out[:, 1] = x.astype(np.float32)
            return out

        sparse_arr = _normalize(sparse_raw).astype(np.float32, copy=False)
        holdout_arr = _normalize(holdout_raw).astype(np.float32, copy=False)

        static_arr = self._static.lookup(mmsi)
        dest_id = self._cluster_by_voyage.get(vid, -1)

        return {
            # Sparsify aliases for clarity in downstream code…
            "sparse_input": torch.from_numpy(sparse_arr),
            "sparse_input_dt": torch.from_numpy(sparse_ts.astype(np.float32)),
            "holdout_target": torch.from_numpy(holdout_arr),
            "holdout_target_dt": torch.from_numpy(holdout_ts.astype(np.float32)),
            "sparse_mask": torch.from_numpy(sparse_mask),
            # …and aliases that match the baseline ``encoder_input`` /
            # ``decoder_target`` contract so any existing model that
            # consumes the dataset can be re-pointed at the
            # reconstruction task without renaming tensors.
            "encoder_input": torch.from_numpy(sparse_arr),
            "decoder_target": torch.from_numpy(holdout_arr),
            "encoder_dt": torch.from_numpy(sparse_ts.astype(np.float32)),
            "decoder_dt": torch.from_numpy(holdout_ts.astype(np.float32)),
            "destination_id": torch.tensor(dest_id, dtype=torch.long),
            "static": torch.from_numpy(static_arr),
            "mmsi": torch.tensor(mmsi, dtype=torch.long),
            "voyage_id": torch.tensor(vid, dtype=torch.long),
            "lat0": torch.tensor(lat0_val, dtype=torch.float32),
            "lon0": torch.tensor(lon0_val, dtype=torch.float32),
            # padding_mask covers (sparse + holdout) concatenated, for
            # callers that pack both windows together.
            "padding_mask": torch.ones(
                sparse_arr.shape[0] + holdout_arr.shape[0], dtype=torch.bool
            ),
        }

    def __getitem__(self, idx: int) -> dict[str, "torch.Tensor"]:
        vid = int(self._voyage_meta["voyage_id"][idx])
        mmsi = int(self._voyage_meta["mmsi"][idx])
        points = self._points_by_voyage[vid]

        # Sparsify branch: instead of slicing a (encoder, decoder) window
        # we partition the FULL voyage into (sparse_input, holdout_target).
        # The held-out vertices are never written into encoder_input.
        if self._sparsifier is not None:
            return self._build_sparsify_item(vid, mmsi, points)

        n = len(points["lat"])
        enc, dec = self.encoder_len, self.decoder_len
        # `start` is the index of the first encoder step.
        if self.sample_strategy == "voyage_start":
            start = 0
        else:  # random
            max_start = n - enc - dec
            start = 0 if max_start <= 0 else int(self._rng.integers(0, max_start + 1))

        enc_slice = slice(start, start + enc)
        dec_slice = slice(start + enc, start + enc + dec)

        # Raw values.
        lat = points["lat"]
        lon = points["lon"]
        sog = points["sog"]
        cog = points["cog"]
        ts_min = points["ts_min"]

        enc_lat = lat[enc_slice]
        enc_lon = lon[enc_slice]
        dec_lat = lat[dec_slice]
        dec_lon = lon[dec_slice]

        # Normalize.
        if self.normalize == "world_scaled":
            enc_y, enc_x = _world_scale(enc_lat, enc_lon)
            dec_y, dec_x = _world_scale(dec_lat, dec_lon)
        else:  # relative_to_start
            lat0 = float(enc_lat[0])
            lon0 = float(enc_lon[0])
            enc_y, enc_x = _relative_to_start_km(enc_lat, enc_lon, lat0, lon0)
            dec_y, dec_x = _relative_to_start_km(dec_lat, dec_lon, lat0, lon0)

        # COG -> sin/cos. cog stored in degrees [0, 360).
        cog_rad_enc = np.radians(cog[enc_slice].astype(np.float32))
        cog_rad_dec = np.radians(cog[dec_slice].astype(np.float32))

        enc_channels = [
            enc_y.astype(np.float32),
            enc_x.astype(np.float32),
            sog[enc_slice].astype(np.float32),
            np.sin(cog_rad_enc),
            np.cos(cog_rad_enc),
        ]
        dec_channels = [
            dec_y.astype(np.float32),
            dec_x.astype(np.float32),
            sog[dec_slice].astype(np.float32),
            np.sin(cog_rad_dec),
            np.cos(cog_rad_dec),
        ]
        # Optional 6th channel: sea ice concentration in [0, 1].
        if self.include_ice:
            ice = points.get("ice")
            if ice is None:
                # Source partition did not carry an ice column even though
                # the caller asked for it. Emit zeros so the tensor shape is
                # still 6 — this happens if include_ice=True is paired with
                # a year that wasn't yet processed by attach_to_voyages.
                enc_channels.append(np.zeros(self.encoder_len, dtype=np.float32))
                dec_channels.append(np.zeros(self.decoder_len, dtype=np.float32))
            else:
                enc_channels.append(ice[enc_slice].astype(np.float32))
                dec_channels.append(ice[dec_slice].astype(np.float32))

        enc_arr = np.stack(enc_channels, axis=-1)
        dec_arr = np.stack(dec_channels, axis=-1)

        enc_dt = ts_min[enc_slice].astype(np.float32)
        dec_dt = ts_min[dec_slice].astype(np.float32)

        static_arr = self._static.lookup(mmsi)

        dest_id = self._cluster_by_voyage.get(vid, -1)

        # Per-voyage anchor (encoder-window first lat/lon). Used by the model
        # to back-project predicted (y_km, x_km) to (lat, lon) — see
        # arctic_ais.models.common.projections. Even under 'world_scaled'
        # normalisation we keep these so downstream code has a unified anchor.
        lat0_val = float(enc_lat[0])
        lon0_val = float(enc_lon[0])

        # Padding mask: True for real points, False for padded slots. With
        # the strict pre-filter we currently always have full-length windows,
        # so the mask is all-True. The field exists so the reconstruction
        # experiment in phase 7d (which will allow variable-length windows)
        # doesn't need a separate dataset variant.
        padding_mask = np.ones(self.encoder_len + self.decoder_len, dtype=bool)

        return {
            "encoder_input": torch.from_numpy(enc_arr),
            "decoder_target": torch.from_numpy(dec_arr),
            "encoder_dt": torch.from_numpy(enc_dt),
            "decoder_dt": torch.from_numpy(dec_dt),
            "destination_id": torch.tensor(dest_id, dtype=torch.long),
            "static": torch.from_numpy(static_arr),
            "mmsi": torch.tensor(mmsi, dtype=torch.long),
            "voyage_id": torch.tensor(vid, dtype=torch.long),
            "lat0": torch.tensor(lat0_val, dtype=torch.float32),
            "lon0": torch.tensor(lon0_val, dtype=torch.float32),
            "padding_mask": torch.from_numpy(padding_mask),
        }

    # ---- convenience -----------------------------------------------------

    @property
    def n_static_features(self) -> int:
        return self._static.n_features

    @property
    def n_input_features(self) -> int:
        """Per-step channel count of encoder_input / decoder_target.

        5 by default: [y_km, x_km, sog, sin_cog, cos_cog].
        6 when ``include_ice=True``: 5 baseline channels + ``ice_conc``.
        """
        return 6 if self.include_ice else 5

    @property
    def n_clusters(self) -> int:
        """Number of destination clusters (0..n_clusters-1), exclusive of UNK."""
        try:
            return load_clusters().height
        except FileNotFoundError:
            return 0
