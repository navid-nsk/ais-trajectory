"""Destination clustering.

The raw `declared_destination` field on labeled voyages is messy (~50 000
unique strings: real ports, fishing grounds, generic codes, typos, multiple
languages). We don't trust the strings as labels — we cluster the voyage
*end coordinates* instead, then attach a human-readable name to each cluster
from the most common destination string within it.

Outputs (written to ``data/parquet/destinations/``):

    clusters.parquet
        cluster_id      Int32          0..K-1
        cluster_name    Utf8           most common declared_destination
        center_lat      Float32        mean of end_lat for voyages in cluster
        center_lon      Float32        mean of end_lon
        n_voyages       Int32          voyage count in cluster

    dest_string_to_cluster.parquet
        declared_destination  Utf8
        cluster_id            Int32     majority-vote mapping

Plot:
    reports/destination_clusters.png      cluster centers, polar stereo

Note on the "UNK" cluster:
    Voyages whose end-point doesn't fall close to any cluster center (or
    whose declared_destination is null) are NOT given an explicit UNK
    cluster_id at clustering time — at training time the dataset assigns
    them `cluster_id = -1`. Downstream models should treat -1 as the
    out-of-vocabulary / unknown token.

Run as:
    python -m arctic_ais.models.common.destinations
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from arctic_ais.paths import PARQUET_DIR, REPORTS_DIR

# ---- configuration --------------------------------------------------------

# Min voyages required to keep a cluster. Smaller clusters are noise.
MIN_CLUSTER_VOYAGES = 50

# HDBSCAN min_cluster_size — together with MIN_CLUSTER_VOYAGES this controls
# how aggressive the grouping is. ~50 means we accept any port that has at
# least ~50 voyage arrivals across the 9-year window.
HDBSCAN_MIN_CLUSTER_SIZE = 50
HDBSCAN_MIN_SAMPLES = 10

# DBSCAN fallback (used only if hdbscan is not installed).
# eps in radians for haversine distance: 30 km / 6371 km.
DBSCAN_EPS_RAD = 30.0 / 6371.0
DBSCAN_MIN_SAMPLES = 50

# Clustering subsample size. HDBSCAN's BallTree-Boruvka cannot scale to
# millions of points (it tries to materialise an O(n^2) distance matrix on
# some internal step and explodes RAM). We cluster a random subsample, then
# assign every endpoint to its nearest cluster via a haversine BallTree —
# this is the standard pattern in production geo systems and preserves the
# spatial structure of the clusters well.
CLUSTERING_SAMPLE_SIZE = 100_000

# Max distance (km) from a cluster center for an endpoint to be considered
# "in" that cluster during the nearest-cluster assignment. Endpoints beyond
# this are treated as noise (label = -1).
ASSIGN_MAX_DISTANCE_KM = 100.0

# RNG seed for the subsample — keeps cluster builds reproducible run-to-run.
SUBSAMPLE_SEED = 0xA15

DEST_DIR = PARQUET_DIR / "destinations"
CLUSTERS_PARQUET = DEST_DIR / "clusters.parquet"
DEST_STRING_PARQUET = DEST_DIR / "dest_string_to_cluster.parquet"
CLUSTERS_PNG = REPORTS_DIR / "destination_clusters.png"
SUMMARY_MD = DEST_DIR / "summary.md"

LABELED_VOYAGES = PARQUET_DIR / "voyages_labeled_coarse"
LABELED_YEARS = range(2011, 2020)


# ---- public API -----------------------------------------------------------

def load_clusters() -> pl.DataFrame:
    """Read clusters.parquet. Raises FileNotFoundError if not yet built."""
    if not CLUSTERS_PARQUET.exists():
        raise FileNotFoundError(
            f"{CLUSTERS_PARQUET} not found. "
            f"Run `python -m arctic_ais.models.common.destinations` first."
        )
    return pl.read_parquet(CLUSTERS_PARQUET)


def load_dest_string_to_cluster() -> pl.DataFrame:
    """Read the declared_destination -> cluster_id lookup table."""
    if not DEST_STRING_PARQUET.exists():
        raise FileNotFoundError(
            f"{DEST_STRING_PARQUET} not found. "
            f"Run `python -m arctic_ais.models.common.destinations` first."
        )
    return pl.read_parquet(DEST_STRING_PARQUET)


@dataclass
class _ClusterCenters:
    """Cached cluster-center arrays for fast nearest-cluster lookup."""
    cluster_id: np.ndarray  # int32 [K]
    lat: np.ndarray         # float32 [K]
    lon: np.ndarray         # float32 [K]


_CENTERS_CACHE: Optional[_ClusterCenters] = None


def _get_centers() -> _ClusterCenters:
    global _CENTERS_CACHE
    if _CENTERS_CACHE is None:
        df = load_clusters()
        _CENTERS_CACHE = _ClusterCenters(
            cluster_id=df["cluster_id"].to_numpy().astype(np.int32),
            lat=df["center_lat"].to_numpy().astype(np.float32),
            lon=df["center_lon"].to_numpy().astype(np.float32),
        )
    return _CENTERS_CACHE


def assign_clusters(
    end_lat: np.ndarray | float,
    end_lon: np.ndarray | float,
    max_distance_km: float = 100.0,
) -> np.ndarray:
    """Snap each (end_lat, end_lon) to the nearest cluster center.

    Returns an Int32 array of cluster_ids; entries farther than
    ``max_distance_km`` from any center get -1 (unknown).

    Vectorised haversine. Accepts scalars or arrays.
    """
    centers = _get_centers()
    lat = np.atleast_1d(np.asarray(end_lat, dtype=np.float32))
    lon = np.atleast_1d(np.asarray(end_lon, dtype=np.float32))

    # Broadcast to [N, K]
    lat1 = np.radians(lat[:, None].astype(np.float64))
    lon1 = np.radians(lon[:, None].astype(np.float64))
    lat2 = np.radians(centers.lat[None, :].astype(np.float64))
    lon2 = np.radians(centers.lon[None, :].astype(np.float64))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    d_km = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))  # [N, K]

    nearest = np.argmin(d_km, axis=1)
    nearest_d = d_km[np.arange(d_km.shape[0]), nearest]
    cluster_ids = centers.cluster_id[nearest].astype(np.int32)
    cluster_ids[nearest_d > max_distance_km] = -1
    return cluster_ids


# ---- build pipeline -------------------------------------------------------

def _load_labeled_voyages() -> pl.DataFrame:
    """Read all labeled voyages 2011-2019. Keep mmsi, end_lat, end_lon,
    declared_destination."""
    frames = []
    for year in LABELED_YEARS:
        src = LABELED_VOYAGES / f"year={year}"
        if not src.exists():
            print(f"  warn: {src} missing — skipping")
            continue
        df = pl.scan_parquet(src / "**/*.parquet").select([
            pl.col("voyage_id"),
            pl.col("mmsi"),
            pl.col("end_lat").cast(pl.Float32),
            pl.col("end_lon").cast(pl.Float32),
            pl.col("declared_destination"),
        ]).collect()
        frames.append(df)
    if not frames:
        raise RuntimeError(
            f"No labeled voyages found under {LABELED_VOYAGES}. Build them with "
            f"`python -m arctic_ais.voyages all` first."
        )
    return pl.concat(frames)


def _cluster_hdbscan(coords_sample: np.ndarray) -> np.ndarray:
    """Cluster a SAMPLE of endpoints with HDBSCAN (haversine).

    Returns labels (-1 = noise) of length ``len(coords_sample)``. The caller
    is responsible for then propagating these sample labels to the full
    population via nearest-cluster assignment.
    """
    import hdbscan  # type: ignore

    # hdbscan + haversine wants radians.
    coords_rad = np.radians(coords_sample.astype(np.float64))
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric="haversine",
        cluster_selection_method="eom",
        core_dist_n_jobs=-1,
    )
    return clusterer.fit_predict(coords_rad)


def _cluster_dbscan(coords_sample: np.ndarray) -> np.ndarray:
    """Fallback if hdbscan unavailable. Clusters a SAMPLE of endpoints.

    DBSCAN with haversine has the same O(n^2) memory pathology as the
    BallTree-Boruvka path inside HDBSCAN once n gets into the millions, so
    we apply the same subsample-and-assign pattern here.
    """
    from sklearn.cluster import DBSCAN

    coords_rad = np.radians(coords_sample.astype(np.float64))
    db = DBSCAN(
        eps=DBSCAN_EPS_RAD,
        min_samples=DBSCAN_MIN_SAMPLES,
        metric="haversine",
        n_jobs=-1,
    ).fit(coords_rad)
    return db.labels_


def _cluster_sample(coords_sample: np.ndarray) -> tuple[np.ndarray, str]:
    """Cluster the SAMPLE. Try HDBSCAN, fall back to DBSCAN."""
    try:
        import hdbscan  # noqa: F401
        return _cluster_hdbscan(coords_sample), "hdbscan"
    except ImportError:
        print("  hdbscan not installed; falling back to sklearn DBSCAN")
        return _cluster_dbscan(coords_sample), "dbscan"


def _sample_indices(n_total: int, n_sample: int, seed: int) -> np.ndarray:
    """Pick up to ``n_sample`` distinct indices from ``range(n_total)``."""
    if n_total <= n_sample:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return rng.choice(n_total, size=n_sample, replace=False)


def _assign_to_nearest_center(
    coords_all: np.ndarray,
    sample_coords: np.ndarray,
    sample_labels: np.ndarray,
    max_distance_km: float = ASSIGN_MAX_DISTANCE_KM,
) -> np.ndarray:
    """Assign every point in ``coords_all`` to its nearest cluster.

    Cluster centers are computed as the haversine-mean (here: arithmetic
    mean in lat/lon, which is the same first-order approximation HDBSCAN
    itself effectively uses for compact ports) of the sample points labeled
    to each cluster. Sample points labeled -1 (noise) are ignored.

    Returns an int32 array of cluster labels parallel to ``coords_all``;
    points farther than ``max_distance_km`` from any center are labeled -1.
    """
    from sklearn.neighbors import BallTree

    raw_ids = np.unique(sample_labels[sample_labels >= 0])
    if raw_ids.size == 0:
        return np.full(coords_all.shape[0], -1, dtype=np.int32)

    # Build (lat, lon) center for each raw cluster id from the sample.
    centers_latlon = np.empty((raw_ids.size, 2), dtype=np.float64)
    for i, cid in enumerate(raw_ids):
        mask = sample_labels == cid
        centers_latlon[i, 0] = float(sample_coords[mask, 0].mean())
        centers_latlon[i, 1] = float(sample_coords[mask, 1].mean())

    # BallTree wants radians for haversine.
    centers_rad = np.radians(centers_latlon)
    tree = BallTree(centers_rad, metric="haversine")

    all_rad = np.radians(coords_all.astype(np.float64))
    dist_rad, idx = tree.query(all_rad, k=1)
    # haversine distance is in radians on the unit sphere; * R_earth -> km.
    dist_km = dist_rad[:, 0] * 6371.0
    nearest = idx[:, 0]

    labels = raw_ids[nearest].astype(np.int32)
    labels[dist_km > max_distance_km] = -1
    return labels


def _run_clustering(coords: np.ndarray) -> tuple[np.ndarray, str]:
    """Cluster all endpoints via subsample-and-assign.

    1. Random-subsample ``CLUSTERING_SAMPLE_SIZE`` points.
    2. Cluster the sample with HDBSCAN (or DBSCAN fallback).
    3. Build a BallTree of cluster centers and assign every endpoint to
       its nearest center within ``ASSIGN_MAX_DISTANCE_KM``.

    Returns (labels_for_all_points, algo_name). ``labels_for_all_points``
    is parallel to ``coords`` and uses -1 for unassigned / noise.
    """
    n_total = coords.shape[0]
    sample_idx = _sample_indices(n_total, CLUSTERING_SAMPLE_SIZE, SUBSAMPLE_SEED)
    sample_coords = coords[sample_idx]
    print(
        f"  sampled {sample_coords.shape[0]:,} / {n_total:,} endpoints "
        f"for clustering (seed={SUBSAMPLE_SEED:#x})"
    )

    sample_labels, algo = _cluster_sample(sample_coords)
    n_raw = int((np.unique(sample_labels) >= 0).sum())
    n_noise_sample = int((sample_labels < 0).sum())
    print(
        f"  {algo} on sample: {n_raw} raw clusters, "
        f"{n_noise_sample:,} noise points in sample"
    )

    print(
        f"  assigning {n_total:,} endpoints to nearest cluster center "
        f"(BallTree haversine, max {ASSIGN_MAX_DISTANCE_KM:.0f} km)..."
    )
    labels = _assign_to_nearest_center(coords, sample_coords, sample_labels)
    n_assigned = int((labels >= 0).sum())
    n_noise_all = n_total - n_assigned
    print(
        f"  assigned {n_assigned:,} / {n_total:,} endpoints "
        f"({n_noise_all:,} too far from any center -> -1)"
    )
    return labels, algo


def _summarise_clusters(
    voyages: pl.DataFrame, labels: np.ndarray
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build the two output tables.

    Returns (clusters_df, dest_string_to_cluster_df).
    """
    voyages = voyages.with_columns(pl.Series("cluster_id", labels.astype(np.int32)))

    # Drop noise and tiny clusters.
    cluster_sizes = voyages.group_by("cluster_id").len().rename({"len": "n_voyages"})
    keep_ids = (
        cluster_sizes.filter(
            (pl.col("cluster_id") >= 0) & (pl.col("n_voyages") >= MIN_CLUSTER_VOYAGES)
        )
        ["cluster_id"].to_list()
    )

    voyages = voyages.filter(pl.col("cluster_id").is_in(keep_ids))

    # Densify cluster ids: 0..K-1, sorted by descending voyage count
    sizes = (
        voyages.group_by("cluster_id").len().rename({"len": "n_voyages"})
        .sort("n_voyages", descending=True)
    )
    remap = {old: new for new, old in enumerate(sizes["cluster_id"].to_list())}
    voyages = voyages.with_columns(
        pl.col("cluster_id").replace_strict(remap, default=-1).alias("cluster_id")
    )

    # Most common destination string per cluster (excluding nulls and
    # generic noise tokens) becomes the cluster name.
    GENERIC = {"UNKNOWN", "NONE", "N/A", "NA", "??", "?", "TEST", "0", ""}

    def _best_name(group: pl.DataFrame) -> str:
        names = (
            group.filter(pl.col("declared_destination").is_not_null())
            ["declared_destination"]
            .str.to_uppercase()
            .str.strip_chars()
        )
        names = names.filter(~names.is_in(list(GENERIC)))
        if names.is_empty():
            return f"CLUSTER_{group['cluster_id'][0]}"
        # most common
        return names.value_counts(sort=True)["declared_destination"][0]

    cluster_names = []
    for cid in sorted(voyages["cluster_id"].unique().to_list()):
        sub = voyages.filter(pl.col("cluster_id") == cid)
        cluster_names.append({"cluster_id": cid, "cluster_name": _best_name(sub)})
    names_df = pl.DataFrame(cluster_names).with_columns(
        pl.col("cluster_id").cast(pl.Int32),
    )

    centers = (
        voyages.group_by("cluster_id")
        .agg([
            pl.col("end_lat").mean().alias("center_lat"),
            pl.col("end_lon").mean().alias("center_lon"),
            pl.len().alias("n_voyages"),
        ])
        .with_columns([
            pl.col("cluster_id").cast(pl.Int32),
            pl.col("center_lat").cast(pl.Float32),
            pl.col("center_lon").cast(pl.Float32),
            pl.col("n_voyages").cast(pl.Int32),
        ])
    )
    clusters_df = (
        centers.join(names_df, on="cluster_id", how="left")
        .select(["cluster_id", "cluster_name", "center_lat", "center_lon", "n_voyages"])
        .sort("n_voyages", descending=True)
    )

    # declared_destination -> cluster mapping (majority vote across the
    # voyages whose strings match).
    dest_map = (
        voyages.filter(pl.col("declared_destination").is_not_null())
        .with_columns(pl.col("declared_destination").str.to_uppercase().str.strip_chars())
        .group_by(["declared_destination", "cluster_id"])
        .len()
        .sort(["declared_destination", "len"], descending=[False, True])
        .group_by("declared_destination", maintain_order=True)
        .first()
        .select(["declared_destination", pl.col("cluster_id").cast(pl.Int32)])
    )

    return clusters_df, dest_map


def _plot_clusters(clusters: pl.DataFrame, out_path: Path) -> None:
    """North polar stereo map of cluster centers, marker area ~ n_voyages."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    fig = plt.figure(figsize=(11, 11))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180, 180, 55, 90], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#eeeeee")
    ax.add_feature(cfeature.OCEAN, facecolor="#cce5ff")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
    ax.gridlines(draw_labels=False, linewidth=0.3, color="gray", alpha=0.5)

    lats = clusters["center_lat"].to_numpy()
    lons = clusters["center_lon"].to_numpy()
    sizes = clusters["n_voyages"].to_numpy()
    # marker scaling: sqrt-ish so the largest clusters don't dominate
    s = 8.0 + 4.0 * np.sqrt(sizes)
    sc = ax.scatter(
        lons, lats, s=s, c=np.log10(sizes + 1), cmap="viridis",
        alpha=0.75, edgecolor="black", linewidth=0.3,
        transform=ccrs.PlateCarree(),
    )
    cbar = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.04)
    cbar.set_label("log10(n_voyages)")
    ax.set_title(
        f"Arctic destination clusters — {len(clusters)} clusters, "
        f"{int(sizes.sum()):,} voyages (2011-2019)"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _write_summary_md(
    clusters: pl.DataFrame, n_input: int, n_clustered: int, algo: str
) -> None:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    top = clusters.head(20)
    lines = [
        "# Destination clusters\n",
        f"- Algorithm: **{algo}** (haversine metric)",
        f"- Input voyages (2011-2019, labeled, coarse): **{n_input:,}**",
        f"- Voyages assigned to a cluster (>= {MIN_CLUSTER_VOYAGES} voyages): "
        f"**{n_clustered:,}** ({100*n_clustered/max(n_input,1):.1f}%)",
        f"- Clusters kept: **{len(clusters)}**",
        "",
        "## Top 20 clusters by voyage count",
        "",
        "| rank | cluster_id | name | lat | lon | n_voyages |",
        "|-----:|-----------:|:-----|----:|----:|----------:|",
    ]
    for i, row in enumerate(top.iter_rows(named=True), start=1):
        lines.append(
            f"| {i} | {row['cluster_id']} | {row['cluster_name']} | "
            f"{row['center_lat']:.2f} | {row['center_lon']:.2f} | "
            f"{row['n_voyages']:,} |"
        )
    lines.extend([
        "",
        "## Caveats",
        "",
        "- Clustering is purely spatial. Two distinct ports within a single "
        "harbour (or in the same fjord) may collapse into one cluster.",
        "- Cluster names are picked by majority vote of the declared "
        "destination string. They are *hints* for humans — do not rely on "
        "them being canonical port names.",
        "- Voyages whose end-point doesn't snap to any cluster are assigned "
        "`cluster_id = -1` at training time and act as an UNK token.",
        "- Voyages from 2020-2021 (unlabeled) are *not* used to build the "
        "clusters but can still be snapped via `assign_clusters()` for "
        "inference.",
    ])
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def build() -> None:
    """End-to-end pipeline: load voyages, cluster, write outputs + plot."""
    DEST_DIR.mkdir(parents=True, exist_ok=True)

    print("[destinations] loading labeled voyages 2011-2019...")
    voyages = _load_labeled_voyages()
    n_input = voyages.height
    print(f"  {n_input:,} voyages loaded")

    voyages = voyages.filter(
        pl.col("end_lat").is_not_null() & pl.col("end_lon").is_not_null()
    )
    coords = np.column_stack([
        voyages["end_lat"].to_numpy(),
        voyages["end_lon"].to_numpy(),
    ]).astype(np.float32)
    print(f"  clustering on {coords.shape[0]:,} end-points...")
    labels, algo = _run_clustering(coords)
    n_unique = int((np.unique(labels) >= 0).sum())
    print(f"  {n_unique} clusters present in full-population labels")

    clusters_df, dest_map_df = _summarise_clusters(voyages, labels)
    n_kept = int(clusters_df["n_voyages"].sum())
    print(
        f"  after MIN_CLUSTER_VOYAGES (>= {MIN_CLUSTER_VOYAGES}) filter: "
        f"{len(clusters_df)} clusters kept, covering {n_kept:,} voyages "
        f"({100*n_kept/max(coords.shape[0],1):.1f}% of endpoints)"
    )

    clusters_df.write_parquet(CLUSTERS_PARQUET, compression="zstd")
    dest_map_df.write_parquet(DEST_STRING_PARQUET, compression="zstd")
    print(f"  wrote {CLUSTERS_PARQUET}")
    print(f"  wrote {DEST_STRING_PARQUET}")

    print(f"  plotting -> {CLUSTERS_PNG}")
    _plot_clusters(clusters_df, CLUSTERS_PNG)

    _write_summary_md(clusters_df, n_input, n_kept, algo)
    print(f"  wrote {SUMMARY_MD}")


if __name__ == "__main__":
    build()
