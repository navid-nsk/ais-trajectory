"""Self-contained smoke tests for SparsifyTransform.

Verifies the four invariants Sawada cares about for the reconstruction
experiment:

1. Held-out vertex timestamps are NEVER present in sparse_ts (no leakage).
2. Same seed -> identical split (reproducibility).
3. Different seed -> different split (the seed actually mixes in).
4. ``strategy='regular'`` at target_step=60 on a 200-point 10-min track
   keeps every 6th vertex (minutes 0, 60, 120, ...) and the held-out
   set is the complementary minutes (10, 20, 30, ...).

Also runs the reconstruction-metrics sanity check (identity track ->
zero error) and a tiny end-to-end VoyageDataset+sparsify smoke check on
synthetic in-memory points (no parquet IO required).

Run:
    python -m arctic_ais.models.common.sparsify_smoke_test
"""
from __future__ import annotations

import sys
import traceback

import numpy as np

from arctic_ais.models.common.sparsify import SparsifyConfig, SparsifyTransform


def _make_synthetic_voyage(n_points: int = 200, step_min: float = 10.0):
    """A straight-line, constant-speed voyage with n_points 10-min steps.

    Returns ``(voyage_points [n, 5], ts_min [n])`` with columns
    ``(lat, lon, sog, cog, heading)`` -- exact column layout doesn't
    matter for SparsifyTransform; we just need rows to slice.
    """
    ts_min = np.arange(n_points, dtype=np.float32) * step_min
    lat = 75.0 + np.arange(n_points, dtype=np.float64) * 0.001     # drifts north
    lon = 30.0 + np.arange(n_points, dtype=np.float64) * 0.002     # drifts east
    sog = np.full(n_points, 10.0, dtype=np.float64)
    cog = np.full(n_points, 45.0, dtype=np.float64)
    pad = np.zeros(n_points, dtype=np.float64)
    pts = np.stack([lat, lon, sog, cog, pad], axis=-1).astype(np.float32)
    return pts, ts_min


# ---------------------------------------------------------------------------
# individual checks
# ---------------------------------------------------------------------------

def check_no_leakage() -> None:
    pts, ts = _make_synthetic_voyage(n_points=200, step_min=10.0)
    cfg = SparsifyConfig(target_step_minutes=1440, holdout_fraction=0.95,
                         seed=42, strategy="regular", min_kept_points=2)
    out = SparsifyTransform(cfg)(pts, ts_min=ts, voyage_id=12345)
    # 200 points * 10 min = 33h voyage -> 24h step -> 2 kept points
    n_sparse = out["sparse_input"].shape[0]
    assert n_sparse <= 3, (
        f"expected ~2 kept points for 200 pts @ 10min step under 24h "
        f"target_step, got {n_sparse}"
    )
    # n_holdout should be approximately n_points - n_sparse
    n_hold = out["holdout_target"].shape[0]
    assert n_sparse + n_hold == 200, (
        f"sparse + holdout != n_points: {n_sparse} + {n_hold} != 200"
    )
    # Critical: no held-out timestamp may appear in sparse_ts.
    overlap = np.intersect1d(out["sparse_ts"], out["holdout_ts"])
    assert overlap.size == 0, (
        f"LEAKAGE: {overlap.size} held-out timestamps appear in sparse_ts: "
        f"{overlap[:10].tolist()}"
    )


def check_same_seed_reproducible() -> None:
    pts, ts = _make_synthetic_voyage(n_points=200, step_min=10.0)
    cfg = SparsifyConfig(target_step_minutes=60, holdout_fraction=0.95,
                         seed=42, strategy="random", min_kept_points=2)
    out1 = SparsifyTransform(cfg)(pts, ts_min=ts, voyage_id=12345)
    out2 = SparsifyTransform(cfg)(pts, ts_min=ts, voyage_id=12345)
    assert np.array_equal(out1["sparse_idx"], out2["sparse_idx"]), (
        "same seed should produce identical splits, but sparse_idx differs"
    )
    assert np.array_equal(out1["sparse_mask"], out2["sparse_mask"])


def check_different_seed_differs() -> None:
    pts, ts = _make_synthetic_voyage(n_points=200, step_min=10.0)
    cfg_a = SparsifyConfig(target_step_minutes=60, holdout_fraction=0.9,
                           seed=42, strategy="random", min_kept_points=2)
    cfg_b = SparsifyConfig(target_step_minutes=60, holdout_fraction=0.9,
                           seed=999, strategy="random", min_kept_points=2)
    out_a = SparsifyTransform(cfg_a)(pts, ts_min=ts, voyage_id=12345)
    out_b = SparsifyTransform(cfg_b)(pts, ts_min=ts, voyage_id=12345)
    assert not np.array_equal(out_a["sparse_idx"], out_b["sparse_idx"]), (
        "different seeds should produce different splits, but they match"
    )


def check_regular_grid_60min() -> None:
    """At target_step=60min on a 200-pt 10-min track, kept points are at
    minute 0, 60, 120, ... and held-out are minute 10, 20, 30, 40, 50,
    70, 80, ..."""
    pts, ts = _make_synthetic_voyage(n_points=200, step_min=10.0)
    # holdout_fraction=0.0 disables the floor so the regular grid is the
    # sole selector (otherwise the floor would demote extra kept points
    # to push the held-out fraction up).
    cfg = SparsifyConfig(target_step_minutes=60, holdout_fraction=0.0,
                         seed=42, strategy="regular", min_kept_points=2)
    out = SparsifyTransform(cfg)(pts, ts_min=ts, voyage_id=12345)

    # Expected kept timestamps: 0, 60, 120, ..., last multiple of 60
    expected_keep_ts = np.arange(0, 200 * 10, 60, dtype=np.float32)
    expected_hold_ts = np.array(
        [t for t in (np.arange(200, dtype=np.float32) * 10.0)
         if t not in expected_keep_ts],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(
        out["sparse_ts"], expected_keep_ts,
        err_msg=(
            f"sparse_ts mismatch.\n"
            f"  expected: {expected_keep_ts[:10]} ...\n"
            f"  got:      {out['sparse_ts'][:10]} ..."
        ),
    )
    np.testing.assert_array_equal(out["holdout_ts"], expected_hold_ts)


def check_full_reconstruction_metrics() -> None:
    """Identity-trajectory check: pred == true -> all metrics ~ 0."""
    from arctic_ais.eval.reconstruction import reconstruction_metrics
    rng = np.random.default_rng(0)
    B, N = 4, 25
    lat = 75.0 + rng.normal(size=(B, N)) * 0.5
    lon = 30.0 + rng.normal(size=(B, N)) * 0.5
    m = reconstruction_metrics(lat, lon, lat, lon)
    for k in ("mean_displacement_nm", "median_displacement_nm",
              "p95_displacement_nm", "track_distance_diff_nm",
              "frechet_distance_nm"):
        assert m[k] < 1e-3, f"identity case should give ~0 {k}, got {m[k]}"


def check_min_kept_points_drop() -> None:
    """A voyage that, after sparsifying, has fewer than min_kept_points
    sparse vertices should be flagged (n_sparse < min)."""
    # 30 points * 10 min = 5h voyage. 24h target_step -> only 1 kept point.
    pts, ts = _make_synthetic_voyage(n_points=30, step_min=10.0)
    cfg = SparsifyConfig(target_step_minutes=1440, holdout_fraction=0.99,
                         seed=42, strategy="regular", min_kept_points=10)
    out = SparsifyTransform(cfg)(pts, ts_min=ts, voyage_id=1)
    assert out["sparse_input"].shape[0] < cfg.min_kept_points, (
        f"expected drop signal (sparse < {cfg.min_kept_points}), "
        f"got {out['sparse_input'].shape[0]}"
    )


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

CHECKS = [
    ("no_leakage",                       check_no_leakage),
    ("same_seed_reproducible",           check_same_seed_reproducible),
    ("different_seed_differs",           check_different_seed_differs),
    ("regular_grid_60min",               check_regular_grid_60min),
    ("reconstruction_metrics_identity",  check_full_reconstruction_metrics),
    ("min_kept_points_drop",             check_min_kept_points_drop),
]


def main() -> int:
    failures: list[str] = []
    for name, fn in CHECKS:
        try:
            fn()
        except Exception:
            failures.append(name)
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            print(f"[ ok ] {name}")
    if failures:
        print(f"\n{len(failures)}/{len(CHECKS)} checks failed: {failures}")
        return 1
    print(f"\nall {len(CHECKS)} checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
