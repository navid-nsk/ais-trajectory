"""Down-sample a dense AIS voyage into (sparse-input, held-out-target) pairs.

This is the data-side foundation for the missing-point reconstruction
experiment that Sawada has placed at the centre of the headline paper:
take a high-resolution voyage track, *simulate* the pre-2012-style sparse
satellite-AIS regime by deleting most of the vertices, and ask the model
to densify the remaining points back to the dense ground truth.

Methodological invariant
------------------------

The held-out vertices MUST NEVER appear in anything the model can see
during training or inference: not the encoder input, not a positional
context, not a teacher-forced decoder input. Anything that looks like
leakage immediately kills the paper. This module returns the held-out
vertices in a SEPARATE field so the calling dataset class can wire them
to the loss target only.

Determinism
-----------

Vertex selection is parameterised by a single ``seed`` (combined with
``voyage_id`` when used through ``VoyageDataset`` so per-voyage splits
are stable across runs). Calling :class:`SparsifyTransform` twice with
the same ``(config, voyage_points)`` returns the same split byte-for-byte;
calling with a different seed gives a different split.

Strategies
----------

``regular``
    Keep every Nth vertex from the original track where ``N`` is chosen
    so the kept points are spaced approximately ``target_step_minutes``
    apart in time. This is the "pre-2012 satellite-revisit" simulation
    Sawada described — vessels reporting roughly once per hour / 6h /
    12h / 24h, with the in-between positions discarded.

``random``
    Keep ``round((1 - holdout_fraction) * n)`` vertices selected
    uniformly at random. Used as an ablation / robustness check; less
    physically realistic than regular spacing.

Holdout semantics
-----------------

* ``strategy='regular'``: the kept-vertex indices are computed first
  (every Nth point at the target step). ``holdout_fraction`` is then
  applied as a *floor*: if the regular grid already holds out more
  than ``holdout_fraction`` of the vertices (e.g. 99% at 24h step on
  a dense 10-min track), we keep that natural split. If the regular
  grid holds out FEWER vertices than the floor (e.g. 50% at 24h step
  on a coarse 12h-spaced track that is already sparse), we demote
  randomly chosen extras from the kept set into the held-out set
  until the floor is reached. ``holdout_fraction=0.0`` means "no
  floor, take whatever the regular grid gives" — useful when the
  caller only cares about the target_step.
* ``strategy='random'``: ``target_step_minutes`` is ignored entirely;
  we keep ``round((1 - holdout_fraction) * n)`` points chosen uniformly
  at random with the seeded RNG.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np


SparsifyStrategy = Literal["regular", "random"]


@dataclass
class SparsifyConfig:
    """Configuration for :class:`SparsifyTransform`.

    Attributes
    ----------
    target_step_minutes
        Desired temporal spacing of the kept points in minutes
        (e.g. 60 = 1h, 360 = 6h, 720 = 12h, 1440 = 24h). Only used by
        ``strategy='regular'``.
    holdout_fraction
        Floor on the fraction of original vertices to hold out. For
        ``regular`` the natural held-out fraction is whatever the
        target-step grid leaves; if that exceeds the floor we keep it,
        otherwise we randomly demote kept points to the held-out side
        until the floor is satisfied. For ``random`` we simply keep
        ``round((1 - holdout_fraction) * n)`` vertices, so the
        held-out fraction is *exactly* this value (up to rounding).
    seed
        RNG seed used for ``strategy='random'`` and to break ties /
        choose promoted points when the regular-grid cap is active.
        Per-voyage, the seed is combined with ``voyage_id`` so two
        voyages do not get identical patterns.
    strategy
        ``'regular'`` (default) or ``'random'``.
    min_kept_points
        Minimum number of kept points required for the voyage to be
        usable for reconstruction. Voyages that fall below this after
        sparsifying should be dropped by the caller (signalled via the
        return dict's ``n_sparse < min_kept_points``; the transform
        itself never raises).
    """

    target_step_minutes: int
    holdout_fraction: float = 0.5
    seed: int = 42
    strategy: SparsifyStrategy = "regular"
    min_kept_points: int = 10

    def __post_init__(self) -> None:
        if self.target_step_minutes <= 0:
            raise ValueError(
                f"target_step_minutes must be positive, got {self.target_step_minutes}"
            )
        if not 0.0 <= self.holdout_fraction < 1.0:
            raise ValueError(
                f"holdout_fraction must be in [0, 1), got {self.holdout_fraction}"
            )
        if self.strategy not in ("regular", "random"):
            raise ValueError(
                f"strategy must be 'regular' or 'random', got {self.strategy!r}"
            )
        if self.min_kept_points < 2:
            raise ValueError(
                f"min_kept_points must be >= 2 (need >=2 to define a track segment), "
                f"got {self.min_kept_points}"
            )


class SparsifyTransform:
    """Convert a dense voyage trajectory to a (sparse, held-out) split.

    Parameters
    ----------
    config
        A :class:`SparsifyConfig` describing the down-sample regime.

    Notes
    -----
    The transform is stateless apart from its config; the RNG is built
    fresh on every call (seeded by the config seed + optional voyage_id
    passed via ``__call__``), so repeated calls are bit-identical.
    """

    def __init__(self, config: SparsifyConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _voyage_seed(base_seed: int, voyage_id: Optional[int]) -> int:
        """Combine a global config seed with a voyage_id deterministically.

        Uses a small mixing constant so adjacent voyage_ids do not produce
        adjacent RNG states. The output stays in the np.random.default_rng
        valid range.
        """
        if voyage_id is None:
            return int(base_seed) & 0xFFFFFFFF
        # 64-bit splitmix-style mix (cheap, good for seeding).
        x = (int(base_seed) << 32) ^ (int(voyage_id) & 0xFFFFFFFFFFFFFFFF)
        x = (x ^ (x >> 33)) * 0xFF51AFD7ED558CCD
        x &= 0xFFFFFFFFFFFFFFFF
        x = (x ^ (x >> 33)) * 0xC4CEB9FE1A85EC53
        x &= 0xFFFFFFFFFFFFFFFF
        x = x ^ (x >> 33)
        return int(x & 0xFFFFFFFF)

    @staticmethod
    def _regular_keep_indices(
        ts_min: np.ndarray, target_step: float
    ) -> np.ndarray:
        """Select indices spaced ~target_step minutes apart, greedily.

        Always includes the first vertex (anchor for the reconstruction).
        We walk forward and keep the next vertex whose timestamp is at
        least ``target_step`` minutes after the most recently kept one,
        with a half-step tolerance so a vertex at exactly ``k*step`` lands
        in the bin even if the previous kept point was slightly early.

        Returns
        -------
        np.ndarray of int64 sorted indices into ``ts_min``.
        """
        if ts_min.size == 0:
            return np.array([], dtype=np.int64)
        keep = [0]
        last_t = float(ts_min[0])
        # Tolerance: half a target step. Prevents the "off by one bin" issue
        # where a 1-min jitter pushes a vertex out of the 60-min slot.
        # Actually we want the strictly-greater logic to avoid keeping the
        # SAME index twice; tolerance is applied at the >= check.
        thresh_step = float(target_step)
        for i in range(1, ts_min.size):
            t = float(ts_min[i])
            if t - last_t >= thresh_step - 1e-6:
                keep.append(i)
                last_t = t
        return np.asarray(keep, dtype=np.int64)

    # ------------------------------------------------------------------ __call__

    def __call__(
        self,
        voyage_points: np.ndarray,
        ts_min: Optional[np.ndarray] = None,
        voyage_id: Optional[int] = None,
    ) -> dict:
        """Produce a (sparse-input, held-out-target) split.

        Parameters
        ----------
        voyage_points : np.ndarray of shape (n_points, n_features)
            Dense voyage trajectory. The transform is column-agnostic: it
            splits ROWS into kept vs held-out and returns the columns
            untouched. Convention used elsewhere in the repo: columns
            include at least (lat, lon) plus any additional channels.
        ts_min : np.ndarray of shape (n_points,), optional
            Per-vertex timestamps in minutes from voyage start. REQUIRED
            for ``strategy='regular'``; ignored for ``strategy='random'``
            (any value works, including ``None``). If not provided for
            regular strategy we fall back to an assumed-uniform spacing
            with ``ts_min[i] = i`` minutes, which only works if the input
            is already on a uniform 1-minute grid.
        voyage_id : int, optional
            Used to derive a per-voyage RNG seed. Same voyage_id + same
            config seed -> identical split. Different seed -> different.

        Returns
        -------
        dict with keys
            ``sparse_input``    : (n_sparse, n_features) - what the model
                                  sees.
            ``sparse_ts``       : (n_sparse,) - timestamps for the sparse
                                  vertices in minutes from voyage start.
            ``holdout_target``  : (n_holdout, n_features) - the vertices
                                  the model must reconstruct.
            ``holdout_ts``      : (n_holdout,) - their timestamps.
            ``sparse_mask``     : (n_total,) bool - True where the
                                  original vertex was kept in
                                  sparse_input, False where it was held
                                  out.
            ``sparse_idx``      : (n_sparse,) int64 - indices into the
                                  original ``voyage_points`` for the
                                  kept vertices (handy for debugging).
            ``holdout_idx``     : (n_holdout,) int64 - same for held-out.
        """
        n = int(voyage_points.shape[0])
        if n == 0:
            empty = voyage_points[:0].copy()
            return {
                "sparse_input": empty,
                "sparse_ts": np.array([], dtype=np.float32),
                "holdout_target": empty.copy(),
                "holdout_ts": np.array([], dtype=np.float32),
                "sparse_mask": np.array([], dtype=bool),
                "sparse_idx": np.array([], dtype=np.int64),
                "holdout_idx": np.array([], dtype=np.int64),
            }

        if ts_min is None:
            # Fall back to integer-minute uniform spacing. This is only
            # right if the input was sampled at 1-minute steps; for
            # anything else the caller MUST pass ts_min.
            ts_min = np.arange(n, dtype=np.float32)
        ts_min = np.asarray(ts_min, dtype=np.float32)
        if ts_min.shape[0] != n:
            raise ValueError(
                f"ts_min length {ts_min.shape[0]} != voyage_points rows {n}"
            )

        cfg = self.config
        rng_seed = self._voyage_seed(cfg.seed, voyage_id)
        rng = np.random.default_rng(rng_seed)

        if cfg.strategy == "regular":
            keep_idx = self._regular_keep_indices(ts_min, float(cfg.target_step_minutes))
            # holdout_fraction acts as a FLOOR. If the regular grid
            # holds out fewer vertices than the floor demands, demote
            # randomly chosen kept points to the held-out side until
            # the floor is satisfied. (When the natural grid already
            # exceeds the floor, e.g. 24h step on a 10-min track,
            # this is a no-op.)
            min_holdout = int(np.floor(cfg.holdout_fraction * n))
            current_holdout = n - keep_idx.size
            if current_holdout < min_holdout:
                n_demote = min_holdout - current_holdout
                # Never demote the very first kept point — it's the
                # anchor for back-projection; downstream models assume
                # at least one input vertex exists.
                demote_candidates = keep_idx[1:] if keep_idx.size > 1 else np.array([], dtype=np.int64)
                n_demote = min(n_demote, demote_candidates.size)
                if n_demote > 0:
                    demoted = rng.choice(
                        demote_candidates, size=n_demote, replace=False
                    )
                    keep_idx = np.sort(np.setdiff1d(keep_idx, demoted))
        else:  # random
            n_holdout = int(round(cfg.holdout_fraction * n))
            n_keep = max(1, n - n_holdout)
            keep_idx = np.sort(
                rng.choice(np.arange(n, dtype=np.int64), size=n_keep, replace=False)
            )

        # Build complementary held-out indices in sorted order.
        sparse_mask = np.zeros(n, dtype=bool)
        sparse_mask[keep_idx] = True
        holdout_idx = np.flatnonzero(~sparse_mask).astype(np.int64)

        sparse_input = voyage_points[keep_idx].copy()
        holdout_target = voyage_points[holdout_idx].copy()
        sparse_ts = ts_min[keep_idx].astype(np.float32, copy=False)
        holdout_ts = ts_min[holdout_idx].astype(np.float32, copy=False)

        return {
            "sparse_input": sparse_input,
            "sparse_ts": sparse_ts,
            "holdout_target": holdout_target,
            "holdout_ts": holdout_ts,
            "sparse_mask": sparse_mask,
            "sparse_idx": keep_idx,
            "holdout_idx": holdout_idx,
        }


__all__ = ["SparsifyConfig", "SparsifyTransform", "SparsifyStrategy"]
