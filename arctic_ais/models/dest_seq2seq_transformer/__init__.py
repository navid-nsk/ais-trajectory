"""Destination-guided Transformer trajectory predictor (Model D).

Public exports:

    from arctic_ais.models.dest_seq2seq_transformer import (
        DestTransformer, compute_loss, build_cluster_centers_xy,
        count_parameters,
    )

See README.md for architecture, training commands, ablation/sweep instructions,
and inference snippets.
"""
from __future__ import annotations

from arctic_ais.models.dest_seq2seq_transformer.model import (
    DestTransformer,
    build_cluster_centers_xy,
    compute_loss,
    count_parameters,
)

__all__ = [
    "DestTransformer",
    "build_cluster_centers_xy",
    "compute_loss",
    "count_parameters",
]
