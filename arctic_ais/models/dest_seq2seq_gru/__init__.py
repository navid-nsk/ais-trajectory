"""Destination-guided BiGRU seq2seq trajectory predictor (Model B).

Public exports:

    from arctic_ais.models.dest_seq2seq_gru import (
        DestSeq2SeqGRU, compute_loss, build_cluster_centers_xy,
    )

See README.md for architecture, training, and inference.
"""
from __future__ import annotations

from arctic_ais.models.dest_seq2seq_gru.model import (
    DestSeq2SeqGRU,
    build_cluster_centers_xy,
    compute_loss,
)

__all__ = [
    "DestSeq2SeqGRU",
    "build_cluster_centers_xy",
    "compute_loss",
]
