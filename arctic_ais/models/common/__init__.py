"""Shared data preparation for trajectory-prediction models.

Public API (stable contract — downstream models should pin against this):

    from arctic_ais.models.common import (
        # destinations
        load_clusters, load_dest_string_to_cluster, assign_clusters,
        # splits
        load_mmsi_splits, validate_split,
        # dataset
        VoyageDataset, StaticVesselFeatures, NTYPE_VOCAB,
        # metrics
        ade, fde, destination_top_k_accuracy,
    )

See README.md for a guided tour.
"""
from __future__ import annotations

from arctic_ais.models.common.destinations import (
    assign_clusters,
    load_clusters,
    load_dest_string_to_cluster,
)
from arctic_ais.models.common.splits import (
    load_mmsi_splits,
    validate_split,
)
from arctic_ais.models.common.dataset import (
    NTYPE_VOCAB,
    StaticVesselFeatures,
    VoyageDataset,
)
from arctic_ais.models.common.metrics import (
    ade,
    destination_top_k_accuracy,
    fde,
)
from arctic_ais.models.common.sparsify import (
    SparsifyConfig,
    SparsifyTransform,
)

__all__ = [
    "assign_clusters",
    "load_clusters",
    "load_dest_string_to_cluster",
    "load_mmsi_splits",
    "validate_split",
    "NTYPE_VOCAB",
    "StaticVesselFeatures",
    "VoyageDataset",
    "ade",
    "destination_top_k_accuracy",
    "fde",
    "SparsifyConfig",
    "SparsifyTransform",
]
