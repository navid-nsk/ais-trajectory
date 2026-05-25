"""Dispatch script for the Transformer ablation study.

Thin wrapper around ``ablation.main()`` so the entry point matches the
GRU sibling (``run_ablation``) and the spec for the ablation/sweep
dispatcher family. All real logic lives in
``arctic_ais.models.dest_seq2seq_transformer.ablation``.

Usage:
    python -m arctic_ais.models.dest_seq2seq_transformer.run_ablation \\
        --family forecast_24h --out-root runs/tx_ablation --dry-run

    python -m arctic_ais.models.dest_seq2seq_transformer.run_ablation \\
        --family reconstruction_24h --out-root runs/tx_recon_ablation \\
        --execute
"""
from __future__ import annotations

from arctic_ais.models.dest_seq2seq_transformer.ablation import main


if __name__ == "__main__":
    main()
