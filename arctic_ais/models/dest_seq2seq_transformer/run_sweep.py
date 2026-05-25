"""Dispatch script for the Transformer HP sweep.

Thin wrapper around ``hp_sweep.main()`` so the entry point matches the
GRU sibling (``run_sweep``) and the spec for the ablation/sweep dispatcher
family. All real logic lives in
``arctic_ais.models.dest_seq2seq_transformer.hp_sweep``.

Usage:
    python -m arctic_ais.models.dest_seq2seq_transformer.run_sweep \\
        --family forecast_24h --out-root runs/tx_hp_sweep --dry-run

    python -m arctic_ais.models.dest_seq2seq_transformer.run_sweep \\
        --family reconstruction_24h --out-root runs/tx_recon_sweep --execute
"""
from __future__ import annotations

from arctic_ais.models.dest_seq2seq_transformer.hp_sweep import main


if __name__ == "__main__":
    main()
