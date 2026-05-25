"""Lightweight loader for the trained GRU + ice checkpoint.

Avoids importing ``train.py`` (which pulls in a lot of training-only
machinery — argparse defaults, GradScaler, MetricsCSVLogger, etc.). The
checkpoint's ``state_dict`` is portable enough that we can:

1. Read ``config.json`` next to the checkpoint to discover the model
   hyperparameters.
2. Build a fresh ``DestSeq2SeqGRU`` with those kwargs.
3. Load the state_dict and put the model in ``eval()`` mode on CUDA.

This module is what ``infer_compare`` uses; it can also be reused for any
future evaluation tool.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch

from arctic_ais.models.dest_seq2seq_gru.model import DestSeq2SeqGRU


# Subset of config keys that map 1:1 onto DestSeq2SeqGRU.__init__ kwargs.
_MODEL_KWARGS = (
    "n_input_features",
    "n_static_features",
    "n_clusters",
    "enc_hidden",
    "dec_hidden",
    "enc_layers",
    "dec_layers",
    "dropout",
    "dest_emb_dim",
    "static_dim",
    "ntype_vocab_size",
    "ntype_emb_dim",
    "teacher_forcing_p",
    "use_dest_conditioning",
    "use_static",
    "use_dt_channel",
    "use_destination_head",
    "w_traj",
    "w_dest",
    "w_tal",
)


def load_trained_model(
    checkpoint_path: Path,
    *,
    device: str = "cuda",
    config_path: Optional[Path] = None,
) -> tuple[DestSeq2SeqGRU, dict]:
    """Load the trained model and return ``(model, config_dict)``.

    Parameters
    ----------
    checkpoint_path : Path
        Path to ``checkpoint_best.pt`` (or any compatible ``.pt`` with the
        ``state_dict`` key produced by training).
    device : str
        ``cuda`` (default) or ``cpu``.
    config_path : Path, optional
        Override path to ``config.json``. By default we look for it next
        to ``checkpoint_path``.

    Notes
    -----
    The checkpoint payload includes the ``cfg`` dataclass too — but the
    state_dict was saved through ``_unwrap`` (no torch.compile prefix),
    so we can safely instantiate a plain ``DestSeq2SeqGRU`` and load
    directly without renaming anything.
    """
    checkpoint_path = Path(checkpoint_path)
    if config_path is None:
        config_path = checkpoint_path.parent / "config.json"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    cfg = json.loads(Path(config_path).read_text())

    model_kwargs = {k: cfg[k] for k in _MODEL_KWARGS if k in cfg}
    model = DestSeq2SeqGRU(**model_kwargs)

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    # Strip a torch.compile prefix if some upstream save included one.
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[model_loader] WARNING: missing keys: {missing[:5]} ...")
    if unexpected:
        print(f"[model_loader] WARNING: unexpected keys: {unexpected[:5]} ...")

    model = model.to(device)
    model.eval()
    return model, cfg
