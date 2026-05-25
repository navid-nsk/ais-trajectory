"""Ablation study configurations.

Each ablation isolates one model design choice by turning it off and
re-training. The baseline ("full") run is included as a reference so you
can read deltas off the same table.

Phase 7c.6: ablations are now FAMILY-SPECIFIC. There is a shared core
(6 architectural toggles common to every family) plus family-specific
additions (TAL/ice on forecast families, sparsify rate sweep on
reconstruction, encoder-context-length sensitivity on 24h forecast).

Shared (every family)
---------------------
    full                   the full model (no flags removed)
    no_destination         remove the destination classification head
                           entirely (decoder gets a zero dest embedding;
                           only trajectory regression remains)
    no_dest_conditioning   keep dest head but DON'T feed predicted/true
                           cluster into the decoder
    no_static              drop static vessel features (length/GT/type/...)
    no_dt_channel          drop the decoder_dt timestamp channel
    teacher_forcing_0      train with free-running decoder (TF prob 0)

Per-family additions
--------------------
    forecast_6h:        no_tal, no_ice (no-op marker — BASE already has
                                        use_ice=False)
    forecast_24h:       no_tal, no_ice, encoder_horizon_30m,
                        encoder_horizon_240m
    reconstruction_24h: no_ice, sparsify_1h, sparsify_6h, sparsify_12h,
                        sparsify_random_strategy

Experiment families (selected via ``get_base(family)`` / ``--family``):

    forecast_6h          legacy 6h-horizon forecast on the coarse store
                         (matches the original ablation set byte-identically)
    forecast_24h         Sawada-aligned 24h-horizon forecast on the xcoarse
                         store with sea-ice as the 6th input channel
    reconstruction_24h   missing-point reconstruction: sparsify at 24h rate
                         with 50% held out, train on xcoarse + ice

Dispatch with ``run_ablation.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Family-keyed base configurations
# ---------------------------------------------------------------------------

# Shared hyperparameters across all families. Anything family-specific is
# overlaid by ``get_base`` below.
_SHARED_HP: dict[str, Any] = dict(
    epochs=20,
    batch_size=256,
    lr=1e-3,
    weight_decay=1e-4,
    enc_hidden=256,
    dec_hidden=512,
    enc_layers=2,
    dec_layers=2,
    dropout=0.1,
    dest_emb_dim=64,
    teacher_forcing_p=0.5,
    w_traj=1.0,
    w_dest=0.5,
    w_tal=0.3,
    encoder_horizon_min=60,
    xy_scale=10.0,
)


def get_base(family: str = "forecast_24h") -> dict[str, Any]:
    """Return BASE config for the chosen experiment family.

    Families
    --------
    'forecast_6h'
        Legacy 6h forecast on the coarse store. Matches the historical
        ablation runs byte-for-byte: no sea-ice channel, decoder horizon
        360 min, resolution 'coarse'.
    'forecast_24h'
        Sawada-aligned 24h-horizon forecast on the xcoarse store with
        sea-ice as the 6th input channel.
    'reconstruction_24h'
        Missing-point reconstruction headline: load voyages from the
        xcoarse + ice store, sparsify at the 24h rate with a 50% holdout
        floor, regular strategy. Forecast loss is replaced by the
        reconstruction loss at runtime via ``train.py --sparsify-rate``.
    """
    if family == "forecast_6h":
        return dict(
            _SHARED_HP,
            resolution="coarse",
            decoder_horizon_min=360,
            use_ice=False,
            sparsify_rate=None,
        )
    if family == "forecast_24h":
        return dict(
            _SHARED_HP,
            resolution="xcoarse",
            decoder_horizon_min=1440,
            use_ice=True,
            sparsify_rate=None,
        )
    if family == "reconstruction_24h":
        return dict(
            _SHARED_HP,
            resolution="xcoarse",
            decoder_horizon_min=1440,
            use_ice=True,
            sparsify_rate="24h",
            sparsify_holdout_fraction=0.5,
            sparsify_strategy="regular",
        )
    raise ValueError(
        f"unknown family {family!r}; expected one of "
        f"'forecast_6h', 'forecast_24h', 'reconstruction_24h'"
    )


# Backwards-compat alias: ``BASE`` is the forecast_6h baseline, which the
# legacy run_ablation.py / run_sweep.py imports for CSV column ordering.
BASE: dict[str, Any] = get_base("forecast_6h")


# ---------------------------------------------------------------------------
# Ablation run definitions — family-agnostic
# ---------------------------------------------------------------------------

@dataclass
class AblationRun:
    name: str
    description: str
    overrides: dict[str, Any] = field(default_factory=dict)
    # Flags that are pure boolean switches (presence enables) are listed
    # here separately so they don't get cast to a string '--flag True'.
    bool_flags: list[str] = field(default_factory=list)

    def as_args(self, out_root: str, family: str = "forecast_24h") -> list[str]:
        argv: list[str] = []
        base = get_base(family)
        merged: dict[str, Any] = {**base, **self.overrides}
        for k, v in merged.items():
            if v is None:
                # ``sparsify_rate=None`` and friends are emitted only when
                # active. None means "don't pass the flag at all".
                continue
            if isinstance(v, bool):
                # use_ice -> --use-ice (no value, present iff True).
                if v:
                    argv.append("--" + k.replace("_", "-"))
                continue
            cli = "--" + k.replace("_", "-")
            argv.extend([cli, str(v)])
        for flag in self.bool_flags:
            argv.append("--" + flag.replace("_", "-"))
        argv.extend(["--out", f"{out_root.rstrip('/')}/{self.name}"])
        return argv


def _shared_ablations() -> list[AblationRun]:
    """Ablations that apply to every family — the architectural toggles
    that are meaningful regardless of horizon, store, or sparsify mode.
    """
    return [
        AblationRun("full", "Baseline model with all components."),
        AblationRun(
            "no_destination",
            "Remove the destination head entirely.",
            bool_flags=["no_destination", "no_dest_conditioning"],
        ),
        AblationRun(
            "no_dest_conditioning",
            "Predict destination but don't feed it into the decoder.",
            bool_flags=["no_dest_conditioning"],
        ),
        AblationRun(
            "no_static",
            "Drop static vessel features (length, GT, type, draught).",
            bool_flags=["no_static"],
        ),
        AblationRun(
            "no_dt_channel",
            "Drop the decoder_dt timestamp channel.",
            bool_flags=["no_dt_channel"],
        ),
        AblationRun(
            "teacher_forcing_0",
            "Free-running decoder during training (TF prob = 0).",
            {"teacher_forcing_p": 0.0},
        ),
    ]


# Backwards-compat alias: legacy ``ABLATIONS`` list. Points at the
# forecast_6h ablation set (the historical default). New code should call
# ``get_ablations(family)`` instead.
_ABLATIONS: list[AblationRun]  # populated below once get_ablations exists


def get_ablations(family: str = "forecast_24h") -> list[AblationRun]:
    """Return the ablation set for the chosen family.

    Phase 7c.6: ablations are now family-specific. Shared toggles
    (architecture: no_destination, no_static, no_dt_channel, …) appear
    in every family; horizon- and sparsify-specific ones appear only
    where they make sense.

    Per-family additions
    --------------------
    forecast_6h:
        + no_tal  (TAL is meaningful at the 6h horizon)
        + no_ice  (no-op on forecast_6h since BASE already has use_ice=False;
                   kept as an explicit marker so the ablation table is
                   uniform across families)
    forecast_24h:
        + no_tal
        + no_ice  (BASE has use_ice=True; this toggles it off)
        + encoder_horizon_30m / encoder_horizon_240m
          (context-length sensitivity — only interesting at 24h)
    reconstruction_24h:
        + no_ice
        + sparsify_1h / sparsify_6h / sparsify_12h
          (rate degradation curve — 24h is the BASE so we don't repeat it)
        + sparsify_random_strategy
          (regular vs random vertex selection comparison)
    """
    base = _shared_ablations()
    if family == "forecast_6h":
        base.append(AblationRun(
            "no_tal",
            "Disable the Trajectory Alignment Loss (w_tal=0).",
            bool_flags=["no_tal"],
        ))
        base.append(AblationRun(
            "no_ice",
            "No-op marker on forecast_6h (BASE has use_ice=False already); "
            "kept so the ablation table is uniform across families.",
            overrides={"use_ice": False},
        ))
        return base
    if family == "forecast_24h":
        base.append(AblationRun(
            "no_tal",
            "Disable the Trajectory Alignment Loss (w_tal=0).",
            bool_flags=["no_tal"],
        ))
        base.append(AblationRun(
            "no_ice",
            "Drop the sea-ice channel from the encoder (BASE has it on).",
            overrides={"use_ice": False},
        ))
        # Context-length sensitivity (24h-specific).
        base.append(AblationRun(
            "encoder_horizon_30m",
            "Shorter encoder context window (30 min instead of 60 min).",
            overrides={"encoder_horizon_min": 30},
        ))
        base.append(AblationRun(
            "encoder_horizon_240m",
            "Longer encoder context window (240 min / 4h instead of 60 min).",
            overrides={"encoder_horizon_min": 240},
        ))
        return base
    if family == "reconstruction_24h":
        base.append(AblationRun(
            "no_ice",
            "Drop the sea-ice channel from the encoder.",
            overrides={"use_ice": False},
        ))
        # Sparsify-rate degradation curve (reconstruction-specific). The
        # BASE rate is 24h, so we cover 1h / 6h / 12h here.
        base.append(AblationRun(
            "sparsify_1h",
            "Reconstruct with 1h sparsify rate (easiest — most context kept).",
            overrides={"sparsify_rate": "1h"},
        ))
        base.append(AblationRun(
            "sparsify_6h",
            "Reconstruct with 6h sparsify rate.",
            overrides={"sparsify_rate": "6h"},
        ))
        base.append(AblationRun(
            "sparsify_12h",
            "Reconstruct with 12h sparsify rate.",
            overrides={"sparsify_rate": "12h"},
        ))
        # Strategy swap (regular -> random).
        base.append(AblationRun(
            "sparsify_random_strategy",
            "Switch from 'regular' (evenly-spaced) to 'random' sparsify "
            "vertex selection — tests robustness to irregular gaps.",
            overrides={"sparsify_strategy": "random"},
        ))
        return base
    raise ValueError(
        f"unknown family {family!r}; expected one of "
        f"'forecast_6h', 'forecast_24h', 'reconstruction_24h'"
    )


# Backwards-compat alias used by the legacy run_ablation.py imports.
# Points at the forecast_6h ablation set (the historical default).
_ABLATIONS = get_ablations("forecast_6h")
ABLATIONS = _ABLATIONS


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--family",
        choices=("forecast_6h", "forecast_24h", "reconstruction_24h"),
        default="forecast_24h",
        help="Which experiment family's BASE to print under.",
    )
    args = p.parse_args()

    base = get_base(args.family)
    runs = get_ablations(args.family)
    print(f"family: {args.family}")
    print(f"BASE config: {base}\n")
    print(f"{len(runs)} ablation configs:\n")
    for run in runs:
        flags = run.bool_flags or []
        delta = ", ".join(
            list(f"--{f.replace('_', '-')}" for f in flags)
            + [f"{k}={v}" for k, v in run.overrides.items()]
        ) or "(BASE)"
        print(f"  {run.name:28s}  {delta}")
        print(f"      {run.description}")
