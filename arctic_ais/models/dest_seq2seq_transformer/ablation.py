"""Ablation study dispatcher for the Transformer baseline.

Defines 6 ablation configs, each turning off one architectural / training
component. The configs are CLI flag overlays on the baseline ``train.py``
command — same dispatcher pattern as ``hp_sweep.py``.

DO NOT execute as part of the model build — this is for the user.

Usage
-----

    # Print commands (default).
    python -m arctic_ais.models.dest_seq2seq_transformer.ablation \
        --family forecast_24h

    # Actually run them (sequential).
    python -m arctic_ais.models.dest_seq2seq_transformer.ablation \
        --family reconstruction_24h --execute --epochs 15 \
        --out-root runs/transformer_ablation

Experiment families
-------------------
* ``forecast_6h``       — legacy 6h-horizon coarse-store forecast
* ``forecast_24h``      — 24h xcoarse-store forecast with sea-ice (default)
* ``reconstruction_24h``— 24h sparsify (50% holdout, regular)

The same six ablation toggles apply to every family; only the BASELINE
(resolution, decoder horizon, ice, sparsify) differs.

Resume / restartability
-----------------------

* ``<out_root>/<family>/sweep_state.json`` tracks which ablations have
  already completed. Re-invoking the dispatcher skips those configs.
* Each child run uses train.py's auto-resume, so a crashed ablation
  picks up from its last checkpoint on the next dispatcher invocation.
* Per-config results are appended to
  ``<out_root>/<family>/sweep_results.csv`` so partial runs still
  produce a usable table.

Ablations
---------

1. ``no_destination``     — disable destination head + conditioning entirely
                            (w_dest=0, no_dest_conditioning, w_endpoint=0).
2. ``no_endpoint_loss``   — set w_endpoint=0.
3. ``no_dest_conditioning`` — predict destination but don't feed it into
                              the decoder (w_dest stays on).
4. ``no_static``          — drop the static vessel token from the encoder.
5. ``no_positional_encoding`` — replace sinusoidal PE with zeros.
6. ``no_dt_channel``      — drop the per-step minutes-since-start channel.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

from arctic_ais.models.dest_seq2seq_transformer.logging_utils import (
    SweepState,
    append_sweep_result,
)
from arctic_ais.models.dest_seq2seq_transformer.hp_sweep import (
    get_base,
    _build_result_row,
    _config_to_cli_args,
)


def _shared_ablations() -> list[dict]:
    """Architectural toggles that apply to every Transformer family.

    Five entries: the five things that are meaningful regardless of
    horizon, store, or sparsify configuration.
    """
    return [
        {
            "name": "no_destination",
            "flags": [
                "--no-dest-conditioning",
                "--w-dest", "0.0",
                "--w-endpoint", "0.0",
            ],
            "overrides": {
                "use_dest_conditioning": False,
                "w_dest": 0.0,
                "w_endpoint": 0.0,
            },
            "description":
                "Disable both the destination head and decoder "
                "conditioning. Tests the destination signal as a whole.",
        },
        {
            "name": "no_endpoint_loss",
            "flags": ["--w-endpoint", "0.0"],
            "overrides": {"w_endpoint": 0.0},
            "description":
                "Keep destination prediction + conditioning, but drop "
                "the endpoint anchor loss.",
        },
        {
            "name": "no_dest_conditioning",
            "flags": ["--no-dest-conditioning"],
            "overrides": {"use_dest_conditioning": False},
            "description":
                "Predict destination but DON'T feed it into the decoder.",
        },
        {
            "name": "no_static",
            "flags": ["--no-static"],
            "overrides": {"use_static": False},
            "description":
                "Drop the static vessel token (ntype + length + GT + "
                "width + draught + NaN flags).",
        },
        {
            "name": "no_scheduled_sampling",
            "flags": ["--scheduled-sampling-p", "0.0"],
            "overrides": {"scheduled_sampling_p": 0.0},
            "description":
                "Disable scheduled sampling (always teacher-forced). "
                "Tests whether scheduled sampling matters for autoregressive "
                "inference quality.",
        },
    ]


# Backwards-compat alias. Populated below once get_ablations exists.
ABLATION_CONFIGS: list[dict]


def get_ablations(family: str = "forecast_24h") -> list[dict]:
    """Return the family-specific Transformer ablation set.

    Per-family additions (Phase 7c.6)
    ---------------------------------
    forecast_6h:
        + no_ice  (no-op marker — BASE has use_ice=False)
        + no_positional_encoding
    forecast_24h:
        + no_ice  (BASE has use_ice=True; this toggles it off)
        + no_positional_encoding
        + encoder_horizon_30m / encoder_horizon_240m
    reconstruction_24h:
        + no_ice
        + sparsify_1h / sparsify_6h / sparsify_12h
        + sparsify_random_strategy
    """
    base = _shared_ablations()
    if family == "forecast_6h":
        base.append({
            "name": "no_ice",
            "flags": [],  # use_ice=False is the BASE so nothing to flip
            "overrides": {"use_ice": False},
            "description":
                "No-op on forecast_6h (BASE has use_ice=False already); "
                "kept for table uniformity across families.",
        })
        base.append({
            "name": "no_positional_encoding",
            "flags": ["--no-positional-encoding"],
            "overrides": {"use_positional_encoding": False},
            "description":
                "Disable sinusoidal positional encoding. Tests how much PE "
                "matters when input order is otherwise unambiguous via dt "
                "channel.",
        })
        return base
    if family == "forecast_24h":
        base.append({
            "name": "no_ice",
            "flags": [],
            "overrides": {"use_ice": False},
            "description":
                "Drop the sea-ice channel from the encoder.",
        })
        base.append({
            "name": "no_positional_encoding",
            "flags": ["--no-positional-encoding"],
            "overrides": {"use_positional_encoding": False},
            "description":
                "Disable sinusoidal positional encoding.",
        })
        base.append({
            "name": "encoder_horizon_30m",
            "flags": [],
            "overrides": {"encoder_horizon_min": 30},
            "description":
                "Shorter encoder context (30 min vs 60 min default).",
        })
        base.append({
            "name": "encoder_horizon_240m",
            "flags": [],
            "overrides": {"encoder_horizon_min": 240},
            "description":
                "Longer encoder context (240 min vs 60 min default).",
        })
        return base
    if family == "reconstruction_24h":
        base.append({
            "name": "no_ice",
            "flags": [],
            "overrides": {"use_ice": False},
            "description":
                "Drop the sea-ice channel.",
        })
        base.append({
            "name": "sparsify_1h",
            "flags": [],
            "overrides": {"sparsify_rate": "1h"},
            "description":
                "Reconstruct with 1h sparsify rate (easiest).",
        })
        base.append({
            "name": "sparsify_6h",
            "flags": [],
            "overrides": {"sparsify_rate": "6h"},
            "description":
                "Reconstruct with 6h sparsify rate.",
        })
        base.append({
            "name": "sparsify_12h",
            "flags": [],
            "overrides": {"sparsify_rate": "12h"},
            "description":
                "Reconstruct with 12h sparsify rate.",
        })
        base.append({
            "name": "sparsify_random_strategy",
            "flags": [],
            "overrides": {"sparsify_strategy": "random"},
            "description":
                "Switch sparsify selection from 'regular' (evenly-spaced) "
                "to 'random'. Tests robustness to irregular gaps.",
        })
        return base
    raise ValueError(
        f"unknown family {family!r}; expected one of "
        f"'forecast_6h', 'forecast_24h', 'reconstruction_24h'"
    )


# Backwards-compat alias: defaults to the forecast_6h ablation set.
ABLATION_CONFIGS = get_ablations("forecast_6h")


def build_ablation_commands(
    out_root: str = "runs/ablation",
    extra_args: Optional[list[str]] = None,
    family: str = "forecast_24h",
) -> list[tuple[str, list[str], dict]]:
    """Return (name, argv, resolved_cfg) tuples.

    resolved_cfg is the family-baseline dict overlaid with the ablation's
    ``overrides`` mapping — used to fill the sweep_results.csv row so the
    table is self-describing. ``argv`` already includes both the family
    BASELINE flags (resolution, decoder horizon, ice, sparsify) AND the
    ablation toggle, so a single ``train.py argv`` invocation is enough.
    """
    extra_args = extra_args or []
    baseline = get_base(family)
    configs = get_ablations(family)
    rows: list[tuple[str, list[str], dict]] = []
    for raw in configs:
        name = raw["name"]
        cfg = dict(baseline)
        cfg.update(raw.get("overrides", {}))
        # ``_config_to_cli_args`` already translates the merged config —
        # including the ablation's overrides — into the right train.py
        # flags (e.g. use_dest_conditioning=False -> --no-dest-conditioning,
        # w_dest=0.0 -> --w-dest 0.0). The ``raw["flags"]`` list in
        # ABLATION_CONFIGS is therefore redundant for command-line
        # generation and we deliberately ignore it here to avoid
        # emitting the same flag twice.
        family_argv = _config_to_cli_args(cfg)
        argv = (
            family_argv
            + ["--out", f"{out_root}/{name}"]
            + list(extra_args)
        )
        rows.append((name, argv, cfg))
    return rows


def print_commands(out_root: str, extra_args: list[str], family: str) -> None:
    rows = build_ablation_commands(out_root, extra_args, family=family)
    configs = get_ablations(family)
    print(f"# family: {family}")
    print(f"# {len(rows)} ablation runs (baseline is implied by the absence "
          f"of override flags — run separately via train.py):\n")
    for name, argv, _ in rows:
        cmd = (
            f"{sys.executable} -m arctic_ais.models.dest_seq2seq_transformer.train "
            + " ".join(shlex.quote(a) for a in argv)
        )
        desc = next(
            (c["description"] for c in configs if c["name"] == name),
            "",
        )
        print(f"# --- {name} ---")
        print(f"# {desc}")
        print(cmd)
        print()


def run_sweep(
    out_root: str,
    extra_args: list[str],
    dry_run: bool = True,
    family: str = "forecast_24h",
) -> None:
    rows = build_ablation_commands(out_root, extra_args, family=family)
    Path(out_root).mkdir(parents=True, exist_ok=True)
    summary_path = Path(out_root) / "ablation_summary.json"
    results_csv = Path(out_root) / "sweep_results.csv"
    state = SweepState(Path(out_root) / "sweep_state.json")
    summary: list[dict] = []

    n_total = len(rows)
    n_skipped = 0
    for i, (name, argv, cfg) in enumerate(rows, 1):
        run_dir = Path(out_root) / name
        if state.is_completed(name):
            print(
                f"\n[{i}/{n_total}] === {name} === (skip — already "
                f"completed)"
            )
            n_skipped += 1
            continue

        print(f"\n[{i}/{n_total}] === {name} ===")
        cmd = [
            sys.executable, "-m",
            "arctic_ais.models.dest_seq2seq_transformer.train",
            *argv,
        ]
        print("  $", " ".join(shlex.quote(c) for c in cmd))
        if dry_run:
            continue

        state.mark_started(name)
        t0 = time.time()
        ret = subprocess.run(cmd, check=False)
        elapsed_min = (time.time() - t0) / 60.0

        completed = (
            ret.returncode == 0 and (run_dir / "test_metrics.json").exists()
        )
        status = "completed" if completed else "failed"
        if completed:
            state.mark_completed(name)
        else:
            state.mark_failed(name)

        row = _build_result_row(
            name=name, cfg=cfg, out_dir=run_dir,
            status=status, return_code=ret.returncode,
            training_time_min=elapsed_min,
        )
        append_sweep_result(results_csv, row)

        test_metrics_path = run_dir / "test_metrics.json"
        if test_metrics_path.exists():
            with open(test_metrics_path, encoding="utf-8") as f:
                m = json.load(f)
            summary.append({"name": name, "return_code": ret.returncode,
                            "metrics": m, "status": status})
        else:
            summary.append({"name": name, "return_code": ret.returncode,
                            "metrics": None, "status": status})
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(
        f"\n[ablation] done: {n_total} configs, {n_skipped} skipped "
        f"(already completed)"
    )


def main():
    p = argparse.ArgumentParser(description="Ablation dispatcher.")
    p.add_argument("--out-root", default="runs/ablation")
    p.add_argument(
        "--family",
        choices=("forecast_6h", "forecast_24h", "reconstruction_24h"),
        default="forecast_24h",
        help="Experiment family. Determines the BASELINE config "
             "(resolution, decoder horizon, ice, sparsify).",
    )
    p.add_argument("--execute", action="store_true",
                   help="Actually run (otherwise print-only).")
    p.add_argument("--dry-run", action="store_true",
                   help="Alias for the print-only default behaviour.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--years", type=int, nargs="+", default=None)
    p.add_argument("--max-train-voyages", type=int, default=None)
    p.add_argument(
        "--no-family-subdir",
        action="store_true",
        help="Write outputs directly under --out-root instead of "
             "<out-root>/<family>/.",
    )
    p.add_argument("rest", nargs=argparse.REMAINDER,
                   help="Extra flags forwarded to train.py.")
    args = p.parse_args()

    extra: list[str] = []
    if args.epochs is not None:
        extra += ["--epochs", str(args.epochs)]
    if args.years:
        extra += ["--years", *map(str, args.years)]
    if args.max_train_voyages is not None:
        extra += ["--max-train-voyages", str(args.max_train_voyages)]
    extra += [a for a in args.rest if a != "--"]

    out_root = args.out_root
    if not args.no_family_subdir:
        out_root = f"{out_root.rstrip('/')}/{args.family}"

    print(f"[ablation] family = {args.family}")
    print(f"[ablation] out_root -> {out_root}")

    if args.execute:
        run_sweep(out_root, extra, dry_run=False, family=args.family)
    else:
        print_commands(out_root, extra, family=args.family)


if __name__ == "__main__":
    main()
