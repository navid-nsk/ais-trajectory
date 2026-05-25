"""Per-vessel-class training-run launcher (DRY-RUN by default).

For each of the top-K NTYPE classes by voyage count, emit a single
``arctic_ais.models.dest_seq2seq_gru.train`` command line that would train
a class-specific model. Optionally also persist the class-filtered MMSI
subset to ``runs/per_class_gru/class_<NTYPE>/mmsi_subset.parquet`` so the
caller can reproduce the filtered split without re-running this script.

This script does NOT launch any training itself — Navid runs the commands
manually (or via a job queue). The default mode prints the commands to
stdout. Pass ``--no-dry-run`` to actually invoke ``subprocess.run`` — but
even then the commands run sequentially under this process; review the
output first.

CLI
---
::

    python -m arctic_ais.eval.per_class_train \\
        --base-config runs/gru_ice_headline/config.json \\
        --top-k 5

The base config is used to copy hyperparameters into each per-class
command. The output directory is auto-named ``runs/per_class_gru/class_<NTYPE>/``
(NTYPE slugified — ``DRY BULK`` -> ``dry_bulk``).

Limitations
-----------
* Building a true class-filtered ``VoyageDataset`` would require either
  monkey-patching ``load_mmsi_splits`` or adding a ``mmsi_subset`` arg to
  the dataset. We do neither here — instead each class's command writes
  its MMSI list to disk and the user wires it in via a follow-up patch
  (the README in ``runs/per_class_gru/`` will explain). The commands the
  launcher emits are valid as-written for the unconditional baseline; the
  class restriction is enforced by a future ``--mmsi-subset`` flag that
  isn't yet on ``train.py`` — flagged in stdout for transparency.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

import polars as pl

from arctic_ais.paths import PARQUET_DIR, PROJECT_ROOT, STATIC_CSV


# Keys we copy 1:1 from the base config to each per-class command.
# Mirrors the trainer's argparse names. Booleans become --flag / nothing,
# scalars become ``--name value``.
_BOOL_KEYS = {
    "use_ice": "--use-ice",
    "include_unlabeled": "--include-unlabeled",
    "no_destination": "--no-destination",
    "no_dest_conditioning": "--no-dest-conditioning",
    "no_static": "--no-static",
    "no_dt_channel": "--no-dt-channel",
    "no_tal": "--no-tal",
}
_SCALAR_KEYS = {
    "encoder_horizon_min": "--encoder-horizon-min",
    "decoder_horizon_min": "--decoder-horizon-min",
    "resolution": "--resolution",
    "batch_size": "--batch-size",
    "epochs": "--epochs",
    "lr": "--lr",
    "weight_decay": "--weight-decay",
    "grad_clip": "--grad-clip",
    "num_workers": "--num-workers",
    "device": "--device",
    "precision": "--precision",
    "seed": "--seed",
    "enc_hidden": "--enc-hidden",
    "dec_hidden": "--dec-hidden",
    "enc_layers": "--enc-layers",
    "dec_layers": "--dec-layers",
    "dropout": "--dropout",
    "dest_emb_dim": "--dest-emb-dim",
    "static_dim": "--static-dim",
    "ntype_emb_dim": "--ntype-emb-dim",
    "teacher_forcing_p": "--teacher-forcing-p",
    "w_traj": "--w-traj",
    "w_dest": "--w-dest",
    "w_tal": "--w-tal",
    "sog_weight": "--sog-weight",
    "cog_weight": "--cog-weight",
    "ice_weight": "--ice-weight",
    "log_every": "--log-every",
}
_LIST_KEYS = {
    "years": "--years",
    "val_years": "--val-years",
    "test_years": "--test-years",
}


def _slug(s: str) -> str:
    """Slugify an NTYPE string for use as a filename / directory."""
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_") or "unknown"


def _top_k_classes(static_csv: Path, k: int) -> list[tuple[str, int]]:
    """Return ``[(NTYPE, n_mmsi), ...]`` sorted by MMSI count descending."""
    df = pl.read_csv(static_csv, infer_schema_length=10_000, ignore_errors=True)
    counts = (
        df.select([pl.col("mmsi"), pl.col("NTYPE")])
        .drop_nulls()
        .unique(subset=["mmsi"], keep="first")
        .group_by("NTYPE").len().rename({"len": "n_mmsi"})
        .sort("n_mmsi", descending=True)
    )
    rows = counts.head(k).iter_rows()
    return [(str(nt), int(n)) for nt, n in rows]


def _mmsi_for_class(static_csv: Path, ntype: str) -> list[int]:
    """All MMSIs whose NTYPE matches ``ntype``."""
    df = (
        pl.read_csv(static_csv, infer_schema_length=10_000, ignore_errors=True)
        .filter(pl.col("NTYPE") == ntype)
        .select([pl.col("mmsi").cast(pl.Int32, strict=False)])
        .drop_nulls()
        .unique()
    )
    return sorted(int(m) for m in df["mmsi"].to_list())


def _format_value(v) -> str:
    """argv-friendly string for a config value (no shell quoting needed
    for the path-like and numeric values we emit)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        # Avoid scientific notation for things like lr=0.001.
        if v == int(v):
            return str(int(v))
        return f"{v:g}"
    return str(v)


def _build_command(
    *,
    base_cfg: dict,
    ntype: str,
    out_dir: Path,
    mmsi_subset_path: Optional[Path] = None,
    extra_note: str = "",
) -> list[str]:
    """Compose the argv list for a single training command.

    When ``mmsi_subset_path`` is given, the resulting command includes a
    ``--mmsi-subset <path>`` flag (now supported by both train.py scripts
    as of phase 7c).
    """
    argv = ["python", "-m", "arctic_ais.models.dest_seq2seq_gru.train"]

    for key, flag in _SCALAR_KEYS.items():
        if key in base_cfg and base_cfg[key] is not None:
            argv += [flag, _format_value(base_cfg[key])]

    for key, flag in _LIST_KEYS.items():
        vs = base_cfg.get(key)
        if vs:
            argv += [flag] + [str(int(v)) for v in vs]

    for key, flag in _BOOL_KEYS.items():
        if bool(base_cfg.get(key, False)):
            argv.append(flag)

    argv += ["--out", str(out_dir)]
    if mmsi_subset_path is not None:
        argv += ["--mmsi-subset", str(mmsi_subset_path)]
    return argv


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-config", type=Path, required=True,
                   help="Existing config.json to copy hyperparams from "
                        "(usually runs/gru_ice_headline/config.json).")
    p.add_argument("--top-k", type=int, default=5,
                   help="How many of the largest NTYPE classes to schedule "
                        "(default: 5).")
    p.add_argument("--static-csv", type=Path, default=STATIC_CSV)
    p.add_argument("--runs-root", type=Path,
                   default=PROJECT_ROOT / "runs" / "per_class_gru",
                   help="Where per-class checkpoints would land "
                        "(runs/per_class_gru/class_<NTYPE>/ each).")
    p.add_argument("--dry-run", dest="dry_run", action="store_true", default=True,
                   help="Default mode: only print the commands.")
    p.add_argument("--no-dry-run", dest="dry_run", action="store_false",
                   help="DANGEROUS: actually run each command sequentially.")
    p.add_argument("--write-mmsi-subsets", action="store_true",
                   help="Even in dry-run mode, persist the per-class MMSI "
                        "list to runs/per_class_gru/class_<NTYPE>/mmsi_subset.parquet "
                        "so a follow-up patch on train.py can consume it.")
    args = p.parse_args(argv)

    with open(args.base_config, "r") as f:
        base_cfg = json.load(f)
    print(f"# per_class_train (dry-run={args.dry_run})", file=sys.stdout)
    print(f"# base config: {args.base_config}", file=sys.stdout)
    print(f"# top-k classes: {args.top_k}", file=sys.stdout)

    top = _top_k_classes(args.static_csv, args.top_k)
    print(f"# discovered classes (sorted by MMSI count): "
          f"{[(nt, n) for nt, n in top]}", file=sys.stdout)

    commands: list[list[str]] = []
    for ntype, n_mmsi in top:
        slug = _slug(ntype)
        out_dir = args.runs_root / f"class_{slug}"
        # Always materialise the MMSI subset on disk (the train.py flag
        # added in phase 7c expects a parquet path). We still gate this on
        # --write-mmsi-subsets for the *file* write but build the path
        # unconditionally so the printed command is shell-ready.
        subset_path = out_dir / "mmsi_subset.parquet"
        if args.write_mmsi_subsets:
            out_dir.mkdir(parents=True, exist_ok=True)
            mmsis = _mmsi_for_class(args.static_csv, ntype)
            pl.DataFrame({"mmsi": mmsis}).with_columns(
                pl.col("mmsi").cast(pl.Int32)
            ).write_parquet(subset_path)
            print(f"# wrote MMSI subset to {subset_path} ({len(mmsis):,} MMSIs)",
                  file=sys.stdout)

        argv_list = _build_command(
            base_cfg=base_cfg,
            ntype=ntype,
            out_dir=out_dir,
            mmsi_subset_path=subset_path,
        )
        commands.append(argv_list)
        print(f"\n# --- class: {ntype} ({n_mmsi:,} MMSIs) ---", file=sys.stdout)
        print(f"# out_dir: {out_dir}", file=sys.stdout)
        # Print the command on one line so users can pipe into a shell.
        print(" ".join(argv_list), file=sys.stdout)

    print("\n# train.py now supports --mmsi-subset directly; pass "
          "--write-mmsi-subsets to materialise each class's parquet.",
          file=sys.stdout)

    if args.dry_run:
        return

    # If the user really insists, run them sequentially.
    import subprocess
    for cmd in commands:
        print(f"\n# RUNNING: {' '.join(cmd)}", file=sys.stdout)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"# command exited with code {rc}; stopping.", file=sys.stderr)
            sys.exit(rc)


if __name__ == "__main__":
    main()
