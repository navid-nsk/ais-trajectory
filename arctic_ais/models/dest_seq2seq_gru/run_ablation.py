"""Dispatch script for the ablation study defined in ``ablation.py``.

Pattern matches ``run_sweep.py``: sequential subprocess calls to
``train.py``, with each ablation's output landing in its own subdirectory.

Usage:
    python -m arctic_ais.models.dest_seq2seq_gru.run_ablation \\
        --family forecast_24h --out-root runs/gru_ablation --dry-run
    python -m arctic_ais.models.dest_seq2seq_gru.run_ablation \\
        --family reconstruction_24h --out-root runs/gru_recon_24h_ablation

Outputs
-------
``<out_root>/<family>/ablation_results.csv``  one row per finished ablation.
``<out_root>/<family>/sweep_state.json``       resume book-keeping (family-
                                               scoped, so families never
                                               collide on the same disk path).
``<out_root>/<family>/summary.json``           legacy JSON summary.

Resume
------
Configs in ``sweep_state.json['completed']`` are skipped on re-run.
Configs with ``checkpoint_last.pt`` present but NOT in the completed list
will resume from that checkpoint inside ``train.py`` automatically.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from arctic_ais.models.dest_seq2seq_gru.ablation import get_ablations, get_base
from arctic_ais.models.dest_seq2seq_gru.logging_utils import (
    SweepResultsCSV,
    parse_run_metrics,
)


# ---------------------------------------------------------------------------
# state book-keeping (same as run_sweep.py — kept duplicated to avoid a
# new private module just for two-function utilities).
# ---------------------------------------------------------------------------

def _load_state(out_root: Path) -> dict[str, Any]:
    sp = out_root / "sweep_state.json"
    if not sp.exists():
        return {"completed": [], "failed": {}}
    try:
        return json.loads(sp.read_text())
    except json.JSONDecodeError:
        return {"completed": [], "failed": {}}


def _save_state(out_root: Path, state: dict[str, Any]) -> None:
    sp = out_root / "sweep_state.json"
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, sp)


def _read_last_metrics(run_dir: Path) -> dict:
    test_path = run_dir / "test_metrics.json"
    if test_path.exists():
        return {"source": "test", "metrics": json.loads(test_path.read_text())}
    metrics = run_dir / "metrics.jsonl"
    if metrics.exists():
        last = None
        for line in metrics.read_text().splitlines():
            if line.strip():
                last = line
        if last:
            return {"source": "val_last", "metrics": json.loads(last)}
    return {"source": "missing", "metrics": None}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", required=True)
    p.add_argument(
        "--family",
        choices=("forecast_6h", "forecast_24h", "reconstruction_24h"),
        default="forecast_24h",
        help="Experiment family. Determines the BASE config (resolution, "
             "decoder horizon, ice, sparsify) shared across all ablations.",
    )
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--force", action="store_true",
                   help="Re-run completed configs (ignore sweep_state.json).")
    p.add_argument("--rerun-failed", action="store_true",
                   help="Retry only configs marked failed in sweep_state.json.")
    p.add_argument(
        "--no-family-subdir",
        action="store_true",
        help="Write outputs directly under --out-root instead of "
             "<out-root>/<family>/. Use when the caller has already "
             "added the family suffix to --out-root.",
    )
    args = p.parse_args()

    print(f"[run_ablation] family = {args.family}")
    base = get_base(args.family)

    # Family-scoped output root so multiple families can share a common
    # parent dir without overwriting each other's sweep_state.json /
    # ablation_results.csv.
    out_root = Path(args.out_root)
    if not args.no_family_subdir:
        out_root = out_root / args.family
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[run_ablation] out_root -> {out_root}")

    runs = get_ablations(args.family)
    if args.only is not None:
        keep = set(args.only)
        runs = [r for r in runs if r.name in keep]

    state = _load_state(out_root)
    completed = set(state.get("completed", []))
    failed = dict(state.get("failed", {}))

    if args.rerun_failed:
        runs = [r for r in runs if r.name in failed]
        print(f"[run_ablation] --rerun-failed: {len(runs)} failed configs to retry")
    elif not args.force:
        before = len(runs)
        runs = [r for r in runs if r.name not in completed]
        skipped = before - len(runs)
        if skipped:
            print(f"[run_ablation] skipping {skipped} already-completed configs "
                  f"(use --force to override)")

    # All ablations share BASE plus their bool_flags; the boolean flag names
    # are an extra column set so the CSV can record exactly which switches
    # were on for each row.
    bool_flag_keys = sorted({
        f for r in get_ablations(args.family) for f in r.bool_flags
    })
    hp_keys = sorted(base.keys()) + bool_flag_keys
    results_csv = SweepResultsCSV(out_root / "ablation_results.csv",
                                  hyperparameter_keys=hp_keys)

    print(f"[run_ablation] {len(runs)} runs -> {out_root}")
    legacy_summary: dict = json.loads((out_root / "summary.json").read_text()) \
        if (out_root / "summary.json").exists() else {}

    try:
        for i, run in enumerate(runs, 1):
            argv = [args.python, "-m", "arctic_ais.models.dest_seq2seq_gru.train"] + \
                   run.as_args(str(out_root), family=args.family)
            print(f"\n[{i}/{len(runs)}] {run.name}: {run.description}")
            print("  cmd:", " ".join(argv))
            if args.dry_run:
                continue
            run_dir = out_root / run.name
            run_dir.mkdir(parents=True, exist_ok=True)
            has_ckpt = (run_dir / "checkpoint_last.pt").exists()
            if has_ckpt and run.name not in completed:
                print(f"  [resume] found checkpoint_last.pt -> "
                      f"train.py will auto-resume from there")

            t0 = time.time()
            status = "ok"
            try:
                subprocess.run(argv, check=True)
            except subprocess.CalledProcessError as e:
                print(f"  FAILED ({e.returncode})")
                status = "failed"
                failed[run.name] = {"rc": e.returncode, "ts": time.time()}
                completed.discard(run.name)
                _save_state(out_root, {
                    "completed": sorted(completed),
                    "failed": failed,
                })
                if not args.continue_on_error:
                    raise
                legacy_summary[run.name] = {"status": "failed", "rc": e.returncode}
                hyperparams: dict[str, Any] = {**base, **run.overrides}
                for f in bool_flag_keys:
                    hyperparams[f] = (f in run.bool_flags)
                results_csv.append(
                    config_name=run.name,
                    status="failed",
                    training_time_min=(time.time() - t0) / 60.0,
                    hyperparameters=hyperparams,
                )
                continue

            elapsed_s = time.time() - t0
            completed.add(run.name)
            failed.pop(run.name, None)
            _save_state(out_root, {
                "completed": sorted(completed),
                "failed": failed,
            })
            legacy_summary[run.name] = {
                "status": "ok",
                "elapsed_s": elapsed_s,
                **_read_last_metrics(run_dir),
            }
            metrics = parse_run_metrics(run_dir)
            hyperparams = {**base, **run.overrides}
            for f in bool_flag_keys:
                hyperparams[f] = (f in run.bool_flags)
            results_csv.append(
                config_name=run.name,
                status="completed",
                training_time_min=elapsed_s / 60.0,
                val_metrics=metrics["val"],
                test_metrics=metrics["test"],
                hyperparameters=hyperparams,
            )
    finally:
        results_csv.close()
        (out_root / "summary.json").write_text(json.dumps(legacy_summary, indent=2))

    print(f"\n[run_ablation] wrote {out_root / 'ablation_results.csv'} "
          f"and {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
