"""Dispatch script for the GRU hyperparameter sweep.

Phase 7c.6: now defaults to Optuna (TPE + Hyperband + SQLite resume).
The legacy hand-coded grid is still selectable via ``--strategy grid``.

Usage (Optuna — default):
    python -m arctic_ais.models.dest_seq2seq_gru.run_sweep \
        --family reconstruction_24h --n-trials 30 \
        --out-root runs/gru_recon_24h_sweep

    # Smoke test (one tiny trial):
    python -m arctic_ais.models.dest_seq2seq_gru.run_sweep \
        --family reconstruction_24h --n-trials 1 --max-epochs 2 \
        --train-extra "--max-voyages 50 --num-workers 0 --no-compile \\
                      --precision fp32 --skip-test" \
        --out-root tmp/optuna_recon_smoke

    # Resume an existing study:
    python -m arctic_ais.models.dest_seq2seq_gru.run_sweep \
        --family reconstruction_24h --out-root runs/gru_recon_24h_sweep \
        --resume --n-trials 30

Usage (legacy grid):
    python -m arctic_ais.models.dest_seq2seq_gru.run_sweep \
        --family forecast_24h --strategy grid \
        --out-root runs/gru_hp_sweep

Outputs (under ``<out_root>/<family>/``):
    optuna_study.db          SQLite study (point optuna-dashboard at this).
    trial_NNNN/              one subdir per trial — train.py artefacts +
                             trial_params.json with the sampled HPs.
    sweep_results.csv        one row per finished trial (Optuna path).
    sweep_state.json         book-keeping shared with the grid path.
    summary.json             legacy JSON summary.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

from arctic_ais.models.dest_seq2seq_gru.hp_sweep import (
    get_base_hp,
    get_sweep_runs,
    horizon_column_for,
    make_study,
    objective,
)
from arctic_ais.models.dest_seq2seq_gru.logging_utils import (
    SweepResultsCSV,
    parse_run_metrics,
)


# ---------------------------------------------------------------------------
# State book-keeping (shared with grid path)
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
    """Legacy JSON summary reader — kept for backwards compatibility."""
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


def _split_train_extra(value: Optional[str]) -> list[str]:
    """Parse ``--train-extra`` (a single quoted string) into argv tokens.

    PowerShell on Windows passes it as one string; we use shlex with
    posix=False so backslashes survive (Windows paths). The split is
    permissive — if shlex chokes we fall back to whitespace split.
    """
    if not value:
        return []
    try:
        return shlex.split(value, posix=False)
    except ValueError:
        return value.split()


# ---------------------------------------------------------------------------
# Optuna path
# ---------------------------------------------------------------------------

def _run_optuna(args: argparse.Namespace, out_root: Path) -> None:
    storage_path = out_root / "optuna_study.db"
    study_name = args.study_name or f"gru_{args.family}"
    print(f"[run_sweep] optuna study: {study_name}")
    print(f"[run_sweep] sqlite      : {storage_path}")

    train_extra = _split_train_extra(args.train_extra)
    if train_extra:
        print(f"[run_sweep] train_extra : {train_extra}")

    study = make_study(
        family=args.family,
        storage_path=storage_path,
        study_name=study_name,
        max_resource=args.max_epochs,
    )

    existing = len(study.trials)
    if existing > 0:
        print(f"[run_sweep] resuming: study has {existing} existing trials")

    horizon_col = horizon_column_for(args.family)
    print(f"[run_sweep] optimising minimise({horizon_col})")
    print(f"[run_sweep] {args.n_trials} new trials, max_epochs={args.max_epochs}")

    if args.dry_run:
        print("[run_sweep] --dry-run: not launching trials")
        return

    def _obj(trial):
        return objective(
            trial,
            family=args.family,
            out_root=out_root,
            max_epochs=args.max_epochs,
            train_extra=train_extra,
            python_executable=args.python,
        )

    # Optuna handles try/except around our objective: pruned trials raise
    # TrialPruned, failures raise RuntimeError -> trial state FAIL.
    study.optimize(
        _obj,
        n_trials=args.n_trials,
        gc_after_trial=True,
        catch=(RuntimeError,) if args.continue_on_error else (),
    )

    # Write a flat sweep_results.csv summarising the final state.
    base = get_base_hp(args.family)
    hp_keys = sorted(base.keys())
    results_csv = SweepResultsCSV(
        out_root / "sweep_results.csv",
        hyperparameter_keys=hp_keys + ["trial_number", "trial_state"],
    )
    legacy_summary: dict = {}
    try:
        for t in study.trials:
            run_dir = out_root / f"trial_{t.number:04d}"
            if t.state.name == "COMPLETE":
                status = "completed"
            elif t.state.name == "PRUNED":
                status = "pruned"
            elif t.state.name == "FAIL":
                status = "failed"
            else:
                status = t.state.name.lower()
            metrics = parse_run_metrics(run_dir)
            duration_min = 0.0
            if t.datetime_start is not None and t.datetime_complete is not None:
                duration_min = (
                    (t.datetime_complete - t.datetime_start).total_seconds() / 60.0
                )
            hp_row = {**base, **dict(t.params)}
            hp_row["trial_number"] = t.number
            hp_row["trial_state"] = t.state.name
            results_csv.append(
                config_name=f"trial_{t.number:04d}",
                status=status,
                training_time_min=duration_min,
                val_metrics=metrics["val"],
                test_metrics=metrics["test"],
                hyperparameters=hp_row,
            )
            legacy_summary[f"trial_{t.number:04d}"] = {
                "status": status,
                "value": t.value,
                "params": dict(t.params),
                **_read_last_metrics(run_dir),
            }
    finally:
        results_csv.close()
        (out_root / "summary.json").write_text(
            json.dumps(legacy_summary, indent=2, default=str)
        )

    # Best-trial summary.
    try:
        best = study.best_trial
        print(
            f"\n[run_sweep] best trial {best.number}: "
            f"{horizon_col}={best.value:.4f} NM"
        )
        print(f"  params: {dict(best.params)}")
    except ValueError:
        print("\n[run_sweep] no completed trials yet — best_trial unavailable")

    print(f"\n[run_sweep] wrote {out_root / 'sweep_results.csv'}")
    print(f"[run_sweep] sqlite study  -> {storage_path}")
    print(
        f"[run_sweep] inspect with: optuna-dashboard sqlite:///"
        f"{storage_path.as_posix()}"
    )


# ---------------------------------------------------------------------------
# Legacy grid path (unchanged behaviour from Phase 7c.5)
# ---------------------------------------------------------------------------

def _run_grid(args: argparse.Namespace, out_root: Path) -> None:
    base = get_base_hp(args.family)
    runs = get_sweep_runs(args.family)
    if args.only is not None:
        keep = set(args.only)
        runs = [r for r in runs if r.name in keep]
        missing = keep - {r.name for r in runs}
        if missing:
            print(f"warning: unknown run names: {sorted(missing)}")

    state = _load_state(out_root)
    completed = set(state.get("completed", []))
    failed = dict(state.get("failed", {}))

    if args.rerun_failed:
        runs = [r for r in runs if r.name in failed]
        print(f"[run_sweep] --rerun-failed: {len(runs)} failed configs to retry")
    elif not args.force:
        before = len(runs)
        runs = [r for r in runs if r.name not in completed]
        skipped = before - len(runs)
        if skipped:
            print(f"[run_sweep] skipping {skipped} already-completed configs "
                  f"(use --force to override)")

    hp_keys = sorted(base.keys())
    results_csv = SweepResultsCSV(out_root / "sweep_results.csv",
                                  hyperparameter_keys=hp_keys)

    print(f"[run_sweep] {len(runs)} grid runs queued -> {out_root}")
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
            try:
                subprocess.run(argv, check=True)
            except subprocess.CalledProcessError as e:
                print(f"  FAILED ({e.returncode})")
                failed[run.name] = {"rc": e.returncode, "ts": time.time()}
                completed.discard(run.name)
                _save_state(out_root, {
                    "completed": sorted(completed),
                    "failed": failed,
                })
                if not args.continue_on_error:
                    raise
                legacy_summary[run.name] = {"status": "failed", "rc": e.returncode}
                results_csv.append(
                    config_name=run.name,
                    status="failed",
                    training_time_min=(time.time() - t0) / 60.0,
                    hyperparameters={**base, **run.overrides},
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
            results_csv.append(
                config_name=run.name,
                status="completed",
                training_time_min=elapsed_s / 60.0,
                val_metrics=metrics["val"],
                test_metrics=metrics["test"],
                hyperparameters={**base, **run.overrides},
            )
    finally:
        results_csv.close()
        (out_root / "summary.json").write_text(json.dumps(legacy_summary, indent=2))

    print(f"\n[run_sweep] wrote {out_root / 'sweep_results.csv'} "
          f"and {out_root / 'summary.json'}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", required=True)
    p.add_argument(
        "--family",
        choices=("forecast_6h", "forecast_24h", "reconstruction_24h"),
        default="forecast_24h",
        help="Experiment family. Anchors every trial to the family's BASE.",
    )
    p.add_argument(
        "--strategy", choices=("optuna", "grid"), default="optuna",
        help="HP exploration strategy. 'optuna' (default) uses TPE + "
             "Hyperband; 'grid' falls back to the legacy hand-coded "
             "SweepRun list.",
    )
    p.add_argument("--n-trials", type=int, default=30,
                   help="Optuna: number of NEW trials to run (existing "
                        "trials in the study count separately).")
    p.add_argument("--max-epochs", type=int, default=30,
                   help="Optuna: per-trial epoch budget AND Hyperband's "
                        "max_resource.")
    p.add_argument("--study-name", default=None,
                   help="Override the auto-generated study name.")
    p.add_argument("--resume", action="store_true",
                   help="Continue an existing study at the storage path. "
                        "(Optuna already does this implicitly via "
                        "load_if_exists=True; this flag is informational "
                        "and suppresses the 'study exists' note.)")
    p.add_argument("--train-extra", default=None,
                   help="Extra flags forwarded to train.py, as a single "
                        "quoted string (e.g. \"--max-voyages 50 "
                        "--num-workers 0 --no-compile --precision fp32 "
                        "--skip-test\"). Used by smoke tests.")

    # Grid-only flags (kept for backwards compat).
    p.add_argument("--only", nargs="+", default=None,
                   help="grid-only: restrict to a subset of run names.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands / study config without executing.")
    p.add_argument("--continue-on-error", action="store_true",
                   help="Keep going if a run / trial fails.")
    p.add_argument("--python", default=sys.executable,
                   help="Python interpreter to use for the sub-runs.")
    p.add_argument("--force", action="store_true",
                   help="grid-only: re-run all configs (ignore "
                        "sweep_state.json).")
    p.add_argument("--rerun-failed", action="store_true",
                   help="grid-only: re-run failed configs.")
    p.add_argument(
        "--no-family-subdir",
        action="store_true",
        help="Write outputs directly under --out-root instead of "
             "<out-root>/<family>/.",
    )
    args = p.parse_args()

    print(f"[run_sweep] family   = {args.family}")
    print(f"[run_sweep] strategy = {args.strategy}")

    out_root = Path(args.out_root)
    if not args.no_family_subdir:
        out_root = out_root / args.family
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[run_sweep] out_root -> {out_root}")

    if args.strategy == "optuna":
        _run_optuna(args, out_root)
    else:
        _run_grid(args, out_root)


if __name__ == "__main__":
    main()
