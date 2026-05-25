"""Hyperparameter tuning with Optuna (TPE + Hyperband + SQLite resume).

Phase 7c.6: this module replaces the hand-coded ``SWEEP_RUNS`` grid with
an Optuna-driven search. The legacy grid (``_LEGACY_SWEEP_RUNS`` /
``get_sweep_runs``) is kept around as a ``--strategy grid`` fallback for
backward compatibility.

Why Optuna?
-----------
The 8-variant × 3-family training matrix is ~184 runs deep. Hand-coded
grids burn compute exploring obviously-bad configs to completion; TPE
focuses on the productive region of search space, and Hyperband prunes
the bottom-performing trials early. Together they typically save 50-80%
of the wall-clock for the same final quality.

Family-specific search spaces
-----------------------------
``family_search_space(trial, family)`` returns the per-trial sampled HPs.
The bounds reflect the structural differences between families:

* ``forecast_6h``: short rollout (72 decoder steps), so we can afford
  larger batch sizes (up to 1024) and a fairly wide LR range.
* ``forecast_24h``: 144 decoder steps -> memory pressure -> smaller
  batches (32-256) and lower LR ceiling.
* ``reconstruction_24h``: same as forecast_24h but adds the sparsify
  HPs (holdout fraction, strategy) so we can tune the data corruption
  schedule alongside the model.

Pruning via per-epoch metrics_epoch.csv polling
-----------------------------------------------
``_run_train_with_pruning`` launches train.py as a subprocess and
periodically (every ``_POLL_INTERVAL_S``) reads the run's
``metrics_epoch.csv``. After each new epoch row we call
``trial.report(val_ade, epoch)`` and ``trial.should_prune()``; if
Hyperband says to prune, we kill the subprocess and raise
``optuna.TrialPruned``.

The horizon column we monitor depends on the family:
* forecast_6h          -> val_ade_360m
* forecast_24h         -> val_ade_1440m
* reconstruction_24h   -> val_ade_1440m

Resume / inspection
-------------------
The SQLite study lives at ``<out_root>/<family>/optuna_study.db`` (NOT
hidden — point ``optuna-dashboard`` at it to browse trials live).
Re-running ``run_sweep.py`` against the same out-root with ``--resume``
continues sampling from where it left off; new trials append to the
study, completed trials are skipped.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from arctic_ais.models.dest_seq2seq_gru.ablation import get_base


# ---------------------------------------------------------------------------
# Public helpers (BASE accessor)
# ---------------------------------------------------------------------------

def get_base_hp(family: str = "forecast_24h") -> dict[str, Any]:
    """Wrapper for the family-keyed BASE config. Kept under a distinct name
    from ``ablation.get_base`` so importing modules can be explicit about
    where the config came from.
    """
    return get_base(family)


# Backwards-compat alias used by the legacy run_sweep.py imports and the
# CSV header logic in the grid fallback.
BASE: dict[str, Any] = get_base("forecast_6h")


# ---------------------------------------------------------------------------
# Family -> primary metric column in metrics_epoch.csv
# ---------------------------------------------------------------------------

_FAMILY_TO_HORIZON_COL: dict[str, str] = {
    "forecast_6h": "val_ade_360m",
    "forecast_24h": "val_ade_1440m",
    "reconstruction_24h": "val_ade_1440m",
}


def horizon_column_for(family: str) -> str:
    """Return the metrics_epoch.csv column name that Optuna optimises on
    for the given family. Raise on unknown families.
    """
    try:
        return _FAMILY_TO_HORIZON_COL[family]
    except KeyError as e:
        raise ValueError(f"unknown family {family!r}") from e


# ---------------------------------------------------------------------------
# Family-specific Optuna search spaces
# ---------------------------------------------------------------------------

def family_search_space(trial, family: str) -> dict[str, Any]:
    """Sample one config from the family-specific HP search space.

    Returns a flat dict of override values to merge into the family BASE
    before invoking train.py. The returned keys match ``train.py`` CLI
    flag names (after underscore-replace -> hyphen).
    """
    import optuna  # local import so the module loads even without optuna

    if family == "forecast_6h":
        return {
            "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
            "enc_hidden": trial.suggest_categorical("enc_hidden", [128, 256, 512]),
            "dec_hidden": trial.suggest_categorical("dec_hidden", [256, 512, 1024]),
            "enc_layers": trial.suggest_int("enc_layers", 1, 3),
            "dec_layers": trial.suggest_int("dec_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "teacher_forcing_p": trial.suggest_float("teacher_forcing_p", 0.0, 0.8),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512, 1024]),
            "w_dest": trial.suggest_float("w_dest", 0.1, 1.0),
            "w_tal": trial.suggest_float("w_tal", 0.0, 1.0),
        }
    if family == "forecast_24h":
        # 24h: lower LR (longer rollout = larger gradient accumulation),
        #      smaller batch_size (memory pressure from 144-step decoder).
        return {
            "lr": trial.suggest_float("lr", 2e-4, 1.5e-3, log=True),
            "enc_hidden": trial.suggest_categorical("enc_hidden", [128, 256, 512]),
            "dec_hidden": trial.suggest_categorical("dec_hidden", [256, 512]),
            "enc_layers": trial.suggest_int("enc_layers", 1, 3),
            "dec_layers": trial.suggest_int("dec_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "teacher_forcing_p": trial.suggest_float("teacher_forcing_p", 0.0, 0.7),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
            "w_dest": trial.suggest_float("w_dest", 0.1, 1.0),
            "w_tal": trial.suggest_float("w_tal", 0.0, 1.0),
        }
    if family == "reconstruction_24h":
        # Same backbone as forecast_24h + sparsify-specific HPs to tune.
        # The sparsify RATE itself is fixed (24h, per family definition);
        # we tune holdout fraction and strategy.
        space = family_search_space(trial, "forecast_24h")
        space["sparsify_holdout_fraction"] = trial.suggest_float(
            "sparsify_holdout_fraction", 0.3, 0.7,
        )
        space["sparsify_strategy"] = trial.suggest_categorical(
            "sparsify_strategy", ["regular", "random"],
        )
        return space
    raise ValueError(f"unknown family {family!r}")


# ---------------------------------------------------------------------------
# Optuna study creation
# ---------------------------------------------------------------------------

def make_study(
    family: str,
    storage_path: Path,
    study_name: Optional[str] = None,
    *,
    min_resource: int = 3,
    max_resource: int = 30,
    reduction_factor: int = 3,
    seed: int = 42,
    n_startup_trials: int = 8,
):
    """Create or resume an Optuna study with TPE + Hyperband on SQLite.

    Parameters
    ----------
    family
        Experiment family ('forecast_6h' / 'forecast_24h' /
        'reconstruction_24h'). Validated against
        ``_FAMILY_TO_HORIZON_COL``.
    storage_path
        SQLite file path (e.g. ``runs/foo/forecast_24h/optuna_study.db``).
        Created if missing.
    study_name
        Override the auto-generated study name (default: ``gru_<family>``).
    min_resource / max_resource / reduction_factor
        HyperbandPruner bracket parameters. Defaults follow the spec:
        rungs at 3, 9, 27 epochs (eta=3 with max=30).
    seed
        TPE sampler seed.
    n_startup_trials
        Random exploration phase before TPE kicks in.
    """
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import HyperbandPruner

    # Validate family upfront so a typo surfaces here rather than mid-trial.
    horizon_column_for(family)

    sampler = TPESampler(
        seed=seed,
        n_startup_trials=n_startup_trials,
        multivariate=True,
    )
    pruner = HyperbandPruner(
        min_resource=min_resource,
        max_resource=max_resource,
        reduction_factor=reduction_factor,
    )

    storage_path = Path(storage_path)
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    # SQLite URL on Windows requires forward slashes / 3-slash prefix.
    storage_url = f"sqlite:///{storage_path.as_posix()}"

    return optuna.create_study(
        study_name=study_name or f"gru_{family}",
        storage=storage_url,
        sampler=sampler,
        pruner=pruner,
        direction="minimize",  # val ADE@<family horizon>, lower is better
        load_if_exists=True,
    )


# ---------------------------------------------------------------------------
# Subprocess + per-epoch pruning hook
# ---------------------------------------------------------------------------

_POLL_INTERVAL_S = 15.0  # how often we re-read metrics_epoch.csv


def _build_trial_cli_args(
    family: str,
    overrides: dict[str, Any],
    out_dir: Path,
    *,
    max_epochs: int,
    train_extra: list[str],
) -> list[str]:
    """Translate (family BASE + Optuna overrides) into train.py argv.

    Mirrors AblationRun.as_args but takes overrides as a plain dict
    instead of a dataclass.
    """
    base = get_base(family)
    merged: dict[str, Any] = {**base, **overrides}
    # Optuna overrides the epoch count.
    merged["epochs"] = int(max_epochs)

    argv: list[str] = []
    for k, v in merged.items():
        if v is None:
            continue
        cli = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                argv.append(cli)
        elif isinstance(v, (list, tuple)):
            argv.extend([cli] + [str(x) for x in v])
        else:
            argv.extend([cli, str(v)])
    argv.extend(["--out", str(out_dir)])
    argv.extend(list(train_extra))
    return argv


def _read_epoch_rows(csv_path: Path) -> list[dict[str, str]]:
    """Best-effort read of metrics_epoch.csv. Returns [] if missing /
    malformed / mid-write. We import csv lazily to keep imports cheap.
    """
    import csv as _csv
    if not csv_path.exists():
        return []
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            return list(_csv.DictReader(f))
    except OSError:
        return []


def _safe_float(s: Any) -> float:
    try:
        v = float(s)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _run_train_with_pruning(
    trial,
    cmd_args: list[str],
    family: str,
    out_dir: Path,
    *,
    log_handle=None,
) -> float:
    """Launch train.py as a subprocess and poll metrics_epoch.csv.

    Reports val ADE at the family's target horizon to Optuna after each
    new epoch row. Raises ``optuna.TrialPruned`` if Hyperband decides to
    prune. Returns the best val ADE seen at trial completion.
    """
    import optuna

    horizon_col = horizon_column_for(family)
    csv_path = out_dir / "metrics_epoch.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use shell=False; on Windows Popen takes a list directly. We capture
    # stdout/stderr to the log file (if any) so the dispatcher's console
    # is readable.
    if log_handle is not None:
        proc = subprocess.Popen(
            cmd_args, stdout=log_handle, stderr=subprocess.STDOUT,
        )
    else:
        proc = subprocess.Popen(cmd_args)

    last_seen_epoch = -1
    best_so_far = float("inf")
    try:
        while proc.poll() is None:
            time.sleep(_POLL_INTERVAL_S)
            rows = _read_epoch_rows(csv_path)
            if not rows:
                continue
            new_rows = [
                r for r in rows
                if int(_safe_float(r.get("epoch", "-1"))) > last_seen_epoch
            ]
            if not new_rows:
                continue
            for r in new_rows:
                epoch = int(_safe_float(r.get("epoch", "-1")))
                val_ade = _safe_float(r.get(horizon_col))
                if val_ade != val_ade:  # NaN guard
                    continue
                trial.report(val_ade, step=epoch)
                if val_ade < best_so_far:
                    best_so_far = val_ade
                last_seen_epoch = epoch
                if trial.should_prune():
                    # Kill the subprocess and surface the prune to Optuna.
                    try:
                        proc.kill()
                        proc.wait(timeout=10)
                    except Exception:
                        pass
                    raise optuna.TrialPruned()

        # Subprocess finished; ensure we drain any final epoch rows we
        # haven't reported yet.
        rows = _read_epoch_rows(csv_path)
        for r in rows:
            epoch = int(_safe_float(r.get("epoch", "-1")))
            if epoch <= last_seen_epoch:
                continue
            val_ade = _safe_float(r.get(horizon_col))
            if val_ade == val_ade and val_ade < best_so_far:
                best_so_far = val_ade
            last_seen_epoch = epoch

        rc = proc.returncode
        if rc != 0:
            # train.py crashed before producing usable metrics — Optuna
            # treats trial failures via raising RuntimeError, which marks
            # the trial as FAIL (not PRUNED, not COMPLETE).
            raise RuntimeError(
                f"train.py exited with returncode={rc} for trial "
                f"{trial.number}; see {out_dir / 'train.log'}"
            )

        if not (best_so_far < float("inf")):
            # Subprocess succeeded but no usable rows. Treat as fail so
            # the study doesn't pretend we have a valid number.
            raise RuntimeError(
                f"no usable epoch rows in {csv_path}; trial {trial.number}"
            )
        return best_so_far
    finally:
        # Guarantee the subprocess is dead even if we raised above.
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def objective(
    trial,
    family: str,
    out_root: Path,
    *,
    max_epochs: int,
    train_extra: Optional[list[str]] = None,
    python_executable: Optional[str] = None,
) -> float:
    """Run a single Optuna trial and return val ADE at the family horizon.

    Each trial gets its own subdirectory under ``out_root`` so artefacts
    don't collide. The trial's params dict is also written as
    ``trial_<number>_params.json`` for offline inspection.
    """
    train_extra = list(train_extra or [])
    python_exe = python_executable or sys.executable

    overrides = family_search_space(trial, family)
    trial_dir = out_root / f"trial_{trial.number:04d}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    # Persist sampled params for offline inspection.
    (trial_dir / "trial_params.json").write_text(
        json.dumps(
            {"number": trial.number, "params": dict(trial.params),
             "overrides": overrides, "family": family},
            indent=2, default=str,
        )
    )

    cmd = [python_exe, "-m", "arctic_ais.models.dest_seq2seq_gru.train"]
    cmd += _build_trial_cli_args(
        family=family,
        overrides=overrides,
        out_dir=trial_dir,
        max_epochs=max_epochs,
        train_extra=train_extra,
    )

    log_path = trial_dir / "train.log"
    with open(log_path, "w", encoding="utf-8") as logf:
        logf.write(f"# cmd: {' '.join(cmd)}\n")
        logf.flush()
        return _run_train_with_pruning(
            trial, cmd, family=family, out_dir=trial_dir, log_handle=logf,
        )


# ---------------------------------------------------------------------------
# Legacy hand-coded grid (kept as ``--strategy grid`` fallback)
# ---------------------------------------------------------------------------

@dataclass
class SweepRun:
    name: str
    description: str
    overrides: dict[str, Any] = field(default_factory=dict)

    def as_args(self, out_root: str, family: str = "forecast_24h") -> list[str]:
        """Turn this run into argparse argv (excluding the python -m prefix)."""
        argv: list[str] = []
        base = get_base(family)
        merged: dict[str, Any] = {**base, **self.overrides}
        for k, v in merged.items():
            if v is None:
                continue
            cli = "--" + k.replace("_", "-")
            if isinstance(v, bool):
                if v:
                    argv.append(cli)
            elif isinstance(v, (list, tuple)):
                argv.extend([cli] + [str(x) for x in v])
            else:
                argv.extend([cli, str(v)])
        argv.extend(["--out", f"{out_root.rstrip('/')}/{self.name}"])
        return argv


_LEGACY_SWEEP_RUNS: list[SweepRun] = [
    SweepRun("base", "BASE config — reference for all deltas below."),
    SweepRun("enc_hidden_128", "Halve encoder width.", {"enc_hidden": 128}),
    SweepRun("enc_hidden_512", "Double encoder width.", {"enc_hidden": 512}),
    SweepRun("dec_hidden_256", "Halve decoder width.", {"dec_hidden": 256}),
    SweepRun("dec_hidden_1024", "Double decoder width (large model).",
             {"dec_hidden": 1024}),
    SweepRun("layers_1_1", "Shallowest: 1 enc layer, 1 dec layer.",
             {"enc_layers": 1, "dec_layers": 1}),
    SweepRun("layers_3_3*", "Deepest: 3+3 layers.",
             {"enc_layers": 3, "dec_layers": 3}),
    SweepRun("lr_5e-4", "Halve learning rate.", {"lr": 5e-4}),
    SweepRun("lr_2e-3", "Double learning rate.", {"lr": 2e-3}),
    SweepRun("dropout_0", "No dropout — does the model overfit?",
             {"dropout": 0.0}),
    SweepRun("dropout_0.3", "Heavier dropout — does it underfit?",
             {"dropout": 0.3}),
    SweepRun("tf_0.0", "Free-running training.", {"teacher_forcing_p": 0.0}),
    SweepRun("tf_0.3", "Light teacher forcing.", {"teacher_forcing_p": 0.3}),
    SweepRun("tf_0.7", "Heavy teacher forcing.", {"teacher_forcing_p": 0.7}),
    SweepRun("loss_traj_only", "Disable destination + TAL losses.",
             {"w_dest": 0.0, "w_tal": 0.0}),
    SweepRun("loss_dest_heavy", "Triple weight on dest loss.", {"w_dest": 1.5}),
    SweepRun("loss_tal_heavy", "Triple weight on TAL loss.", {"w_tal": 1.0}),
]


# Backwards-compat aliases used by the legacy run_sweep.py imports.
SWEEP_RUNS = _LEGACY_SWEEP_RUNS


def get_sweep_runs(family: str = "forecast_24h") -> list[SweepRun]:
    """Legacy grid sweep — returns the hand-coded SweepRun list.

    The Optuna path (the default) does NOT call this. Used only when
    ``run_sweep.py --strategy grid`` is invoked.
    """
    _ = family
    return list(_LEGACY_SWEEP_RUNS)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--family",
        choices=("forecast_6h", "forecast_24h", "reconstruction_24h"),
        default="forecast_24h",
    )
    p.add_argument(
        "--show-space", action="store_true",
        help="Print the Optuna search space (a fresh trial sample) "
             "instead of the legacy grid.",
    )
    args = p.parse_args()

    base = get_base(args.family)
    print(f"family: {args.family}")
    print(f"BASE config: {base}\n")
    print(f"primary metric column: {horizon_column_for(args.family)}\n")

    if args.show_space:
        import optuna
        # Run a single fixed-seed trial against a dummy study just to
        # print one sample from the space.
        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.RandomSampler(seed=0))
        trial = study.ask()
        sampled = family_search_space(trial, args.family)
        print(f"sample HP draw ({args.family}):")
        for k, v in sampled.items():
            print(f"  {k:30s}  {v}")
    else:
        print(f"{len(_LEGACY_SWEEP_RUNS)} legacy grid configs (fallback):\n")
        for run in _LEGACY_SWEEP_RUNS:
            delta = ", ".join(f"{k}={v}" for k, v in run.overrides.items()) or "(BASE)"
            print(f"  {run.name:24s}  {delta}")
            print(f"      {run.description}")
