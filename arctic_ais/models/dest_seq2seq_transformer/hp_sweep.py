"""Hyperparameter tuning for the Transformer baseline.

Phase 7c.6: this module now defaults to Optuna (TPE + Hyperband + SQLite
resume) for HP search. The legacy hand-coded grid (``SWEEP_CONFIGS`` +
``build_sweep_commands``) is still importable and is reachable via
``run_sweep --strategy grid``.

What changed vs. Phase 7c.5
---------------------------
* ``family_search_space_transformer(trial, family)`` defines per-family
  Optuna search spaces (see docstring).
* ``make_study`` / ``objective`` / ``_run_train_with_pruning`` provide
  the Optuna scaffolding with per-epoch reporting from train.py's
  ``metrics_epoch.csv``.
* ``main()`` grows ``--strategy {optuna,grid}`` (default optuna),
  ``--n-trials``, ``--max-epochs``, ``--study-name``, ``--resume``,
  ``--train-extra``.

Pruning hook
------------
We launch ``train.py`` as a subprocess and poll
``<out>/metrics_epoch.csv`` every 15s. After each new epoch row we call
``trial.report(val_ade_<H>, epoch)`` and check
``trial.should_prune()``; if pruned, we kill the subprocess and raise
``optuna.TrialPruned``.

The horizon column depends on the family (Transformer train.py emits
``val_ade_{H}min``):
* forecast_6h          -> val_ade_360min
* forecast_24h         -> val_ade_1440min
* reconstruction_24h   -> val_ade_1440min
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

from arctic_ais.models.dest_seq2seq_transformer.logging_utils import (
    SweepState,
    append_sweep_result,
)


# ---------------------------------------------------------------------------
# Family-keyed BASELINE configurations
# ---------------------------------------------------------------------------

_SHARED_HP: dict[str, Any] = {
    "d_model": 256,
    "nhead": 8,
    "enc_layers": 4,
    "dec_layers": 4,
    "dim_feedforward": 1024,
    "dropout": 0.1,
    "lr": 2e-4,
    "warmup_steps": 4000,
    "w_traj": 1.0,
    "w_dest": 0.5,
    "w_endpoint": 0.3,
    "scheduled_sampling_p": 0.25,
    "use_dest_conditioning": True,
    "use_static": True,
    "use_positional_encoding": True,
    "use_dt_channel": True,
    "precision": "bf16",
    "compile": True,
}


def get_base(family: str = "forecast_24h") -> dict[str, Any]:
    """Return BASELINE config for the chosen experiment family."""
    if family == "forecast_6h":
        return dict(
            _SHARED_HP,
            resolution="coarse",
            encoder_horizon_min=60,
            decoder_horizon_min=360,
            use_ice=False,
            sparsify_rate=None,
        )
    if family == "forecast_24h":
        return dict(
            _SHARED_HP,
            resolution="xcoarse",
            encoder_horizon_min=60,
            decoder_horizon_min=1440,
            use_ice=True,
            sparsify_rate=None,
        )
    if family == "reconstruction_24h":
        return dict(
            _SHARED_HP,
            resolution="xcoarse",
            encoder_horizon_min=60,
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


BASELINE: dict[str, Any] = get_base("forecast_6h")


# ---------------------------------------------------------------------------
# Family -> primary metric column
# ---------------------------------------------------------------------------

_FAMILY_TO_HORIZON_COL: dict[str, str] = {
    "forecast_6h": "val_ade_360min",
    "forecast_24h": "val_ade_1440min",
    "reconstruction_24h": "val_ade_1440min",
}


def horizon_column_for(family: str) -> str:
    """Return the metrics_epoch.csv column name Optuna optimises on for
    the given family. Note Transformer uses ``val_ade_<H>min`` whereas
    GRU uses ``val_ade_<H>m``.
    """
    try:
        return _FAMILY_TO_HORIZON_COL[family]
    except KeyError as e:
        raise ValueError(f"unknown family {family!r}") from e


# ---------------------------------------------------------------------------
# Family-specific Optuna search spaces (Transformer)
# ---------------------------------------------------------------------------

def family_search_space_transformer(trial, family: str) -> dict[str, Any]:
    """Sample one Transformer config from the family-specific search space.

    Bounds rationale
    ----------------
    * forecast_6h: 60-min encoder, 360-min decoder, 5 input channels.
      LR floor 1e-4 because warmup is short relative to dataset size.
    * forecast_24h: 60-min encoder, 1440-min decoder (240 decoder steps
      with xcoarse=6min). Memory-bound -> smaller d_model option (128)
      and smaller batch sizes. LR floor 5e-5 (longer rollout = more
      gradient noise).
    * reconstruction_24h: same backbone as forecast_24h + sparsify HPs.
    """
    import optuna  # noqa: F401  (import for runtime availability check)

    if family == "forecast_6h":
        return {
            "lr": trial.suggest_float("lr", 1e-4, 5e-4, log=True),
            "d_model": trial.suggest_categorical("d_model", [128, 256, 384]),
            "nhead": trial.suggest_categorical("nhead", [4, 8]),
            "num_encoder_layers": trial.suggest_int("num_encoder_layers", 2, 6),
            "num_decoder_layers": trial.suggest_int("num_decoder_layers", 2, 6),
            "dim_feedforward": trial.suggest_categorical(
                "dim_feedforward", [512, 1024, 2048],
            ),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
            "warmup_steps": trial.suggest_categorical(
                "warmup_steps", [500, 2000, 4000, 8000],
            ),
            "scheduled_sampling_p": trial.suggest_float(
                "scheduled_sampling_p", 0.0, 0.5,
            ),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
            "w_dest": trial.suggest_float("w_dest", 0.1, 1.0),
            "w_endpoint": trial.suggest_float("w_endpoint", 0.0, 1.0),
        }
    if family == "forecast_24h":
        return {
            "lr": trial.suggest_float("lr", 5e-5, 3e-4, log=True),
            "d_model": trial.suggest_categorical("d_model", [128, 256, 384]),
            "nhead": trial.suggest_categorical("nhead", [4, 8]),
            "num_encoder_layers": trial.suggest_int("num_encoder_layers", 2, 4),
            "num_decoder_layers": trial.suggest_int("num_decoder_layers", 2, 4),
            "dim_feedforward": trial.suggest_categorical(
                "dim_feedforward", [512, 1024],
            ),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
            "warmup_steps": trial.suggest_categorical(
                "warmup_steps", [500, 2000, 4000],
            ),
            "scheduled_sampling_p": trial.suggest_float(
                "scheduled_sampling_p", 0.0, 0.5,
            ),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
            "w_dest": trial.suggest_float("w_dest", 0.1, 1.0),
            "w_endpoint": trial.suggest_float("w_endpoint", 0.0, 1.0),
        }
    if family == "reconstruction_24h":
        space = family_search_space_transformer(trial, "forecast_24h")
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
    """Create or resume an Optuna study with TPE + Hyperband on SQLite."""
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import HyperbandPruner

    horizon_column_for(family)  # validate

    sampler = TPESampler(
        seed=seed, n_startup_trials=n_startup_trials, multivariate=True,
    )
    pruner = HyperbandPruner(
        min_resource=min_resource,
        max_resource=max_resource,
        reduction_factor=reduction_factor,
    )
    storage_path = Path(storage_path)
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage_url = f"sqlite:///{storage_path.as_posix()}"
    return optuna.create_study(
        study_name=study_name or f"transformer_{family}",
        storage=storage_url,
        sampler=sampler,
        pruner=pruner,
        direction="minimize",
        load_if_exists=True,
    )


# ---------------------------------------------------------------------------
# Subprocess + per-epoch pruning hook
# ---------------------------------------------------------------------------

_POLL_INTERVAL_S = 15.0


def _read_epoch_rows(csv_path: Path) -> list[dict[str, str]]:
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
    """Same pattern as the GRU version — see its docstring."""
    import optuna

    horizon_col = horizon_column_for(family)
    csv_path = out_dir / "metrics_epoch.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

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
                if val_ade != val_ade:
                    continue
                trial.report(val_ade, step=epoch)
                if val_ade < best_so_far:
                    best_so_far = val_ade
                last_seen_epoch = epoch
                if trial.should_prune():
                    try:
                        proc.kill()
                        proc.wait(timeout=10)
                    except Exception:
                        pass
                    raise optuna.TrialPruned()

        rows = _read_epoch_rows(csv_path)
        for r in rows:
            epoch = int(_safe_float(r.get("epoch", "-1")))
            if epoch <= last_seen_epoch:
                continue
            val_ade = _safe_float(r.get(horizon_col))
            if val_ade == val_ade and val_ade < best_so_far:
                best_so_far = val_ade
            last_seen_epoch = epoch

        if proc.returncode != 0:
            raise RuntimeError(
                f"train.py exited with returncode={proc.returncode} for "
                f"trial {trial.number}; see {out_dir / 'train.log'}"
            )
        if not (best_so_far < float("inf")):
            raise RuntimeError(
                f"no usable epoch rows in {csv_path}; trial {trial.number}"
            )
        return best_so_far
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Translate (BASE + Optuna overrides) into train.py argv
# ---------------------------------------------------------------------------

# Mapping from our config dict keys to Transformer train.py CLI flags.
_KEY_TO_FLAG = {
    "d_model":                "--d-model",
    "nhead":                  "--nhead",
    "num_encoder_layers":     "--enc-layers",
    "num_decoder_layers":     "--dec-layers",
    "enc_layers":             "--enc-layers",
    "dec_layers":             "--dec-layers",
    "dim_feedforward":        "--dim-feedforward",
    "dropout":                "--dropout",
    "lr":                     "--lr",
    "warmup_steps":           "--warmup-steps",
    "w_traj":                 "--w-traj",
    "w_dest":                 "--w-dest",
    "w_endpoint":             "--w-endpoint",
    "scheduled_sampling_p":   "--scheduled-sampling-p",
    "precision":              "--precision",
    "resolution":             "--resolution",
    "encoder_horizon_min":    "--encoder-horizon-min",
    "decoder_horizon_min":    "--decoder-horizon-min",
    "sparsify_rate":          "--sparsify-rate",
    "sparsify_holdout_fraction": "--sparsify-holdout-fraction",
    "sparsify_strategy":      "--sparsify-strategy",
    "batch_size":             "--batch-size",
    "epochs":                 "--epochs",
}


def _config_to_cli_args(cfg: dict) -> list[str]:
    """Translate a merged Transformer config dict into train.py argv.

    Same semantics as the legacy version; kept here so ablation.py's
    ``from arctic_ais.models.dest_seq2seq_transformer.hp_sweep import
    _config_to_cli_args`` continues to work.
    """
    args: list[str] = []
    for k, v in cfg.items():
        if v is None:
            continue
        if k == "use_ice":
            if v:
                args.append("--use-ice")
            continue
        if k == "use_dest_conditioning":
            if not v:
                args.append("--no-dest-conditioning")
            continue
        if k == "use_static":
            if not v:
                args.append("--no-static")
            continue
        if k == "use_positional_encoding":
            if not v:
                args.append("--no-positional-encoding")
            continue
        if k == "use_dt_channel":
            if not v:
                args.append("--no-dt-channel")
            continue
        if k == "compile":
            if not v:
                args.append("--no-compile")
            continue
        flag = _KEY_TO_FLAG.get(k)
        if flag is None:
            continue
        args.extend([flag, str(v)])
    return args


def _build_trial_cli_args(
    family: str,
    overrides: dict[str, Any],
    out_dir: Path,
    *,
    max_epochs: int,
    train_extra: list[str],
) -> list[str]:
    """Build the full Transformer train.py argv for an Optuna trial."""
    base = get_base(family)
    merged: dict[str, Any] = {**base, **overrides}
    merged["epochs"] = int(max_epochs)
    argv = _config_to_cli_args(merged)
    argv.extend(["--out", str(out_dir)])
    argv.extend(list(train_extra))
    return argv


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
    train_extra = list(train_extra or [])
    python_exe = python_executable or sys.executable

    overrides = family_search_space_transformer(trial, family)
    trial_dir = out_root / f"trial_{trial.number:04d}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    (trial_dir / "trial_params.json").write_text(
        json.dumps(
            {"number": trial.number, "params": dict(trial.params),
             "overrides": overrides, "family": family},
            indent=2, default=str,
        )
    )

    cmd = [python_exe, "-m", "arctic_ais.models.dest_seq2seq_transformer.train"]
    cmd += _build_trial_cli_args(
        family=family, overrides=overrides, out_dir=trial_dir,
        max_epochs=max_epochs, train_extra=train_extra,
    )

    log_path = trial_dir / "train.log"
    with open(log_path, "w", encoding="utf-8") as logf:
        logf.write(f"# cmd: {' '.join(cmd)}\n")
        logf.flush()
        return _run_train_with_pruning(
            trial, cmd, family=family, out_dir=trial_dir, log_handle=logf,
        )


# ---------------------------------------------------------------------------
# Legacy grid (kept for --strategy grid backward compatibility)
# ---------------------------------------------------------------------------

SWEEP_CONFIGS: list[dict] = [
    {"name": "baseline"},
    {"name": "dmodel_128", "d_model": 128, "dim_feedforward": 512},
    {"name": "dmodel_512", "d_model": 512, "dim_feedforward": 2048},
    {"name": "nhead_4",  "nhead": 4},
    {"name": "nhead_16", "nhead": 16},
    {"name": "layers_2", "enc_layers": 2, "dec_layers": 2},
    {"name": "layers_6", "enc_layers": 6, "dec_layers": 6},
    {"name": "lr_1e-4", "lr": 1e-4},
    {"name": "lr_5e-4", "lr": 5e-4},
    {"name": "dropout_0.0", "dropout": 0.0},
    {"name": "dropout_0.3", "dropout": 0.3},
    {"name": "warmup_1000", "warmup_steps": 1000},
    {"name": "dest_heavy",
     "w_traj": 0.5, "w_dest": 1.5, "w_endpoint": 0.3},
    {"name": "traj_only",
     "w_traj": 1.0, "w_dest": 0.0, "w_endpoint": 0.0},
]


def build_sweep_commands(
    out_root: str = "runs/hp_sweep",
    extra_args: Optional[list[str]] = None,
    family: str = "forecast_24h",
) -> list[tuple[str, list[str], dict]]:
    """Legacy grid path: build (run_name, argv, resolved_cfg) tuples."""
    extra_args = extra_args or []
    baseline = get_base(family)
    rows: list[tuple[str, list[str], dict]] = []
    for raw in SWEEP_CONFIGS:
        cfg = dict(baseline)
        cfg.update({k: v for k, v in raw.items() if k != "name"})
        run_name = raw["name"]
        out_dir = f"{out_root}/{run_name}"
        argv = _config_to_cli_args(cfg) + ["--out", out_dir] + list(extra_args)
        rows.append((run_name, argv, cfg))
    return rows


def print_commands(out_root: str, extra_args: list[str], family: str) -> None:
    rows = build_sweep_commands(
        out_root=out_root, extra_args=extra_args, family=family,
    )
    print(f"# family: {family} (legacy grid)")
    print(f"# {len(rows)} sweep runs:\n")
    for name, argv, _ in rows:
        cmd = (
            f"{sys.executable} -m arctic_ais.models.dest_seq2seq_transformer.train "
            + " ".join(shlex.quote(a) for a in argv)
        )
        print(f"# --- {name} ---")
        print(cmd)
        print()


def _read_test_metrics(run_dir: Path) -> Optional[dict]:
    p = run_dir / "test_metrics.json"
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _read_last_epoch_csv(run_dir: Path) -> Optional[dict]:
    p = run_dir / "metrics_epoch.csv"
    if not p.exists():
        return None
    try:
        import csv
        with open(p, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            last = None
            for row in reader:
                last = row
            return last
    except OSError:
        return None


def _build_result_row(
    name: str,
    cfg: dict,
    out_dir: Path,
    status: str,
    return_code: int,
    training_time_min: float,
) -> dict:
    """Used by ablation.py's run_sweep — kept signature-compatible."""
    test = _read_test_metrics(out_dir) or {}
    last = _read_last_epoch_csv(out_dir) or {}

    def _f(d: dict, key: str) -> Optional[float]:
        v = d.get(key)
        if v is None or v == "":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    row = {
        "name": name,
        "status": status,
        "return_code": return_code,
        "training_time_min": f"{training_time_min:.2f}",
        "d_model": cfg.get("d_model"),
        "nhead": cfg.get("nhead"),
        "enc_layers": cfg.get("enc_layers"),
        "dec_layers": cfg.get("dec_layers"),
        "dim_feedforward": cfg.get("dim_feedforward"),
        "dropout": cfg.get("dropout"),
        "lr": cfg.get("lr"),
        "warmup_steps": cfg.get("warmup_steps"),
        "w_traj": cfg.get("w_traj"),
        "w_dest": cfg.get("w_dest"),
        "w_endpoint": cfg.get("w_endpoint"),
        "scheduled_sampling_p": cfg.get("scheduled_sampling_p"),
        "use_dest_conditioning": cfg.get("use_dest_conditioning", True),
        "use_static": cfg.get("use_static", True),
        "use_positional_encoding": cfg.get("use_positional_encoding", True),
        "use_dt_channel": cfg.get("use_dt_channel", True),
        "precision": cfg.get("precision", "bf16"),
        "compile": cfg.get("compile", True),
        "resolution": cfg.get("resolution"),
        "decoder_horizon_min": cfg.get("decoder_horizon_min"),
        "use_ice": cfg.get("use_ice", False),
        "sparsify_rate": cfg.get("sparsify_rate"),
        "val_loss": _f(last, "val_loss"),
        "val_ade_360min": _f(last, "val_ade_360min"),
        "val_fde_360min": _f(last, "val_fde_360min"),
        "test_ade_360min": _f(test, "ade_360min"),
        "test_fde_360min": _f(test, "fde_360min"),
        "dest_top1": _f(test, "dest_top1") or _f(last, "val_dest_top1"),
        "dest_top5": _f(test, "dest_top5") or _f(last, "val_dest_top5"),
        "out_dir": str(out_dir),
    }
    return row


def run_sweep_grid(
    out_root: str,
    extra_args: list[str],
    dry_run: bool = True,
    family: str = "forecast_24h",
) -> None:
    """Legacy grid sweep (kept for backwards compat)."""
    rows = build_sweep_commands(
        out_root=out_root, extra_args=extra_args, family=family,
    )
    Path(out_root).mkdir(parents=True, exist_ok=True)
    summary_path = Path(out_root) / "sweep_summary.json"
    results_csv = Path(out_root) / "sweep_results.csv"
    state = SweepState(Path(out_root) / "sweep_state.json")
    summary: list[dict] = []

    n_total = len(rows)
    n_skipped = 0
    for i, (name, argv, cfg) in enumerate(rows, 1):
        run_dir = Path(out_root) / name
        if state.is_completed(name):
            print(f"\n[{i}/{n_total}] === {name} === (skip — already completed)")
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
        tp = run_dir / "test_metrics.json"
        if tp.exists():
            with open(tp, encoding="utf-8") as f:
                m = json.load(f)
            summary.append({"name": name, "return_code": ret.returncode,
                            "metrics": m, "status": status})
        else:
            summary.append({"name": name, "return_code": ret.returncode,
                            "metrics": None, "status": status})
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(f"\n[sweep] done: {n_total} configs, {n_skipped} skipped")


# Backwards-compat alias (some ad-hoc scripts may import this).
run_sweep = run_sweep_grid


# ---------------------------------------------------------------------------
# Optuna driver
# ---------------------------------------------------------------------------

def _split_train_extra(value: Optional[str]) -> list[str]:
    if not value:
        return []
    try:
        return shlex.split(value, posix=False)
    except ValueError:
        return value.split()


def run_optuna(
    out_root: Path,
    *,
    family: str,
    n_trials: int,
    max_epochs: int,
    study_name: Optional[str],
    train_extra: list[str],
    dry_run: bool,
    python_executable: Optional[str] = None,
    continue_on_error: bool = False,
) -> None:
    storage_path = out_root / "optuna_study.db"
    print(f"[hp_sweep] optuna study: {study_name or f'transformer_{family}'}")
    print(f"[hp_sweep] sqlite      : {storage_path}")
    if train_extra:
        print(f"[hp_sweep] train_extra : {train_extra}")

    study = make_study(
        family=family, storage_path=storage_path, study_name=study_name,
        max_resource=max_epochs,
    )

    existing = len(study.trials)
    if existing > 0:
        print(f"[hp_sweep] resuming: study has {existing} existing trials")

    horizon_col = horizon_column_for(family)
    print(f"[hp_sweep] optimising minimise({horizon_col})")
    print(f"[hp_sweep] {n_trials} new trials, max_epochs={max_epochs}")

    if dry_run:
        print("[hp_sweep] --dry-run: not launching trials")
        return

    def _obj(trial):
        return objective(
            trial, family=family, out_root=out_root,
            max_epochs=max_epochs, train_extra=train_extra,
            python_executable=python_executable,
        )

    study.optimize(
        _obj,
        n_trials=n_trials,
        gc_after_trial=True,
        catch=(RuntimeError,) if continue_on_error else (),
    )

    try:
        best = study.best_trial
        print(
            f"\n[hp_sweep] best trial {best.number}: "
            f"{horizon_col}={best.value:.4f} NM"
        )
        print(f"  params: {dict(best.params)}")
    except ValueError:
        print("\n[hp_sweep] no completed trials yet — best_trial unavailable")
    print(
        f"[hp_sweep] inspect with: optuna-dashboard sqlite:///"
        f"{storage_path.as_posix()}"
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Transformer HP sweep (Optuna or grid).")
    p.add_argument("--out-root", default="runs/hp_sweep")
    p.add_argument(
        "--family",
        choices=("forecast_6h", "forecast_24h", "reconstruction_24h"),
        default="forecast_24h",
    )
    p.add_argument(
        "--strategy", choices=("optuna", "grid"), default="optuna",
        help="HP exploration strategy. Optuna is the default.",
    )
    p.add_argument("--n-trials", type=int, default=30,
                   help="Optuna: number of NEW trials to run.")
    p.add_argument("--max-epochs", type=int, default=30,
                   help="Optuna: per-trial epoch budget AND Hyperband "
                        "max_resource.")
    p.add_argument("--study-name", default=None)
    p.add_argument("--resume", action="store_true",
                   help="Continue an existing study (informational — "
                        "Optuna does this implicitly).")
    p.add_argument("--train-extra", default=None,
                   help="Extra flags forwarded to train.py, as one quoted "
                        "string. Used by smoke tests.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print plan / commands only.")
    p.add_argument("--execute", action="store_true",
                   help="grid-only: actually run the legacy grid (else "
                        "print-only).")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--python", default=sys.executable)
    p.add_argument(
        "--no-family-subdir",
        action="store_true",
        help="Write outputs directly under --out-root instead of "
             "<out-root>/<family>/.",
    )
    # Grid-extra hooks (kept for backwards compat).
    p.add_argument("--epochs", type=int, default=None,
                   help="grid-only: override --epochs across all runs.")
    p.add_argument("--years", type=int, nargs="+", default=None)
    p.add_argument("--max-train-voyages", type=int, default=None)
    p.add_argument("rest", nargs=argparse.REMAINDER,
                   help="grid-only: extra flags forwarded to train.py.")
    args = p.parse_args()

    out_root = Path(args.out_root)
    if not args.no_family_subdir:
        out_root = out_root / args.family
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[hp_sweep] family   = {args.family}")
    print(f"[hp_sweep] strategy = {args.strategy}")
    print(f"[hp_sweep] out_root -> {out_root}")

    if args.strategy == "optuna":
        run_optuna(
            out_root,
            family=args.family,
            n_trials=args.n_trials,
            max_epochs=args.max_epochs,
            study_name=args.study_name,
            train_extra=_split_train_extra(args.train_extra),
            dry_run=args.dry_run,
            python_executable=args.python,
            continue_on_error=args.continue_on_error,
        )
        return

    # Legacy grid path.
    extra: list[str] = []
    if args.epochs is not None:
        extra += ["--epochs", str(args.epochs)]
    if args.years:
        extra += ["--years", *map(str, args.years)]
    if args.max_train_voyages is not None:
        extra += ["--max-train-voyages", str(args.max_train_voyages)]
    extra += [a for a in args.rest if a != "--"]
    if args.execute:
        run_sweep_grid(str(out_root), extra, dry_run=False, family=args.family)
    else:
        print_commands(str(out_root), extra, family=args.family)


# Backwards-compat aliases.
run_sweep_main = main


if __name__ == "__main__":
    main()
