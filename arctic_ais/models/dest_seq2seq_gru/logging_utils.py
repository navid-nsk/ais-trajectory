"""CSV logging utilities for the destination-guided BiGRU runs.

Two append-only CSV files are written per training run:

    metrics_step.csv     one row every N optimizer steps with running
                         training-loss components, current LR and a
                         wall-clock timestamp. Useful for plotting loss
                         curves at sub-epoch resolution.

    metrics_epoch.csv    one row per finished epoch with full train and
                         val numbers (loss, ADE/FDE per horizon,
                         destination top-1 / top-5, epoch wall time).

Optionally a single-row ``test_metrics.csv`` is written at the end of a
clean run, mirroring ``test_metrics.json`` in tabular form.

For sweep / ablation dispatchers we expose ``SweepResultsCSV`` which
appends one summary row per finished config to a shared CSV (used as the
final visualization-ready table).

Design choices
--------------
* **Append-only.** If the file already exists when the logger is built,
  we keep it and skip rewriting the header. Resuming a partially-finished
  run therefore just continues appending without losing the earlier rows.
* **flush() on every write.** Cheap (a few KB/s at most) and ensures that
  a crash does not lose the last in-flight row.
* **No third-party deps.** Pure ``csv`` module — keeps the runner image
  small and avoids version churn.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Any, Iterable, Optional


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _csv_writer(path: Path, fieldnames: list[str]) -> tuple[Any, Any]:
    """Open ``path`` for append, return (file_handle, DictWriter).

    If the file is new (or empty), write the header. Otherwise just open
    in append mode without touching the existing content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    fh = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
    if new_file:
        writer.writeheader()
        fh.flush()
    return fh, writer


# ---------------------------------------------------------------------------
# per-run metrics logger
# ---------------------------------------------------------------------------

class MetricsCSVLogger:
    """Append-only CSV logger for per-step + per-epoch metrics.

    Two files written:
        <out>/metrics_step.csv     step, epoch, train_loss, train_traj,
                                   train_dest, train_tal, lr, time
        <out>/metrics_epoch.csv    epoch, train_loss, val_loss,
                                   val_ade_15m, val_ade_60m, val_ade_180m,
                                   val_ade_360m, val_fde_15m, val_fde_60m,
                                   val_fde_180m, val_fde_360m,
                                   val_dest_top1, val_dest_top5,
                                   lr, epoch_time

    Crash-safe: appends with flush per write so partial runs are
    recoverable. Resumable: if a file exists, appends instead of
    overwriting. Header written only once.
    """

    STEP_FIELDS: list[str] = [
        "step", "epoch", "train_loss", "train_traj",
        "train_dest", "train_tal", "lr", "time",
    ]
    # NOTE: 720m / 1440m columns are written too so the 24h-horizon
    # families (forecast_24h, reconstruction_24h) record their ADE/FDE
    # in the CSV. The 6h-only runs simply leave those columns NaN
    # (HORIZONS_MIN in train.py guards against indexing past the window).
    EPOCH_FIELDS: list[str] = [
        "epoch", "train_loss", "train_traj", "train_dest", "train_tal",
        "val_loss", "val_traj", "val_dest", "val_tal",
        "val_ade_15m", "val_ade_60m", "val_ade_180m", "val_ade_360m",
        "val_ade_720m", "val_ade_1440m",
        "val_fde_15m", "val_fde_60m", "val_fde_180m", "val_fde_360m",
        "val_fde_720m", "val_fde_1440m",
        "val_dest_top1", "val_dest_top5",
        "lr", "epoch_time",
    ]
    TEST_FIELDS: list[str] = [
        "test_loss", "test_traj", "test_dest", "test_tal",
        "test_ade_15m", "test_ade_60m", "test_ade_180m", "test_ade_360m",
        "test_ade_720m", "test_ade_1440m",
        "test_fde_15m", "test_fde_60m", "test_fde_180m", "test_fde_360m",
        "test_fde_720m", "test_fde_1440m",
        "test_dest_top1", "test_dest_top5",
        "n_samples",
    ]

    def __init__(self, out_dir: str | os.PathLike) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._step_path = self.out_dir / "metrics_step.csv"
        self._epoch_path = self.out_dir / "metrics_epoch.csv"
        self._step_fh, self._step_writer = _csv_writer(self._step_path, self.STEP_FIELDS)
        self._epoch_fh, self._epoch_writer = _csv_writer(self._epoch_path, self.EPOCH_FIELDS)

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------

    def log_step(
        self,
        *,
        step: int,
        epoch: int,
        train_loss: float,
        train_traj: float,
        train_dest: float,
        train_tal: float,
        lr: float,
    ) -> None:
        self._step_writer.writerow({
            "step": step,
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "train_traj": f"{train_traj:.6f}",
            "train_dest": f"{train_dest:.6f}",
            "train_tal": f"{train_tal:.6f}",
            "lr": f"{lr:.6e}",
            "time": f"{time.time():.3f}",
        })
        self._step_fh.flush()

    def log_epoch(
        self,
        *,
        epoch: int,
        train_avg: dict[str, float],
        val_metrics: Any,        # EpochMetrics from train.py — duck-typed
        lr: float,
        epoch_time: float,
    ) -> None:
        # val_metrics has .loss_total / .ade_by_horizon dict / .dest_top1 etc.
        ade = val_metrics.ade_by_horizon
        fde = val_metrics.fde_by_horizon
        row = {
            "epoch": epoch,
            "train_loss": f"{train_avg.get('total', float('nan')):.6f}",
            "train_traj": f"{train_avg.get('traj', float('nan')):.6f}",
            "train_dest": f"{train_avg.get('dest', float('nan')):.6f}",
            "train_tal": f"{train_avg.get('tal', float('nan')):.6f}",
            "val_loss": f"{val_metrics.loss_total:.6f}",
            "val_traj": f"{val_metrics.loss_traj:.6f}",
            "val_dest": f"{val_metrics.loss_dest:.6f}",
            "val_tal": f"{val_metrics.loss_tal:.6f}",
            "val_ade_15m": f"{ade.get('15min', float('nan')):.4f}",
            "val_ade_60m": f"{ade.get('1h', float('nan')):.4f}",
            "val_ade_180m": f"{ade.get('3h', float('nan')):.4f}",
            "val_ade_360m": f"{ade.get('6h', float('nan')):.4f}",
            "val_ade_720m": f"{ade.get('12h', float('nan')):.4f}",
            "val_ade_1440m": f"{ade.get('24h', float('nan')):.4f}",
            "val_fde_15m": f"{fde.get('15min', float('nan')):.4f}",
            "val_fde_60m": f"{fde.get('1h', float('nan')):.4f}",
            "val_fde_180m": f"{fde.get('3h', float('nan')):.4f}",
            "val_fde_360m": f"{fde.get('6h', float('nan')):.4f}",
            "val_fde_720m": f"{fde.get('12h', float('nan')):.4f}",
            "val_fde_1440m": f"{fde.get('24h', float('nan')):.4f}",
            "val_dest_top1": f"{val_metrics.dest_top1:.4f}",
            "val_dest_top5": f"{val_metrics.dest_top5:.4f}",
            "lr": f"{lr:.6e}",
            "epoch_time": f"{epoch_time:.2f}",
        }
        self._epoch_writer.writerow(row)
        self._epoch_fh.flush()

    def log_test(self, test_metrics: Any) -> None:
        """Write a single-row ``test_metrics.csv`` with the final test eval."""
        path = self.out_dir / "test_metrics.csv"
        fh, writer = _csv_writer(path, self.TEST_FIELDS)
        try:
            ade = test_metrics.ade_by_horizon
            fde = test_metrics.fde_by_horizon
            writer.writerow({
                "test_loss": f"{test_metrics.loss_total:.6f}",
                "test_traj": f"{test_metrics.loss_traj:.6f}",
                "test_dest": f"{test_metrics.loss_dest:.6f}",
                "test_tal": f"{test_metrics.loss_tal:.6f}",
                "test_ade_15m": f"{ade.get('15min', float('nan')):.4f}",
                "test_ade_60m": f"{ade.get('1h', float('nan')):.4f}",
                "test_ade_180m": f"{ade.get('3h', float('nan')):.4f}",
                "test_ade_360m": f"{ade.get('6h', float('nan')):.4f}",
                "test_ade_720m": f"{ade.get('12h', float('nan')):.4f}",
                "test_ade_1440m": f"{ade.get('24h', float('nan')):.4f}",
                "test_fde_15m": f"{fde.get('15min', float('nan')):.4f}",
                "test_fde_60m": f"{fde.get('1h', float('nan')):.4f}",
                "test_fde_180m": f"{fde.get('3h', float('nan')):.4f}",
                "test_fde_360m": f"{fde.get('6h', float('nan')):.4f}",
                "test_fde_720m": f"{fde.get('12h', float('nan')):.4f}",
                "test_fde_1440m": f"{fde.get('24h', float('nan')):.4f}",
                "test_dest_top1": f"{test_metrics.dest_top1:.4f}",
                "test_dest_top5": f"{test_metrics.dest_top5:.4f}",
                "n_samples": int(test_metrics.n_samples),
            })
            fh.flush()
        finally:
            fh.close()

    def close(self) -> None:
        try:
            self._step_fh.close()
        except Exception:
            pass
        try:
            self._epoch_fh.close()
        except Exception:
            pass

    def __enter__(self) -> "MetricsCSVLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# sweep / ablation aggregator
# ---------------------------------------------------------------------------

class SweepResultsCSV:
    """Append-only CSV holding one row per finished sweep/ablation config.

    Schema (kept wide so we can store hyperparameters AND final metrics):

        config_name, status, training_time_min,
        val_ade_15m, val_ade_60m, val_ade_180m, val_ade_360m,
        val_fde_15m, val_fde_60m, val_fde_180m, val_fde_360m,
        val_dest_top1, val_dest_top5,
        test_ade_360m, test_fde_360m, test_dest_top1, test_dest_top5,
        <hyperparameters as extra columns>

    Hyperparameter columns are stored as strings; we ``extrasaction='ignore'``
    so passing more fields than the header has is fine. The first call's
    fieldnames define the header — subsequent rows that introduce *new*
    keys will silently drop them, which is exactly what we want because
    every config in a sweep should share the same key set.
    """

    DEFAULT_FIELDS: list[str] = [
        "config_name", "status", "training_time_min",
        "val_loss",
        "val_ade_15m", "val_ade_60m", "val_ade_180m", "val_ade_360m",
        "val_ade_720m", "val_ade_1440m",
        "val_fde_15m", "val_fde_60m", "val_fde_180m", "val_fde_360m",
        "val_fde_720m", "val_fde_1440m",
        "val_dest_top1", "val_dest_top5",
        "test_loss",
        "test_ade_15m", "test_ade_60m", "test_ade_180m", "test_ade_360m",
        "test_ade_720m", "test_ade_1440m",
        "test_fde_15m", "test_fde_60m", "test_fde_180m", "test_fde_360m",
        "test_fde_720m", "test_fde_1440m",
        "test_dest_top1", "test_dest_top5",
    ]

    def __init__(
        self,
        path: str | os.PathLike,
        *,
        hyperparameter_keys: Optional[Iterable[str]] = None,
    ) -> None:
        self.path = Path(path)
        fields = list(self.DEFAULT_FIELDS)
        if hyperparameter_keys is not None:
            for k in hyperparameter_keys:
                if k not in fields:
                    fields.append(k)
        self._fields = fields
        self._fh, self._writer = _csv_writer(self.path, fields)

    def append(
        self,
        *,
        config_name: str,
        status: str,
        training_time_min: float,
        val_metrics: Any = None,
        test_metrics: Any = None,
        hyperparameters: Optional[dict[str, Any]] = None,
    ) -> None:
        row: dict[str, Any] = {
            "config_name": config_name,
            "status": status,
            "training_time_min": f"{training_time_min:.2f}",
        }
        if val_metrics is not None:
            ade = getattr(val_metrics, "ade_by_horizon", {}) or {}
            fde = getattr(val_metrics, "fde_by_horizon", {}) or {}
            row.update({
                "val_loss": f"{getattr(val_metrics, 'loss_total', float('nan')):.4f}",
                "val_ade_15m": f"{ade.get('15min', float('nan')):.4f}",
                "val_ade_60m": f"{ade.get('1h', float('nan')):.4f}",
                "val_ade_180m": f"{ade.get('3h', float('nan')):.4f}",
                "val_ade_360m": f"{ade.get('6h', float('nan')):.4f}",
                "val_ade_720m": f"{ade.get('12h', float('nan')):.4f}",
                "val_ade_1440m": f"{ade.get('24h', float('nan')):.4f}",
                "val_fde_15m": f"{fde.get('15min', float('nan')):.4f}",
                "val_fde_60m": f"{fde.get('1h', float('nan')):.4f}",
                "val_fde_180m": f"{fde.get('3h', float('nan')):.4f}",
                "val_fde_360m": f"{fde.get('6h', float('nan')):.4f}",
                "val_fde_720m": f"{fde.get('12h', float('nan')):.4f}",
                "val_fde_1440m": f"{fde.get('24h', float('nan')):.4f}",
                "val_dest_top1": f"{getattr(val_metrics, 'dest_top1', float('nan')):.4f}",
                "val_dest_top5": f"{getattr(val_metrics, 'dest_top5', float('nan')):.4f}",
            })
        if test_metrics is not None:
            ade = getattr(test_metrics, "ade_by_horizon", {}) or {}
            fde = getattr(test_metrics, "fde_by_horizon", {}) or {}
            row.update({
                "test_loss": f"{getattr(test_metrics, 'loss_total', float('nan')):.4f}",
                "test_ade_15m": f"{ade.get('15min', float('nan')):.4f}",
                "test_ade_60m": f"{ade.get('1h', float('nan')):.4f}",
                "test_ade_180m": f"{ade.get('3h', float('nan')):.4f}",
                "test_ade_360m": f"{ade.get('6h', float('nan')):.4f}",
                "test_ade_720m": f"{ade.get('12h', float('nan')):.4f}",
                "test_ade_1440m": f"{ade.get('24h', float('nan')):.4f}",
                "test_fde_15m": f"{fde.get('15min', float('nan')):.4f}",
                "test_fde_60m": f"{fde.get('1h', float('nan')):.4f}",
                "test_fde_180m": f"{fde.get('3h', float('nan')):.4f}",
                "test_fde_360m": f"{fde.get('6h', float('nan')):.4f}",
                "test_fde_720m": f"{fde.get('12h', float('nan')):.4f}",
                "test_fde_1440m": f"{fde.get('24h', float('nan')):.4f}",
                "test_dest_top1": f"{getattr(test_metrics, 'dest_top1', float('nan')):.4f}",
                "test_dest_top5": f"{getattr(test_metrics, 'dest_top5', float('nan')):.4f}",
            })
        if hyperparameters:
            for k, v in hyperparameters.items():
                row[k] = v
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self) -> "SweepResultsCSV":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# parsing finished run metrics (used by dispatch scripts)
# ---------------------------------------------------------------------------

class _MetricsLike:
    """Minimal duck-typed stand-in for EpochMetrics so SweepResultsCSV can read
    its attributes uniformly whether the source is a fresh run object or a
    parsed JSON dict from a completed run directory."""

    __slots__ = (
        "loss_total", "loss_traj", "loss_dest", "loss_tal",
        "ade_by_horizon", "fde_by_horizon",
        "dest_top1", "dest_top5", "n_samples",
    )

    def __init__(self, **kw: Any) -> None:
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


def parse_run_metrics(run_dir: str | os.PathLike) -> dict[str, Any]:
    """Inspect a finished run directory and return:

        { 'val': <_MetricsLike or None>,
          'test': <_MetricsLike or None>,
          'epoch_time_total_s': float (sum of epoch_time),
          'last_epoch': int (or -1) }

    Prefers ``metrics_epoch.csv`` (the new CSV log) and ``test_metrics.csv``
    if present; falls back to ``metrics.jsonl`` + ``test_metrics.json`` for
    backwards compatibility with older runs.
    """
    import json
    rd = Path(run_dir)
    out: dict[str, Any] = {
        "val": None, "test": None,
        "epoch_time_total_s": 0.0, "last_epoch": -1,
    }

    # ---- val (last epoch row) ----------------------------------------
    epoch_csv = rd / "metrics_epoch.csv"
    if epoch_csv.exists():
        rows = list(csv.DictReader(epoch_csv.open()))
        if rows:
            last = rows[-1]
            out["val"] = _MetricsLike(
                loss_total=_safe_float(last.get("val_loss")),
                loss_traj=_safe_float(last.get("val_traj")),
                loss_dest=_safe_float(last.get("val_dest")),
                loss_tal=_safe_float(last.get("val_tal")),
                ade_by_horizon={
                    "15min": _safe_float(last.get("val_ade_15m")),
                    "1h": _safe_float(last.get("val_ade_60m")),
                    "3h": _safe_float(last.get("val_ade_180m")),
                    "6h": _safe_float(last.get("val_ade_360m")),
                    "12h": _safe_float(last.get("val_ade_720m")),
                    "24h": _safe_float(last.get("val_ade_1440m")),
                },
                fde_by_horizon={
                    "15min": _safe_float(last.get("val_fde_15m")),
                    "1h": _safe_float(last.get("val_fde_60m")),
                    "3h": _safe_float(last.get("val_fde_180m")),
                    "6h": _safe_float(last.get("val_fde_360m")),
                    "12h": _safe_float(last.get("val_fde_720m")),
                    "24h": _safe_float(last.get("val_fde_1440m")),
                },
                dest_top1=_safe_float(last.get("val_dest_top1")),
                dest_top5=_safe_float(last.get("val_dest_top5")),
                n_samples=None,
            )
            out["epoch_time_total_s"] = sum(
                _safe_float(r.get("epoch_time")) or 0.0 for r in rows
            )
            out["last_epoch"] = int(_safe_float(last.get("epoch")) or -1)
    else:
        jl = rd / "metrics.jsonl"
        if jl.exists():
            last = None
            for line in jl.read_text().splitlines():
                if line.strip():
                    last = line
            if last is not None:
                obj = json.loads(last)
                val = obj.get("val") or {}
                out["val"] = _MetricsLike(
                    loss_total=val.get("loss_total"),
                    loss_traj=val.get("loss_traj"),
                    loss_dest=val.get("loss_dest"),
                    loss_tal=val.get("loss_tal"),
                    ade_by_horizon=val.get("ade_by_horizon") or {},
                    fde_by_horizon=val.get("fde_by_horizon") or {},
                    dest_top1=val.get("dest_top1"),
                    dest_top5=val.get("dest_top5"),
                    n_samples=val.get("n_samples"),
                )
                out["last_epoch"] = int(obj.get("epoch", -1))

    # ---- test --------------------------------------------------------
    test_csv = rd / "test_metrics.csv"
    if test_csv.exists():
        rows = list(csv.DictReader(test_csv.open()))
        if rows:
            r = rows[0]
            out["test"] = _MetricsLike(
                loss_total=_safe_float(r.get("test_loss")),
                loss_traj=_safe_float(r.get("test_traj")),
                loss_dest=_safe_float(r.get("test_dest")),
                loss_tal=_safe_float(r.get("test_tal")),
                ade_by_horizon={
                    "15min": _safe_float(r.get("test_ade_15m")),
                    "1h": _safe_float(r.get("test_ade_60m")),
                    "3h": _safe_float(r.get("test_ade_180m")),
                    "6h": _safe_float(r.get("test_ade_360m")),
                    "12h": _safe_float(r.get("test_ade_720m")),
                    "24h": _safe_float(r.get("test_ade_1440m")),
                },
                fde_by_horizon={
                    "15min": _safe_float(r.get("test_fde_15m")),
                    "1h": _safe_float(r.get("test_fde_60m")),
                    "3h": _safe_float(r.get("test_fde_180m")),
                    "6h": _safe_float(r.get("test_fde_360m")),
                    "12h": _safe_float(r.get("test_fde_720m")),
                    "24h": _safe_float(r.get("test_fde_1440m")),
                },
                dest_top1=_safe_float(r.get("test_dest_top1")),
                dest_top5=_safe_float(r.get("test_dest_top5")),
                n_samples=int(_safe_float(r.get("n_samples")) or 0),
            )
    else:
        tj = rd / "test_metrics.json"
        if tj.exists():
            obj = json.loads(tj.read_text())
            out["test"] = _MetricsLike(
                loss_total=obj.get("loss_total"),
                loss_traj=obj.get("loss_traj"),
                loss_dest=obj.get("loss_dest"),
                loss_tal=obj.get("loss_tal"),
                ade_by_horizon=obj.get("ade_by_horizon") or {},
                fde_by_horizon=obj.get("fde_by_horizon") or {},
                dest_top1=obj.get("dest_top1"),
                dest_top5=obj.get("dest_top5"),
                n_samples=obj.get("n_samples"),
            )
    return out


def _safe_float(x: Any) -> float:
    if x is None:
        return float("nan")
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")
