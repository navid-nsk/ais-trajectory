"""CSV logging utilities for the Transformer training pipeline.

We keep two append-only CSVs per training run:

    <out>/metrics_step.csv    one row per logged training step
    <out>/metrics_epoch.csv   one row per epoch (train + val metrics)

And one CSV per sweep / ablation run:

    <out_root>/sweep_results.csv   one row per finished config

Why CSV (alongside metrics.jsonl)?
----------------------------------
JSONL is great for nested / variable schemas, but for downstream plotting
the user wants a flat, pandas-friendly view. CSV is also crash-tolerant:
we flush after every write, so a SIGKILL'd run leaves a recoverable file.

Resume semantics
----------------
`MetricsCSVLogger(path, fieldnames)` opens the file in append mode. If the
file already exists with a non-empty header that matches `fieldnames`, we
do NOT rewrite the header — the new rows are appended after the existing
ones. If the file is empty or missing, we write the header first.

If the schema on disk doesn't match the expected fieldnames (because the
user changed the code between runs), we log a warning and rotate the old
file to `<path>.bak`, then start fresh.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from threading import Lock
from typing import Iterable, Optional


def _read_header(path: Path) -> Optional[list[str]]:
    """Return the first row of the CSV at ``path`` (the header), or None
    if the file doesn't exist / is empty / unreadable."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                return row
    except OSError:
        return None
    return None


class MetricsCSVLogger:
    """Append-only CSV logger.

    Parameters
    ----------
    path : str | Path
        Destination CSV file. Parent dirs are created automatically.
    fieldnames : Iterable[str]
        Column names. Order matters; we always write columns in this order.
        Unknown keys in `log()` are silently dropped; missing keys become
        empty strings.

    Behaviour
    ---------
    * On construction, if the file is missing/empty we write `fieldnames`
      as the header. If it exists with a matching header, we append. If it
      exists with a *different* header, we move it aside (`.bak`) and start
      fresh — this prevents silently corrupting a partial sweep when the
      developer adds/removes metrics between commits.
    * `log(**kwargs)` writes one row and flushes. Thread-safe via a Lock,
      so safe for use from multiple threads in the same process (we don't
      currently do this, but it's cheap insurance).
    * `close()` closes the underlying file. The logger is also a context
      manager.
    """

    def __init__(self, path: str | os.PathLike, fieldnames: Iterable[str]):
        self.path = Path(path)
        self.fieldnames = list(fieldnames)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

        existing = _read_header(self.path)
        write_header = True
        if existing is not None:
            if existing == self.fieldnames:
                # Resume: append without re-writing the header.
                write_header = False
            else:
                # Schema mismatch — rotate and start fresh.
                bak = self.path.with_suffix(self.path.suffix + ".bak")
                # If the .bak file already exists from a previous mismatch
                # event, suffix with a counter.
                i = 1
                while bak.exists():
                    bak = self.path.with_suffix(
                        self.path.suffix + f".bak{i}"
                    )
                    i += 1
                try:
                    shutil.move(str(self.path), str(bak))
                    print(
                        f"[csv] schema mismatch at {self.path.name}; "
                        f"rotated to {bak.name} and starting fresh"
                    )
                except OSError:
                    # If rotation fails for any reason, fall back to
                    # overwrite — the data is more important than the
                    # archive.
                    pass

        self._fh = open(self.path, "a", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(
            self._fh,
            fieldnames=self.fieldnames,
            extrasaction="ignore",
        )
        if write_header:
            self._writer.writeheader()
            self._fh.flush()

    def log(self, **row) -> None:
        """Write one row. Missing fields become empty strings; unknown
        fields are ignored (per DictWriter ``extrasaction='ignore'``)."""
        with self._lock:
            # DictWriter handles missing keys gracefully when restval is
            # set; default behaviour writes "" which is what we want.
            self._writer.writerow(row)
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()

    def __enter__(self) -> "MetricsCSVLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---- canonical schemas ----------------------------------------------------

# We freeze the schema as module-level constants so train.py and the sweep
# dispatcher agree on column names. If you add a new metric, append it to
# the end of the list (DictWriter still works if older rows are missing it
# — they read as empty strings — but reordering will rotate the file).

STEP_FIELDS: list[str] = [
    "epoch",
    "step",
    "lr",
    "train_loss",
    "train_traj",
    "train_dest",
    "train_endpoint",
    "time_s",
]


def epoch_fields(horizons_min: Iterable[int]) -> list[str]:
    """Build the epoch schema, parametrised by which ADE/FDE horizons are
    being tracked. We always emit a ``val_ade_<h>min`` / ``val_fde_<h>min``
    pair per horizon."""
    base = [
        "epoch",
        "global_step",
        "epoch_time_s",
        "val_time_s",
        "lr",
        "train_loss",
        "train_traj",
        "train_dest",
        "train_endpoint",
        "val_loss",
        "val_traj_loss",
        "val_dest_loss",
        "val_endpoint_loss",
    ]
    for h in horizons_min:
        base.append(f"val_ade_{h}min")
    for h in horizons_min:
        base.append(f"val_fde_{h}min")
    base.extend(["val_dest_top1", "val_dest_top5", "n_samples"])
    return base


def test_fields(horizons_min: Iterable[int]) -> list[str]:
    """One-row test_metrics.csv schema."""
    base = [
        "test_loss",
        "test_traj_loss",
        "test_dest_loss",
        "test_endpoint_loss",
    ]
    for h in horizons_min:
        base.append(f"test_ade_{h}min")
    for h in horizons_min:
        base.append(f"test_fde_{h}min")
    base.extend([
        "test_dest_top1",
        "test_dest_top5",
        "n_samples",
        "total_train_time_min",
    ])
    return base


# ---- sweep / ablation results table ---------------------------------------

# Per-config row appended after each sweep/ablation child run finishes.
# We dump ALL baseline hyperparameters even for ablations (where most are
# implicit baseline defaults) so the resulting CSV is self-describing.
SWEEP_RESULT_FIELDS: list[str] = [
    "name",
    "status",                # "completed" | "failed" | "skipped"
    "return_code",
    "training_time_min",
    # hyperparameters
    "d_model",
    "nhead",
    "enc_layers",
    "dec_layers",
    "dim_feedforward",
    "dropout",
    "lr",
    "warmup_steps",
    "w_traj",
    "w_dest",
    "w_endpoint",
    "scheduled_sampling_p",
    "use_dest_conditioning",
    "use_static",
    "use_positional_encoding",
    "use_dt_channel",
    "precision",
    "compile",
    # final metrics (from test_metrics.json if present, else val)
    "val_loss",
    "val_ade_360min",
    "val_fde_360min",
    "test_ade_360min",
    "test_fde_360min",
    "dest_top1",
    "dest_top5",
    "out_dir",
]


def append_sweep_result(
    csv_path: str | os.PathLike, row: dict
) -> None:
    """Append a single row to ``sweep_results.csv``. The file is created
    with the canonical header on first call. Safe to call concurrently
    from one process; not safe across processes (we don't lock the file)."""
    logger = MetricsCSVLogger(csv_path, SWEEP_RESULT_FIELDS)
    try:
        logger.log(**row)
    finally:
        logger.close()


# ---- sweep state (resume support) -----------------------------------------

class SweepState:
    """Tiny JSON-backed record of which sweep configs have already finished.

    Stored at ``<out_root>/sweep_state.json``. Format::

        {
          "completed": ["baseline", "dmodel_128", ...],
          "failed":    ["lr_5e-4"],
          "started":   ["dropout_0.3"]   # last started; may be partial
        }

    ``completed`` is the source of truth for the resume decision: re-running
    the dispatcher skips any name in this set. ``failed`` is purely
    informational for the user; the dispatcher does NOT auto-skip failed
    runs (so the user can fix the issue and re-run without manually
    editing the state file).
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.completed: set[str] = set()
        self.failed: set[str] = set()
        self.started: Optional[str] = None
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.completed = set(data.get("completed", []) or [])
                self.failed = set(data.get("failed", []) or [])
                self.started = data.get("started")
            except (OSError, json.JSONDecodeError):
                # Corrupt state file — leave the in-memory sets empty and
                # the next save() will overwrite it cleanly.
                pass

    def mark_started(self, name: str) -> None:
        self.started = name
        self.save()

    def mark_completed(self, name: str) -> None:
        self.completed.add(name)
        self.failed.discard(name)
        if self.started == name:
            self.started = None
        self.save()

    def mark_failed(self, name: str) -> None:
        self.failed.add(name)
        if self.started == name:
            self.started = None
        self.save()

    def is_completed(self, name: str) -> bool:
        return name in self.completed

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Sort for deterministic disk content (nicer diffs).
        data = {
            "completed": sorted(self.completed),
            "failed": sorted(self.failed),
            "started": self.started,
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.path)
