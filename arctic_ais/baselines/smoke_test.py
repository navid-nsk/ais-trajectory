"""Self-contained smoke tests for the three classical baselines.

Runs ``predict(...)`` on a synthetic 12-step encoder window (straight
line northward) + a 72-step decoder request, and asserts the output
shape and finiteness.

Run:
    python -m arctic_ais.baselines.smoke_test
"""
from __future__ import annotations

import sys
import traceback

import numpy as np

from arctic_ais.baselines import VoyageData, list_baselines, make_baseline


def _synthetic_inputs() -> dict:
    """A ship sailing due north from (75 N, 30 E) at 10 knots.

    Encoder = 12 points spaced 5 min apart  (1-hour window).
    Decoder = 72 points spaced 5 min apart  (6-hour horizon).

    Speeds/heading are constants so the dataset's km frame is exact:
    y_km grows by ``speed_kn * 1.852/60 * 5`` per step; x_km stays at 0.
    """
    enc_len = 12
    dec_len = 72
    step_min = 5.0
    speed_kn = 10.0
    cog_deg = 0.0     # due north
    km_per_step = speed_kn * (1.852 / 60.0) * step_min

    # Encoder: t = 0, 5, 10, ..., 55
    encoder_ts = np.arange(enc_len, dtype=np.float64) * step_min
    decoder_ts = (np.arange(dec_len, dtype=np.float64) + enc_len) * step_min

    enc_y = np.arange(enc_len, dtype=np.float64) * km_per_step
    enc_x = np.zeros(enc_len, dtype=np.float64)
    enc_sog = np.full(enc_len, speed_kn, dtype=np.float64)
    enc_cog = np.full(enc_len, cog_deg, dtype=np.float64)
    encoder_input = np.stack([enc_y, enc_x, enc_sog, enc_cog], axis=-1)

    # Decoder truth (for fit-time variance estimation in the bridge):
    dec_y = (np.arange(dec_len, dtype=np.float64) + enc_len) * km_per_step
    dec_x = np.zeros(dec_len, dtype=np.float64)
    decoder_target = np.stack([dec_y, dec_x], axis=-1)

    start_lat = 75.0
    start_lon = 30.0
    return {
        "encoder_input": encoder_input,
        "encoder_ts": encoder_ts,
        "decoder_ts": decoder_ts,
        "decoder_target": decoder_target,
        "start_lat": start_lat,
        "start_lon": start_lon,
        "enc_len": enc_len,
        "dec_len": dec_len,
    }


def _run_one(name: str, inp: dict) -> tuple[bool, str]:
    """Returns (passed, message)."""
    try:
        baseline = make_baseline(name)

        # Tiny synthetic training set: one voyage echoing the smoke input.
        train_v = [VoyageData(
            encoder_input=inp["encoder_input"],
            encoder_ts=inp["encoder_ts"],
            decoder_target=inp["decoder_target"],
            decoder_ts=inp["decoder_ts"],
            start_lat=inp["start_lat"],
            start_lon=inp["start_lon"],
            end_lat=inp["start_lat"] + 1.0,    # 111 km north of start
            end_lon=inp["start_lon"],
        )]

        baseline.fit(train_v)

        pred = baseline.predict(
            inp["encoder_input"],
            inp["encoder_ts"],
            inp["decoder_ts"],
            inp["start_lat"],
            inp["start_lon"],
        )

        if not isinstance(pred, np.ndarray):
            return False, f"{name}: predict() returned {type(pred).__name__}, not ndarray"
        if pred.shape != (inp["dec_len"], 2):
            return False, (
                f"{name}: predict() returned shape {pred.shape}, "
                f"expected ({inp['dec_len']}, 2)"
            )
        if not np.all(np.isfinite(pred)):
            n_nan = int(np.sum(~np.isfinite(pred)))
            return False, f"{name}: predict() returned {n_nan} non-finite value(s)"
        # Sanity: predicted lats should mostly be > start_lat (we sailed N).
        # We don't require monotonic; least-cost-path could detour.
        mean_lat = float(np.mean(pred[:, 0]))
        if mean_lat < inp["start_lat"] - 0.5:
            return False, (
                f"{name}: mean predicted lat {mean_lat:.3f} is far south of "
                f"start {inp['start_lat']:.3f} — likely a sign error"
            )

        return True, (
            f"{name}: PASS  shape={pred.shape}  "
            f"lat[0,-1]=({pred[0,0]:.3f}, {pred[-1,0]:.3f})  "
            f"lon[0,-1]=({pred[0,1]:.3f}, {pred[-1,1]:.3f})"
        )
    except Exception as e:
        tb = traceback.format_exc()
        return False, f"{name}: EXCEPTION {type(e).__name__}: {e}\n{tb}"


def main() -> int:
    inp = _synthetic_inputs()
    names = list_baselines()
    print(f"Registered baselines: {names}")
    print()

    results: list[tuple[str, bool, str]] = []
    for name in names:
        ok, msg = _run_one(name, inp)
        results.append((name, ok, msg))
        print(msg)
        print()

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_total = len(results)
    print(f"Smoke test: {n_pass}/{n_total} baselines passed.")
    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
