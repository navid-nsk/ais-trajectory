"""Constant-turn-rate (CTR) Kalman filter trajectory baseline.

Algorithmic intuition
---------------------
A ship in open water tracks closely to a constant-velocity constant-
turn-rate model over short horizons (minutes-to-hours). We model the
state as

    s = [y_km, x_km, v_kn, theta_rad, omega_rad_per_min]^T

with nonlinear transition

    y'      = y    + (v / k_v) * sin(theta + omega * dt / 2) * dt
    x'      = x    + (v / k_v) * cos(theta + omega * dt / 2) * dt
    v'      = v
    theta'  = theta + omega * dt
    omega'  = omega

where ``k_v`` converts knots -> km/min (1 knot = 1.852 km/h = 1.852/60
km/min). Heading uses the AIS / nautical convention: theta = 0 means
north, theta = pi/2 means east. That matches the (y_km, x_km) frame the
dataset produces (y is north, x is east), so

    dy = v * dt * cos(theta)        # north component  (cos of theta-from-N)
    dx = v * dt * sin(theta)        # east component

Wait — the convention check: if theta is bearing-from-North, then the
north-axis component is cos(theta) and the east-axis component is
sin(theta). We use that form below.

We run the standard EKF: predict with the nonlinear ``f`` and Jacobian
``F``, update with linear measurement ``H = [I_2  0]`` (we observe
y and x only — sog/cog from AIS could be folded in too, but in our
encoder/decoder evaluation only position truth is available beyond the
encoder window).

Fit:
    The encoder window's position-residuals (truth - prediction with
    omega=0, constant heading) give us a per-axis variance for the
    process noise Q. The encoder's reported sog/cog jitter gives the
    measurement noise R. We pick conservative defaults if a voyage is
    too short to estimate.

Predict:
    1. Initialise the filter from the encoder window: x[0] is the first
       point, then "ingest" each encoder point (predict + update).
    2. From the last encoder time, roll the prediction forward to each
       requested decoder timestamp (predict-only; no updates).
    3. Convert (y_km, x_km) back to (lat, lon) via ``km_to_latlon`` and
       return the [dec_len, 2] array.

References
----------
* Bar-Shalom, Li & Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, ch. 11 (CTRV / CTRA models).
* Common formulation in the maritime tracking literature (e.g. Perera,
  Oliveira, Guedes Soares 2012; Mazzarella et al. 2015).
"""
from __future__ import annotations

import math

import numpy as np

from arctic_ais.baselines import (
    VoyageData,
    km_to_latlon,
    register_baseline,
)


# Conversion: 1 knot -> km per minute.
_KN_TO_KMPMIN = 1.852 / 60.0


def _wrap_pi(a: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) into (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def _f(state: np.ndarray, dt: float) -> np.ndarray:
    """Nonlinear CTRV transition. ``state`` is [5,]; ``dt`` minutes."""
    y, x, v, th, om = state
    v_kmpmin = v * _KN_TO_KMPMIN
    # Midpoint heading (more accurate for non-zero omega):
    th_mid = th + 0.5 * om * dt
    new_y = y + v_kmpmin * np.cos(th_mid) * dt
    new_x = x + v_kmpmin * np.sin(th_mid) * dt
    new_v = v
    new_th = _wrap_pi(th + om * dt)
    new_om = om
    return np.array([new_y, new_x, new_v, new_th, new_om], dtype=np.float64)


def _F(state: np.ndarray, dt: float) -> np.ndarray:
    """Jacobian of ``_f`` w.r.t. state. Returns 5x5 float64."""
    _, _, v, th, om = state
    v_kmpmin = v * _KN_TO_KMPMIN
    th_mid = th + 0.5 * om * dt

    F = np.eye(5, dtype=np.float64)
    # d new_y / d v
    F[0, 2] = _KN_TO_KMPMIN * np.cos(th_mid) * dt
    # d new_y / d th
    F[0, 3] = -v_kmpmin * np.sin(th_mid) * dt
    # d new_y / d om  (chain through th_mid)
    F[0, 4] = -v_kmpmin * np.sin(th_mid) * (0.5 * dt * dt)
    # d new_x / d v
    F[1, 2] = _KN_TO_KMPMIN * np.sin(th_mid) * dt
    # d new_x / d th
    F[1, 3] = v_kmpmin * np.cos(th_mid) * dt
    # d new_x / d om
    F[1, 4] = v_kmpmin * np.cos(th_mid) * (0.5 * dt * dt)
    # d new_th / d om
    F[3, 4] = dt
    return F


# Measurement: we observe (y_km, x_km). H is the 2x5 selector.
_H = np.zeros((2, 5), dtype=np.float64)
_H[0, 0] = 1.0
_H[1, 1] = 1.0


@register_baseline
class KalmanBaseline:
    """Constant-turn-rate EKF in the per-voyage local km frame.

    Parameters
    ----------
    process_pos_var : float
        Initial guess for process-noise variance on (y, x) per minute
        (km^2 / min). Overridden by ``fit()`` when called.
    measurement_var : float
        Initial guess for position measurement noise variance (km^2).
    angular_process_var : float
        Process-noise variance on heading and turn-rate per minute. Hard
        to estimate without enough samples; we use a conservative default.
    """
    name: str = "kalman"

    def __init__(
        self,
        process_pos_var: float = 1.0,        # km^2 / min
        measurement_var: float = 0.04,       # ~ 200 m std
        angular_process_var: float = 1e-3,   # rad^2 / min
    ) -> None:
        self.process_pos_var = float(process_pos_var)
        self.measurement_var = float(measurement_var)
        self.angular_process_var = float(angular_process_var)
        self._fitted = False

    # ---- fitting ---------------------------------------------------------

    def fit(self, train_voyages: list[VoyageData]) -> None:
        """Estimate Q (process noise) and R (measurement noise) from
        encoder windows in the training set.

        We compute the per-step residual between each observed (y, x)
        and the constant-velocity prediction from the previous step.
        The empirical variance of these residuals (per minute) becomes
        ``process_pos_var``; ``measurement_var`` is set to a small
        fraction of that (assuming most of the residual is dynamics,
        not sensor jitter).
        """
        if not train_voyages:
            self._fitted = True
            return

        pos_sq_per_min: list[float] = []
        for vd in train_voyages:
            enc = vd.encoder_input
            ts = vd.encoder_ts
            if enc is None or enc.shape[0] < 3:
                continue
            y = np.asarray(enc[:, 0], dtype=np.float64)
            x = np.asarray(enc[:, 1], dtype=np.float64)
            t = np.asarray(ts, dtype=np.float64)
            # Constant-velocity 1-step predictions from the previous two
            # points, compared to the actual next point.
            dt12 = t[1:-1] - t[:-2]
            dt23 = t[2:] - t[1:-1]
            vy = (y[1:-1] - y[:-2]) / np.where(dt12 > 0, dt12, 1.0)
            vx = (x[1:-1] - x[:-2]) / np.where(dt12 > 0, dt12, 1.0)
            pred_y = y[1:-1] + vy * dt23
            pred_x = x[1:-1] + vx * dt23
            res_y = y[2:] - pred_y
            res_x = x[2:] - pred_x
            # Per-minute variance: residual^2 / dt
            valid = (dt23 > 0) & (dt12 > 0)
            if valid.any():
                pos_sq = (res_y[valid] ** 2 + res_x[valid] ** 2) / (
                    2.0 * dt23[valid]
                )
                pos_sq_per_min.extend(pos_sq.tolist())

        if pos_sq_per_min:
            est = float(np.median(pos_sq_per_min))
            # Guard against pathological zeros and absurd outliers.
            self.process_pos_var = max(min(est, 100.0), 1e-3)
            # R: about 1/10 of Q. Position measurements from AIS are good.
            self.measurement_var = max(self.process_pos_var / 10.0, 1e-4)
        self._fitted = True

    # ---- prediction ------------------------------------------------------

    def predict(
        self,
        encoder_input: np.ndarray,
        encoder_ts: np.ndarray,
        decoder_ts: np.ndarray,
        start_lat: float,
        start_lon: float,
    ) -> np.ndarray:
        enc = np.asarray(encoder_input, dtype=np.float64)
        if enc.ndim != 2 or enc.shape[1] < 4:
            raise ValueError(
                f"encoder_input must be [enc_len, >=4]; got {enc.shape}"
            )
        ts_enc = np.asarray(encoder_ts, dtype=np.float64).reshape(-1)
        ts_dec = np.asarray(decoder_ts, dtype=np.float64).reshape(-1)
        if ts_enc.shape[0] != enc.shape[0]:
            raise ValueError("encoder_ts length must match encoder_input")

        # Initial state from the first encoder point.
        # cog (degrees, 0 = north, clockwise) -> theta (rad, same convention).
        cog0_deg = float(enc[0, 3]) if np.isfinite(enc[0, 3]) else 0.0
        sog0 = float(enc[0, 2]) if np.isfinite(enc[0, 2]) else 1.0
        theta0 = math.radians(cog0_deg)
        # omega: estimate from cog rate-of-change across the encoder window
        if enc.shape[0] >= 2:
            cogs = np.radians(enc[:, 3].astype(np.float64))
            dcogs = _wrap_pi(np.diff(cogs))
            dts = np.diff(ts_enc)
            valid = dts > 0
            if valid.any():
                omega0 = float(np.median(dcogs[valid] / dts[valid]))
                omega0 = max(min(omega0, math.radians(30) / 5.0), -math.radians(30) / 5.0)
            else:
                omega0 = 0.0
        else:
            omega0 = 0.0

        state = np.array(
            [float(enc[0, 0]), float(enc[0, 1]), sog0, theta0, omega0],
            dtype=np.float64,
        )
        # Initial covariance: small on position (we trust the first AIS
        # ping), larger on velocity and angular states.
        P = np.diag([0.1, 0.1, 4.0, 0.5, 0.05]).astype(np.float64)
        R = np.diag([self.measurement_var, self.measurement_var]).astype(np.float64)

        # Build a Q template (additive, scaled by dt) — we expand at each step.
        q_pos = self.process_pos_var
        q_v = max(self.process_pos_var * 0.1, 1e-3)
        q_th = self.angular_process_var
        q_om = self.angular_process_var * 0.1
        q_diag_per_min = np.array([q_pos, q_pos, q_v, q_th, q_om])

        # ---- ingest the rest of the encoder window ----
        for i in range(1, enc.shape[0]):
            dt = max(float(ts_enc[i] - ts_enc[i - 1]), 1e-6)
            # Predict
            F = _F(state, dt)
            state = _f(state, dt)
            P = F @ P @ F.T + np.diag(q_diag_per_min * dt)
            # Measurement update (only y, x observed)
            z = np.array([float(enc[i, 0]), float(enc[i, 1])])
            if not np.all(np.isfinite(z)):
                continue
            y_innov = z - _H @ state
            S = _H @ P @ _H.T + R
            try:
                K = np.linalg.solve(S.T, (P @ _H.T).T).T
            except np.linalg.LinAlgError:
                continue
            state = state + K @ y_innov
            P = (np.eye(5) - K @ _H) @ P

        # ---- forecast forward to each requested decoder timestamp ----
        # We integrate forward from the last encoder time, predict-only.
        t_now = float(ts_enc[-1])
        out_yx = np.empty((ts_dec.shape[0], 2), dtype=np.float64)
        for j, t_target in enumerate(ts_dec):
            dt = max(float(t_target - t_now), 0.0)
            if dt > 0:
                F = _F(state, dt)
                state = _f(state, dt)
                P = F @ P @ F.T + np.diag(q_diag_per_min * dt)
                t_now = float(t_target)
            out_yx[j, 0] = state[0]
            out_yx[j, 1] = state[1]

        lat, lon = km_to_latlon(out_yx[:, 0], out_yx[:, 1], start_lat, start_lon)
        out = np.stack([lat, lon], axis=-1).astype(np.float32)
        return out
