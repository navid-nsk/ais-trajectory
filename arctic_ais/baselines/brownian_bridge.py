"""Brownian-bridge trajectory baseline.

Algorithmic intuition
---------------------
Between an observed start (last encoder point) and an "estimated"
destination (set externally — from the model's destination head, OR
fallback to the median voyage endpoint in the training set, OR
straight-line extrapolation of the encoder velocity), draw a Brownian
bridge that pins both ends. The bridge's *mean* at fractional time
``s = (t - t0) / (t1 - t0) in [0, 1]`` is the straight line

    mu(s) = (1 - s) * P0 + s * P1.

The bridge's variance is

    var(s) = s * (1 - s) * sigma^2 * (t1 - t0)

— in our case we report the mean as the predicted position. The
variance is **fit** from training-set residuals between true
trajectories and a straight-line interpolation between encoder-end and
voyage-end; downstream consumers can use it for uncertainty bounds.

When the destination is genuinely unknown (no destination head, no
training set), we extrapolate using the encoder's mean velocity to a
"virtual destination" at the last decoder timestamp. The mean prediction
then degenerates to straight-line dead-reckoning — which is the right
limiting behaviour for a Brownian bridge with no anchoring endpoint.

Fit:
    - ``end_(y_km, x_km)`` median across training voyages, transformed
      back to lat/lon via each voyage's start. We store a single
      representative (median_lat, median_lon).
    - ``bridge_sigma2``: empirical variance of perpendicular deviation
      from the straight encoder-end -> decoder-end line, normalised by
      ``s * (1 - s) * (t1 - t0)``. Single scalar in km^2 / min.

Predict:
    - P0 = encoder's last (y_km, x_km).
    - P1 = either (a) a destination set externally on the instance
      (``self.set_destination(lat, lon)``), or (b) the median end from
      ``.fit(...)`` (transformed into the current voyage's km frame),
      or (c) the encoder's velocity extrapolated to ``decoder_ts[-1]``.
    - Linear interpolation in km, then transformed back to lat/lon.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from arctic_ais.baselines import (
    VoyageData,
    km_to_latlon,
    latlon_to_km,
    register_baseline,
)


@register_baseline
class BrownianBridgeBaseline:
    """Brownian bridge mean-path interpolator.

    The "destination" used to anchor the bridge can come from three
    sources, in priority order:

      1. ``set_destination(lat, lon)`` called by the harness before each
         predict — e.g. piping in the deep model's predicted destination.
      2. ``.fit(train_voyages)`` median voyage endpoint (training prior).
      3. Encoder-velocity extrapolation to the last decoder timestamp
         (no fit, no override).
    """
    name: str = "brownian_bridge"

    def __init__(self) -> None:
        self._median_end_lat: Optional[float] = None
        self._median_end_lon: Optional[float] = None
        self._bridge_sigma2: float = 1.0       # km^2 / min, conservative default
        self._override_dest_lat: Optional[float] = None
        self._override_dest_lon: Optional[float] = None
        self._fitted = False

    # ---- public knob for the harness -------------------------------------

    def set_destination(self, lat: Optional[float], lon: Optional[float]) -> None:
        """Provide a per-voyage destination override (e.g. from a
        destination-head prediction). Pass ``None, None`` to clear."""
        self._override_dest_lat = lat
        self._override_dest_lon = lon

    # ---- fitting ---------------------------------------------------------

    def fit(self, train_voyages: list[VoyageData]) -> None:
        if not train_voyages:
            self._fitted = True
            return

        end_lats: list[float] = []
        end_lons: list[float] = []
        sigma2_samples: list[float] = []

        for vd in train_voyages:
            # Median endpoint estimate: prefer the explicit (end_lat, end_lon)
            # if present; fall back to the last decoder_target point converted
            # via start (lat, lon).
            if vd.end_lat is not None and vd.end_lon is not None and np.isfinite(
                vd.end_lat
            ) and np.isfinite(vd.end_lon):
                end_lats.append(float(vd.end_lat))
                end_lons.append(float(vd.end_lon))
            elif vd.decoder_target is not None and len(vd.decoder_target) > 0:
                y_end = float(vd.decoder_target[-1, 0])
                x_end = float(vd.decoder_target[-1, 1])
                lat_e, lon_e = km_to_latlon(
                    np.array([y_end]), np.array([x_end]),
                    vd.start_lat, vd.start_lon,
                )
                end_lats.append(float(lat_e[0]))
                end_lons.append(float(lon_e[0]))

            # Bridge variance from decoder residuals.
            dec = vd.decoder_target
            t_dec = vd.decoder_ts
            enc = vd.encoder_input
            t_enc = vd.encoder_ts
            if (
                dec is None or t_dec is None or enc is None or t_enc is None
                or len(dec) < 3 or len(t_dec) != len(dec)
            ):
                continue
            t0 = float(t_enc[-1])
            t1 = float(t_dec[-1])
            T = t1 - t0
            if T <= 0:
                continue
            P0 = np.array([float(enc[-1, 0]), float(enc[-1, 1])])
            P1 = np.array([float(dec[-1, 0]), float(dec[-1, 1])])
            s = (np.asarray(t_dec, dtype=np.float64) - t0) / T  # in [0, 1]
            interior = (s > 0.05) & (s < 0.95)
            if not interior.any():
                continue
            line = P0[None, :] * (1 - s[:, None]) + P1[None, :] * s[:, None]
            res = dec[:, :2] - line   # [dec_len, 2] km
            # var(s) = s(1-s) * sigma^2 * T  -> sigma^2 = ||res||^2 / (s(1-s) T)
            denom = s[interior] * (1 - s[interior]) * T  # [n_interior]
            r2 = (res[interior, 0] ** 2 + res[interior, 1] ** 2)
            sigma2_samples.extend((r2 / (2.0 * denom)).tolist())

        if end_lats:
            self._median_end_lat = float(np.median(end_lats))
            self._median_end_lon = float(np.median(end_lons))
        if sigma2_samples:
            est = float(np.median(sigma2_samples))
            self._bridge_sigma2 = max(min(est, 1e4), 1e-3)

        self._fitted = True

    # ---- prediction ------------------------------------------------------

    @property
    def bridge_sigma2(self) -> float:
        """Estimated bridge variance in km^2 / min. Exposed for downstream
        consumers that want an uncertainty estimate at each step:

            var(t) = s(1-s) * bridge_sigma2 * (t1 - t0)

        where s = (t - t0) / (t1 - t0). The ``predict`` method only
        returns the mean trajectory.
        """
        return float(self._bridge_sigma2)

    def predict(
        self,
        encoder_input: np.ndarray,
        encoder_ts: np.ndarray,
        decoder_ts: np.ndarray,
        start_lat: float,
        start_lon: float,
    ) -> np.ndarray:
        enc = np.asarray(encoder_input, dtype=np.float64)
        ts_enc = np.asarray(encoder_ts, dtype=np.float64).reshape(-1)
        ts_dec = np.asarray(decoder_ts, dtype=np.float64).reshape(-1)
        if enc.ndim != 2 or enc.shape[1] < 4:
            raise ValueError(
                f"encoder_input must be [enc_len, >=4]; got {enc.shape}"
            )

        # P0 = last encoder position (in km from start_lat, start_lon).
        P0 = np.array([float(enc[-1, 0]), float(enc[-1, 1])])
        t0 = float(ts_enc[-1])
        t1 = float(ts_dec[-1])
        T = max(t1 - t0, 1e-6)

        # P1 — find destination.
        if (
            self._override_dest_lat is not None
            and self._override_dest_lon is not None
            and np.isfinite(self._override_dest_lat)
            and np.isfinite(self._override_dest_lon)
        ):
            yk, xk = latlon_to_km(
                np.array([self._override_dest_lat]),
                np.array([self._override_dest_lon]),
                start_lat, start_lon,
            )
            P1 = np.array([float(yk[0]), float(xk[0])])
        elif self._median_end_lat is not None and self._median_end_lon is not None:
            yk, xk = latlon_to_km(
                np.array([self._median_end_lat]),
                np.array([self._median_end_lon]),
                start_lat, start_lon,
            )
            P1 = np.array([float(yk[0]), float(xk[0])])
        else:
            # Extrapolate from encoder velocity.
            P1 = self._extrapolate_endpoint(enc, ts_enc, T)

        # Linear interpolation (= bridge mean) at each decoder timestamp.
        s = (ts_dec - t0) / T
        s = np.clip(s, 0.0, 1.0)
        out_yx = P0[None, :] * (1.0 - s[:, None]) + P1[None, :] * s[:, None]

        lat, lon = km_to_latlon(out_yx[:, 0], out_yx[:, 1], start_lat, start_lon)
        return np.stack([lat, lon], axis=-1).astype(np.float32)

    # ---- helpers ---------------------------------------------------------

    @staticmethod
    def _extrapolate_endpoint(
        enc: np.ndarray, ts_enc: np.ndarray, T: float
    ) -> np.ndarray:
        """Project encoder velocity forward by T minutes to estimate P1."""
        # Use the last two points if available; else use sog/cog from the
        # last encoder row.
        if enc.shape[0] >= 2 and (ts_enc[-1] - ts_enc[-2]) > 0:
            dt = float(ts_enc[-1] - ts_enc[-2])
            vy = (enc[-1, 0] - enc[-2, 0]) / dt   # km/min
            vx = (enc[-1, 1] - enc[-2, 1]) / dt
        else:
            sog_kn = float(enc[-1, 2]) if np.isfinite(enc[-1, 2]) else 0.0
            cog_rad = np.radians(
                float(enc[-1, 3]) if np.isfinite(enc[-1, 3]) else 0.0
            )
            v_kmpmin = sog_kn * (1.852 / 60.0)
            vy = v_kmpmin * np.cos(cog_rad)
            vx = v_kmpmin * np.sin(cog_rad)
        return np.array(
            [float(enc[-1, 0] + vy * T), float(enc[-1, 1] + vx * T)]
        )
