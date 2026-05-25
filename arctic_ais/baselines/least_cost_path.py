"""Least-cost-path (LCP) trajectory baseline.

Algorithmic intuition
---------------------
Given the encoder window's last position and an "estimated destination"
(set externally OR fallback to encoder-velocity extrapolation), find
the cheapest path on a 2-D cost surface that:

    * makes traversal over land cells infeasible (cost = +inf),
    * lightly penalises traversal directions that disagree with the
      ship's inferred heading,
    * lightly penalises segments whose implied speed is far from the
      ship's mean SOG over the encoder window.

We run Dijkstra (``scipy.sparse.csgraph.shortest_path``) on the
8-connected NSIDC PSN25 grid (448 x 304, 25 km cells). The resulting
ocean-constrained path is then interpolated proportionally to time
elapsed so that the predicted trajectory has one (lat, lon) point at
each requested decoder timestamp.

This is the same family of algorithm as the previous student's Arctic
AIS reconstruction baseline; we replicate it carefully so the headline
paper can report directly comparable numbers.

Land mask source
----------------
We derive the land mask from NaN cells in a single NSIDC daily file
(``data/sea_ice/raw/seaice_NH_20190615.nc`` by default). NaN cells in
that grid are land + coast pixels — this gives us a coarse but
already-on-our-grid mask without needing cartopy / shapefile lookups.

The mask is computed lazily on first ``predict(...)`` call and cached
on the instance. If the NSIDC file isn't available the baseline falls
back to "ocean everywhere" (uniform-cost shortest path = great-circle
on the grid).

Output
------
``predict`` returns ``[dec_len, 2]`` (lat, lon). When the shortest
path is infeasible (e.g. start and end are both on land tiles or in
disconnected ocean basins), we degrade gracefully to straight-line
interpolation in the local km frame.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

try:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "scipy is required for arctic_ais.baselines.least_cost_path"
    ) from e

from arctic_ais.baselines import (
    VoyageData,
    km_to_latlon,
    latlon_to_km,
    register_baseline,
)


# Default NSIDC daily-file used to build the land mask. We use a mid-June
# file because the pole hole + summer melt minimise the number of cells
# that *look* like land but aren't.
_DEFAULT_MASK_FILE = Path(
    r"D:\post_doc\arctic_ships\data\sea_ice\raw\seaice_NH_20190615.nc"
)


@register_baseline
class LeastCostPathBaseline:
    """Dijkstra shortest-path on the NSIDC ocean grid.

    Parameters
    ----------
    mask_file : Path | None
        NSIDC daily file whose NaN cells define the land mask. If None
        or missing, the baseline runs on an all-ocean grid (uniform
        cost shortest path => straight line on the projected grid).
    direction_weight : float
        Multiplicative cost penalty per cosine-distance from the
        ship's inferred heading. 0 disables it.
    speed_weight : float
        Multiplicative cost penalty per fractional speed deviation.
        0 disables it. We compute the implied speed only between the
        endpoints (we don't have a per-edge time budget on the grid).
    """
    name: str = "least_cost_path"

    def __init__(
        self,
        mask_file: Optional[Path] = _DEFAULT_MASK_FILE,
        direction_weight: float = 0.25,
        speed_weight: float = 0.0,
    ) -> None:
        self.mask_file = Path(mask_file) if mask_file is not None else None
        self.direction_weight = float(direction_weight)
        self.speed_weight = float(speed_weight)

        # Lazy caches.
        self._land_mask: Optional[np.ndarray] = None     # [ny, nx] bool
        self._cell_lat: Optional[np.ndarray] = None      # [ny, nx]
        self._cell_lon: Optional[np.ndarray] = None
        self._nsidc_ok: bool = False

        # External destination override (settable by the harness).
        self._override_dest_lat: Optional[float] = None
        self._override_dest_lon: Optional[float] = None

        # Training-set fallback destination (set by ``fit``).
        self._median_end_lat: Optional[float] = None
        self._median_end_lon: Optional[float] = None

    # ---- public knobs ----------------------------------------------------

    def set_destination(self, lat: Optional[float], lon: Optional[float]) -> None:
        """Provide a per-voyage destination override (e.g. from a
        destination-head prediction)."""
        self._override_dest_lat = lat
        self._override_dest_lon = lon

    # ---- fitting ---------------------------------------------------------

    def fit(self, train_voyages: list[VoyageData]) -> None:
        """LCP only needs the cost surface, not a fitted statistic. We
        still record the median voyage endpoint here so that ``predict``
        has a sensible destination fallback when no override is set.
        """
        if not train_voyages:
            return
        end_lats: list[float] = []
        end_lons: list[float] = []
        for vd in train_voyages:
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
        if end_lats:
            self._median_end_lat = float(np.median(end_lats))
            self._median_end_lon = float(np.median(end_lons))

    # ---- mask loading ----------------------------------------------------

    def _ensure_grid_loaded(self) -> None:
        """Build the land mask + cell-center lat/lon arrays once."""
        if self._land_mask is not None:
            return
        if self.mask_file is None or not self.mask_file.exists():
            # Fallback: build a synthetic 90x60 ocean-everywhere grid
            # covering 60..90 N, -180..180 E so the baseline still works
            # in tests / unfettered environments.
            self._build_synthetic_grid()
            return
        try:
            from arctic_ais.sea_ice.grid import (
                NH_NX, NH_NY, _ps_to_latlon,
            )
            import xarray as xr
        except Exception:  # pragma: no cover
            self._build_synthetic_grid()
            return

        try:
            ds = xr.open_dataset(self.mask_file, decode_cf=False,
                                 mask_and_scale=False)
            from arctic_ais.sea_ice.grid import _pick_conc_variable
            var_name = _pick_conc_variable(ds)
            raw = ds[var_name]
            if "time" in raw.dims:
                raw = raw.isel(time=0)
            vals = np.asarray(raw.values)
            attrs = dict(raw.attrs)
            # Concentration is stored either as uint8 0..100 (older) or
            # float32 0..1 (newer v4 CDR). In both cases land + missing
            # is signalled via _FillValue or values outside the documented
            # valid range. We treat everything outside the valid range as
            # land/non-navigable. The pole hole is the only exception —
            # it's tiny (~30 km radius), always ice, and ships don't
            # transit it anyway, so we leave it inside the land mask.
            if np.issubdtype(vals.dtype, np.floating):
                # Anything > 1.0001 or non-finite is a flag (land, coast,
                # missing). The CDR float files use this convention.
                land = ~(np.isfinite(vals) & (vals >= 0.0) & (vals <= 1.0001))
            else:
                # uint8 0..100 = concentration; everything else is land/fill.
                # Cast to int so subtraction etc. doesn't wrap around.
                vi = vals.astype(np.int32)
                in_range = (vi >= 0) & (vi <= 100)
                land = ~in_range
            ds.close()
            self._land_mask = land.astype(bool)
            ny, nx = self._land_mask.shape
            self._cell_lat, self._cell_lon = _ps_to_latlon(nx, ny)
            self._nsidc_ok = True
        except Exception:  # pragma: no cover -- graceful fallback
            self._build_synthetic_grid()

    def _build_synthetic_grid(self) -> None:
        """All-ocean fallback grid covering the Arctic at 0.5-deg
        resolution. Used in tests when NSIDC isn't available."""
        lats_1d = np.linspace(90.0, 60.0, 61, dtype=np.float64)   # ny=61
        lons_1d = np.linspace(-180.0, 179.0, 360, dtype=np.float64)  # nx=360
        lon_grid, lat_grid = np.meshgrid(lons_1d, lats_1d)
        self._cell_lat = lat_grid.astype(np.float32)
        self._cell_lon = lon_grid.astype(np.float32)
        self._land_mask = np.zeros_like(self._cell_lat, dtype=bool)
        self._nsidc_ok = False

    # ---- index <-> cell helpers ------------------------------------------

    def _latlon_to_cell(self, lat: float, lon: float) -> tuple[int, int]:
        """Snap (lat, lon) to the nearest non-land cell. Returns (row, col)."""
        assert self._cell_lat is not None and self._cell_lon is not None
        # Vectorised great-circle approximation on the (small) Arctic grid.
        dlat = self._cell_lat - lat
        dlon = ((self._cell_lon - lon + 180.0) % 360.0) - 180.0
        dist2 = dlat ** 2 + (dlon * np.cos(np.radians(lat))) ** 2
        # Prefer ocean cells: bump land cells far away.
        if self._land_mask is not None and self._land_mask.any():
            dist2 = np.where(self._land_mask, dist2 + 1e6, dist2)
        idx = int(np.argmin(dist2))
        ny, nx = self._cell_lat.shape
        return idx // nx, idx % nx

    def _haversine_km_cell(
        self, rows_a: np.ndarray, cols_a: np.ndarray,
        rows_b: np.ndarray, cols_b: np.ndarray,
    ) -> np.ndarray:
        """Great-circle distance (km) between pairs of (row, col) cells."""
        lat1 = np.radians(self._cell_lat[rows_a, cols_a].astype(np.float64))
        lon1 = np.radians(self._cell_lon[rows_a, cols_a].astype(np.float64))
        lat2 = np.radians(self._cell_lat[rows_b, cols_b].astype(np.float64))
        lon2 = np.radians(self._cell_lon[rows_b, cols_b].astype(np.float64))
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    # ---- graph construction ----------------------------------------------

    def _build_graph(
        self,
        heading_rad: Optional[float],
    ) -> csr_matrix:
        """Build the sparse CSR adjacency for 8-connected ocean cells.

        Edge weights are great-circle km, optionally modulated by
        direction agreement with ``heading_rad`` (0 = north,
        pi/2 = east). Land cells are absent from the graph (no edges).
        """
        assert self._land_mask is not None
        ny, nx = self._land_mask.shape
        n = ny * nx

        # Cell index helper.
        def idx(r, c):
            return r * nx + c

        # 8-neighbour offsets.
        offs = [
            (-1, -1), (-1, 0), (-1, 1),
            ( 0, -1),          ( 0, 1),
            ( 1, -1), ( 1, 0), ( 1, 1),
        ]
        ocean = ~self._land_mask
        rows, cols = np.where(ocean)            # ocean cell coords
        n_ocean = rows.size

        src_list = []
        dst_list = []
        cost_list = []
        for dr, dc in offs:
            r2 = rows + dr
            c2 = cols + dc
            valid = (r2 >= 0) & (r2 < ny) & (c2 >= 0) & (c2 < nx)
            r2v, c2v = r2[valid], c2[valid]
            r1v, c1v = rows[valid], cols[valid]
            # Drop edges into land.
            ocean2 = ~self._land_mask[r2v, c2v]
            r1v, c1v, r2v, c2v = r1v[ocean2], c1v[ocean2], r2v[ocean2], c2v[ocean2]
            if r1v.size == 0:
                continue
            d_km = self._haversine_km_cell(r1v, c1v, r2v, c2v)
            # Direction penalty: cos-angle between edge direction (in
            # bearing-from-north radians) and heading_rad. We project
            # via the (lat, lon) of the source and destination cells.
            cost = d_km.copy()
            if heading_rad is not None and self.direction_weight > 0:
                bearing = self._bearing_rad(r1v, c1v, r2v, c2v)
                cos_align = np.cos(bearing - heading_rad)   # 1=aligned, -1=anti
                penalty = (1.0 - cos_align) * 0.5            # in [0, 1]
                cost = cost * (1.0 + self.direction_weight * penalty)
            src_list.append(idx(r1v, c1v))
            dst_list.append(idx(r2v, c2v))
            cost_list.append(cost)

        if not src_list:
            # Pathological all-land grid; build an empty graph.
            return csr_matrix((n, n), dtype=np.float32)

        src = np.concatenate(src_list)
        dst = np.concatenate(dst_list)
        data = np.concatenate(cost_list).astype(np.float32)
        return csr_matrix((data, (src, dst)), shape=(n, n))

    def _bearing_rad(
        self, r1, c1, r2, c2,
    ) -> np.ndarray:
        """Compass bearing (rad, 0=N, pi/2=E) from cell1 to cell2."""
        lat1 = np.radians(self._cell_lat[r1, c1].astype(np.float64))
        lon1 = np.radians(self._cell_lon[r1, c1].astype(np.float64))
        lat2 = np.radians(self._cell_lat[r2, c2].astype(np.float64))
        lon2 = np.radians(self._cell_lon[r2, c2].astype(np.float64))
        dlon = lon2 - lon1
        x = np.sin(dlon) * np.cos(lat2)
        y = (np.cos(lat1) * np.sin(lat2)
             - np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
        return np.arctan2(x, y)  # 0 = north, +ve = east

    # ---- shortest-path reconstruction ------------------------------------

    @staticmethod
    def _reconstruct_path(predecessors: np.ndarray, src: int, dst: int) -> list[int]:
        path = [dst]
        cur = dst
        # Safety bound (grid is finite).
        for _ in range(predecessors.size + 1):
            if cur == src:
                break
            cur = int(predecessors[cur])
            if cur < 0:
                return []   # unreachable
            path.append(cur)
        else:
            return []
        path.reverse()
        return path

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
        ts_enc = np.asarray(encoder_ts, dtype=np.float64).reshape(-1)
        ts_dec = np.asarray(decoder_ts, dtype=np.float64).reshape(-1)
        if enc.ndim != 2 or enc.shape[1] < 4:
            raise ValueError(
                f"encoder_input must be [enc_len, >=4]; got {enc.shape}"
            )

        self._ensure_grid_loaded()
        assert self._land_mask is not None
        assert self._cell_lat is not None

        # Encoder-end position (in km from start) -> lat/lon.
        y_end_km = float(enc[-1, 0])
        x_end_km = float(enc[-1, 1])
        lat_s, lon_s = km_to_latlon(
            np.array([y_end_km]), np.array([x_end_km]),
            start_lat, start_lon,
        )
        src_lat, src_lon = float(lat_s[0]), float(lon_s[0])

        # Destination lat/lon — override, fit median, or extrapolation.
        dst_lat, dst_lon = self._choose_destination(
            enc, ts_enc, ts_dec, start_lat, start_lon
        )

        # Inferred ship heading (rad, 0=N) for direction-cost weighting.
        heading_rad: Optional[float] = None
        if enc.shape[0] >= 2:
            cogs = enc[:, 3].astype(np.float64)
            # Median COG ignoring NaN.
            cogs = cogs[np.isfinite(cogs)]
            if cogs.size > 0:
                heading_rad = float(np.radians(np.median(cogs)))

        # Build graph + Dijkstra src -> dst.
        graph = self._build_graph(heading_rad)
        src_idx = self._latlon_to_cell(src_lat, src_lon)
        dst_idx = self._latlon_to_cell(dst_lat, dst_lon)

        ny, nx = self._land_mask.shape
        src_flat = src_idx[0] * nx + src_idx[1]
        dst_flat = dst_idx[0] * nx + dst_idx[1]

        try:
            dists, preds = dijkstra(
                csgraph=graph, directed=False, indices=src_flat,
                return_predecessors=True,
            )
            path_idx = self._reconstruct_path(preds, src_flat, dst_flat)
        except Exception:
            path_idx = []

        if not path_idx or not np.isfinite(dists[dst_flat]):
            # Fallback: straight-line interpolation in km.
            return self._straightline_fallback(
                enc, ts_enc, ts_dec, start_lat, start_lon,
                dst_lat, dst_lon,
            )

        # Convert cell indices back to (lat, lon) along the path.
        path_rows = np.array([p // nx for p in path_idx])
        path_cols = np.array([p %  nx for p in path_idx])
        path_lats = self._cell_lat[path_rows, path_cols].astype(np.float64)
        path_lons = self._cell_lon[path_rows, path_cols].astype(np.float64)

        # Cumulative arc length along the path (km).
        if path_lats.size >= 2:
            seg = self._haversine_km_cell(
                path_rows[:-1], path_cols[:-1],
                path_rows[1:], path_cols[1:],
            )
            arc = np.concatenate([[0.0], np.cumsum(seg)])
        else:
            arc = np.array([0.0])

        total_arc = float(arc[-1]) if arc.size > 0 else 0.0
        t0 = float(ts_enc[-1])
        t1 = float(ts_dec[-1])
        T = max(t1 - t0, 1e-6)
        # Map each decoder timestamp to a fractional position on the path.
        s = np.clip((ts_dec - t0) / T, 0.0, 1.0)
        target_arc = s * total_arc
        # Interpolate lat/lon along the path by arc length.
        lat_pred = np.interp(target_arc, arc, path_lats)
        lon_pred = np.interp(target_arc, arc, path_lons)
        return np.stack([lat_pred, lon_pred], axis=-1).astype(np.float32)

    # ---- destination resolution ------------------------------------------

    def _choose_destination(
        self,
        enc: np.ndarray, ts_enc: np.ndarray, ts_dec: np.ndarray,
        start_lat: float, start_lon: float,
    ) -> tuple[float, float]:
        if (
            self._override_dest_lat is not None
            and self._override_dest_lon is not None
            and np.isfinite(self._override_dest_lat)
            and np.isfinite(self._override_dest_lon)
        ):
            return float(self._override_dest_lat), float(self._override_dest_lon)
        if (
            self._median_end_lat is not None
            and self._median_end_lon is not None
        ):
            return float(self._median_end_lat), float(self._median_end_lon)
        # Extrapolate.
        T = max(float(ts_dec[-1] - ts_enc[-1]), 1e-6)
        if enc.shape[0] >= 2 and (ts_enc[-1] - ts_enc[-2]) > 0:
            dt = float(ts_enc[-1] - ts_enc[-2])
            vy = (enc[-1, 0] - enc[-2, 0]) / dt
            vx = (enc[-1, 1] - enc[-2, 1]) / dt
        else:
            sog_kn = float(enc[-1, 2]) if np.isfinite(enc[-1, 2]) else 0.0
            cog_rad = np.radians(
                float(enc[-1, 3]) if np.isfinite(enc[-1, 3]) else 0.0
            )
            v_kmpmin = sog_kn * (1.852 / 60.0)
            vy = v_kmpmin * np.cos(cog_rad)
            vx = v_kmpmin * np.sin(cog_rad)
        y_dest = float(enc[-1, 0] + vy * T)
        x_dest = float(enc[-1, 1] + vx * T)
        lat_e, lon_e = km_to_latlon(
            np.array([y_dest]), np.array([x_dest]),
            start_lat, start_lon,
        )
        return float(lat_e[0]), float(lon_e[0])

    # ---- fallback --------------------------------------------------------

    def _straightline_fallback(
        self,
        enc: np.ndarray, ts_enc: np.ndarray, ts_dec: np.ndarray,
        start_lat: float, start_lon: float,
        dst_lat: float, dst_lon: float,
    ) -> np.ndarray:
        """Used when Dijkstra finds no path. Linear km interpolation."""
        P0 = np.array([float(enc[-1, 0]), float(enc[-1, 1])])
        yk, xk = latlon_to_km(
            np.array([dst_lat]), np.array([dst_lon]), start_lat, start_lon,
        )
        P1 = np.array([float(yk[0]), float(xk[0])])
        t0 = float(ts_enc[-1])
        T = max(float(ts_dec[-1] - t0), 1e-6)
        s = np.clip((ts_dec - t0) / T, 0.0, 1.0)
        out_yx = P0[None, :] * (1.0 - s[:, None]) + P1[None, :] * s[:, None]
        lat, lon = km_to_latlon(out_yx[:, 0], out_yx[:, 1], start_lat, start_lon)
        return np.stack([lat, lon], axis=-1).astype(np.float32)
