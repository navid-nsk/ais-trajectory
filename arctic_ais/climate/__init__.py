"""Climate what-if pipeline for the Arctic AIS trajectory model.

This package builds a proof-of-concept counterfactual: replace the historical
NSIDC sea ice attached to each test voyage with a future CMIP6 projection
(MPI-ESM1-2-HR, SSP5-8.5, 2030 and 2050) and re-run the trained GRU model
to see how predicted trajectories shift.

Pipeline (one module per stage)
-------------------------------
1. ``download``      — Pangeo CMIP6 fetch (intake-esm + zarr -> netCDF)
2. ``regrid``        — CMIP curvilinear -> NSIDC PSN25 448x304 (KDTree NN)
3. ``interp_daily``  — monthly CMIP snapshots -> daily 365-/366-frame npz
4. ``swap_ice``      — substitute projected ice into a year's voyage points
5. ``infer_compare`` — run the trained model on baseline and projected stores,
                       compute per-voyage divergence and ADE deltas

See ``README.md`` in this directory for the runbook.
"""
