"""Sea ice concentration integration for Arctic ship trajectories.

Sub-modules
-----------

``download``
    NSIDC G02202 v4 daily passive-microwave SIC granule downloader.
    Reads Earthdata Login bearer token from ``D:\\post_doc\\arctic_ships\\.env``.

``grid``
    Read one daily netCDF, derive the lat/lon grid from the polar-stereographic
    projection metadata, and (vectorised) interpolate concentration at a set
    of AIS points.

``attach_to_voyages``
    For each row in the labeled/unlabeled coarse voyage-points parquet stores,
    look up the daily sea ice concentration at (lat, lon, ts.date()) and write
    out a new ``voyage_points_*_coarse_ice`` parquet store with an additional
    ``ice_conc`` column (float32, 0..1, NaN->0.0 on write).

The downstream model code (``arctic_ais.models.common.dataset.VoyageDataset``)
gains an optional ``include_ice=True`` flag that loads from the ``*_ice``
sibling directory and exposes ``ice_conc`` as the 6th channel of
``encoder_input`` / ``decoder_target``.

See ``README.md`` in this package for the runbook.
"""
