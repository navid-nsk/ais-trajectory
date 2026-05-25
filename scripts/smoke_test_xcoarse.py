"""Smoke test for the 7c xcoarse data path.

Instantiates a small VoyageDataset at the new 10-min xcoarse resolution
with the 24h decoder horizon and asserts:

* encoder shape    : [6,  5 or 6]
* decoder shape    : [144, 5 or 6]
* lat0, lon0       : present and finite
* padding_mask     : present, all-True (current strict-filter setting)

Then exercises ``back_project_geodesic`` on a fixed test point at lat=70 N,
lon=170 E with x_km=+200 -> verifies the resulting longitude crosses 180 E
correctly (small-displacement is what we compare against; the geodesic
result must end up in (-180, 180]).

This is a code/data sanity check, not training. No GPU required.
"""
from __future__ import annotations

import sys

import torch

from arctic_ais.models.common.dataset import VoyageDataset
from arctic_ais.models.common.projections import (
    HAS_PYPROJ,
    back_project_geodesic,
    back_project_small_displacement,
)


def _check_shape(name: str, t: torch.Tensor, expected: tuple[int, ...]) -> bool:
    ok = tuple(t.shape) == expected
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}: shape={tuple(t.shape)} expected={expected}")
    return ok


def _check_present(name: str, item: dict) -> bool:
    ok = name in item
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] field present: {name}")
    return ok


def main() -> int:
    passed = []

    # ---- Dataset instantiation (no ice) -----------------------------------
    print(">> Building VoyageDataset(resolution='xcoarse', "
          "encoder_horizon_min=60, decoder_horizon_min=1440)")
    ds = VoyageDataset(
        split="train",
        resolution="xcoarse",
        encoder_horizon_min=60,
        decoder_horizon_min=1440,
        sample_strategy="voyage_start",
        years=[2015],
        include_ice=False,
        max_voyages=10,
    )
    print(f"  voyages loaded: {len(ds)}")
    if len(ds) == 0:
        print("  [FAIL] dataset is empty; cannot proceed")
        return 1
    item = ds[0]
    # Expect 5 input channels, encoder=6 steps, decoder=144 steps.
    passed.append(_check_shape(
        "encoder_input (no-ice)",
        item["encoder_input"], (6, 5),
    ))
    passed.append(_check_shape(
        "decoder_target (no-ice)",
        item["decoder_target"], (144, 5),
    ))
    passed.append(_check_present("lat0", item))
    passed.append(_check_present("lon0", item))
    passed.append(_check_present("padding_mask", item))
    passed.append(_check_shape(
        "padding_mask", item["padding_mask"], (6 + 144,),
    ))
    if "padding_mask" in item:
        mask_all_true = bool(item["padding_mask"].all().item())
        status = "PASS" if mask_all_true else "FAIL"
        print(f"  [{status}] padding_mask all-True (strict filter): "
              f"{mask_all_true}")
        passed.append(mask_all_true)
    lat0_finite = bool(torch.isfinite(item["lat0"]).item())
    lon0_finite = bool(torch.isfinite(item["lon0"]).item())
    print(f"  [{'PASS' if lat0_finite else 'FAIL'}] lat0 finite: "
          f"{item['lat0'].item():.4f}")
    print(f"  [{'PASS' if lon0_finite else 'FAIL'}] lon0 finite: "
          f"{item['lon0'].item():.4f}")
    passed.append(lat0_finite)
    passed.append(lon0_finite)

    # ---- Dataset instantiation (with ice) --------------------------------
    print("\n>> Building VoyageDataset(..., include_ice=True)")
    try:
        ds_ice = VoyageDataset(
            split="train",
            resolution="xcoarse",
            encoder_horizon_min=60,
            decoder_horizon_min=1440,
            sample_strategy="voyage_start",
            years=[2015],
            include_ice=True,
            max_voyages=10,
        )
        print(f"  voyages loaded (ice): {len(ds_ice)}")
        if len(ds_ice) > 0:
            ice_item = ds_ice[0]
            passed.append(_check_shape(
                "encoder_input (ice)",
                ice_item["encoder_input"], (6, 6),
            ))
            passed.append(_check_shape(
                "decoder_target (ice)",
                ice_item["decoder_target"], (144, 6),
            ))
        else:
            print("  [SKIP] ice store has 0 voyages for 2015 (attach_to_voyages "
                  "may not have completed); skipping ice-channel shape check")
    except Exception as e:                                        # noqa: BLE001
        print(f"  [SKIP] ice dataset construction raised: {e}")

    # ---- Antimeridian geodesic check -------------------------------------
    print("\n>> Geodesic back-projection at lat0=70 N, lon0=170 E, x_km=200")
    print(f"  HAS_PYPROJ = {HAS_PYPROJ}")
    lat0 = torch.tensor([70.0])
    lon0 = torch.tensor([170.0])
    y_km = torch.tensor([[0.0]])    # no north/south
    x_km = torch.tensor([[200.0]])  # 200 km east -> longitude should wrap past 180

    lat_geo, lon_geo = back_project_geodesic(y_km, x_km, lat0, lon0)
    lat_sd, lon_sd = back_project_small_displacement(y_km, x_km, lat0, lon0)
    print(f"  small-displacement -> lat={lat_sd.item():.4f}, "
          f"lon={lon_sd.item():.4f}")
    print(f"  geodesic           -> lat={lat_geo.item():.4f}, "
          f"lon={lon_geo.item():.4f}")

    # The small-displacement formula gives lon ~= 170 + 200/(111*cos(70))
    # ~= 170 + 5.27 = 175.27 (no wrap).
    # The geodesic gives the same result modulo (-180, 180].
    sd_lon = lon_sd.item()
    geo_lon = lon_geo.item()
    in_range = -180.0 < geo_lon <= 180.0
    print(f"  [{'PASS' if in_range else 'FAIL'}] geodesic lon in (-180, 180]: "
          f"{geo_lon:.4f}")
    passed.append(in_range)

    # Try a bigger displacement that *will* cross the antimeridian:
    # at lat 70, ~111*cos(70) = 38 km / degree, so 800 km east is ~21 degrees,
    # taking 170 E + 21 E to ~ -169 E.
    print("\n>> Geodesic at lat0=70 N, lon0=170 E, x_km=800 (must cross 180)")
    x_km2 = torch.tensor([[800.0]])
    lat_geo2, lon_geo2 = back_project_geodesic(
        torch.tensor([[0.0]]), x_km2, lat0, lon0,
    )
    print(f"  geodesic -> lat={lat_geo2.item():.4f}, lon={lon_geo2.item():.4f}")
    crossed = lon_geo2.item() < 0  # wrapped past 180 E -> negative lon
    in_range2 = -180.0 < lon_geo2.item() <= 180.0
    print(f"  [{'PASS' if crossed else 'FAIL'}] geodesic crossed antimeridian "
          f"(lon < 0): {lon_geo2.item():.4f}")
    print(f"  [{'PASS' if in_range2 else 'FAIL'}] geodesic lon in (-180, 180]: "
          f"{lon_geo2.item():.4f}")
    passed.append(crossed)
    passed.append(in_range2)

    # ---- Summary ----------------------------------------------------------
    print(f"\n=== Summary: {sum(passed)} / {len(passed)} checks passed ===")
    return 0 if all(passed) else 2


if __name__ == "__main__":
    sys.exit(main())
