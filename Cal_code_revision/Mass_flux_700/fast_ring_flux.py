"""Exact layer additivity where every archived 500-PB ring grid is valid.

F200(700-PB) = F200(500-PB) - F200(500-700), provided all ring grid cells
have PB>700 and identical full coverage. Other records use direct integration.
Archived 500-PB flux has 10-significant-digit CSV rounding; this is propagated.
"""
from pathlib import Path
import numpy as np
import pandas as pd

def calculate(legacy, grid, row, rain, archived_500pb, complete_coverage, direct):
    def fallback():
        result = direct(row, rain)
        result["CALCULATION_METHOD"] = "DIRECT_700_PB"
        return result
    if not complete_coverage or not np.isfinite(archived_500pb):
        return fallback()
    def path(kind):
        return Path(grid) / kind / rain[:4] / f"row_{row:09d}_{rain}.csv.gz"
    first = pd.read_csv(path("INFLOW_700"), usecols=["LAT", "LON", "DIST_KM", "AREA_KM2", "RADIAL_VEL"])
    mask = first.DIST_KM.between(187.5, 212.5).to_numpy()
    if not mask.any():
        return fallback()
    selected = first.loc[mask]
    lat, lon = selected.LAT.to_numpy(float), selected.LON.to_numpy(float)
    def aligned(frame):
        if len(frame) != len(first):
            raise ValueError("Grid count mismatch")
        part = frame.loc[mask]
        if not (np.allclose(part.LAT, lat, rtol=0, atol=1e-7)
                and np.allclose(part.LON, lon, rtol=0, atol=1e-7)):
            raise ValueError("Grid coordinate mismatch")
        return part
    surface = aligned(pd.read_csv(path("SP0_550KM"), usecols=["LAT", "LON", "SP0"]))
    pressure = legacy.normalize_sp0_to_pa(surface.SP0)
    area = selected.AREA_KM2.to_numpy(float)
    if not (np.isfinite(pressure).all() and (pressure > 70000).all()
            and np.isfinite(area).all() and (area > 0).all()):
        return fallback()
    radial = np.full((len(selected), 16), np.nan)
    radial[:, 4] = selected.RADIAL_VEL.to_numpy(float)
    for i, level in enumerate([500, 550, 600, 650]):
        part = aligned(pd.read_csv(path(f"INFLOW_{level}"), usecols=["LAT", "LON", "RADIAL_VEL"]))
        radial[:, i] = part.RADIAL_VEL.to_numpy(float)
    if not np.isfinite(radial[:, :5]).all():
        return fallback()
    data = {"distance_km": selected.DIST_KM.to_numpy(float), "area_km2": area,
            "radial_ms": radial, "sp0_pa": pressure}
    upper_transport = legacy.integrate_fixed_500_700(radial)
    upper, error = legacy.calculate_ring_flux(data, upper_transport, 200,
        {"name": "500_700", "surface_bottom": False})
    if error:
        return fallback()
    lower_flux = archived_500pb - upper["F200_500_700_KG_S"]
    circumference = 2 * np.pi * 200000
    # Constant transport is used ONLY to populate ring-level QC with the exact
    # aggregate mean; no gridded lower-layer transport is claimed or exported.
    transport = np.full(len(selected), lower_flux / circumference)
    bottom = np.minimum(pressure / 100, 1000.)
    result, error = legacy.calculate_ring_flux(data, transport, 200,
        {"name": "700_PB", "top_hpa": 700., "surface_bottom": True}, bottom)
    result["ROW_ID"] = row
    result["NEW_FLUX_ERROR"] = error
    result["CALCULATION_METHOD"] = "500PB_MINUS_500_700_IDENTICAL_FULL_COVERAGE"
    result["ARCHIVED_500PB_ROUNDING_BOUND_KG_S"] = 6e-10 * abs(archived_500pb) + 1e-5
    return result
