"""Project 500-hPa omega and composite the paired open-ocean RW windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from netCDF4 import Dataset
import numpy as np
import pandas as pd
from pyproj import CRS, Geod, Transformer
from scipy.interpolate import RegularGridInterpolator

from prepare_windows import GRID_STEP_DEG, INTERMEDIATE, MSWEP, PROJECT, ROOT, read_cohort, source_coordinates, source_path

CACHE = INTERMEDIATE / "projected"
LEGACY = PROJECT / "Data/Intermediate/ERA5/W500"
RESULT = PROJECT / "Data/Figure_data/Revision/Motion_relative_clouds" / "ERA5_W500_RW_MOTION_RELATIVE_COMPOSITES_25KM.nc"
HEMISPHERES = ("NH", "SH")
EARTH_RADIUS_M = 6_371_000
STEP_KM = 25
RADIUS_KM = 500
AXIS = np.arange(-RADIUS_KM, RADIUS_KM + STEP_KM, STEP_KM, dtype=np.int32)
X, Y = np.meshgrid(AXIS, AXIS)
RADIUS = np.hypot(X, Y)
MASK = RADIUS <= RADIUS_KM
N_CELLS = int(MASK.sum())
GEOD = Geod(a=EARTH_RADIUS_M, b=EARTH_RADIUS_M)
LATITUDE = np.arange(-90.0, 90.125, GRID_STEP_DEG)
N_LONGITUDE = round(360 / GRID_STEP_DEG)


def inverse_aeqd(lat, lon, motion, x=X[MASK], y=Y[MASK]):
    """Map x right of motion and y along motion to geographic coordinates."""
    meters = 1000.0 * np.hypot(x, y)
    bearings = motion + np.degrees(np.arctan2(x, y))
    target_lon, target_lat, _ = GEOD.fwd(np.full_like(meters, lon), np.full_like(meters, lat), bearings, meters)
    local_lon = lon + (target_lon - lon + 180.0) % 360.0 - 180.0
    return target_lat, local_lon


def project_snapshot(snapshot, row):
    lat, lon = inverse_aeqd(row.USA_LAT, row.USA_LON, row.MOTION_AZIMUTH_DEG)
    row_start = np.searchsorted(LATITUDE, lat.min(), side="right") - 1
    row_stop = np.searchsorted(LATITUDE, lat.max(), side="left") + 1
    columns = np.arange(int(np.floor(lon.min() / GRID_STEP_DEG)), int(np.ceil(lon.max() / GRID_STEP_DEG)) + 1)
    native_columns = columns % N_LONGITUDE
    # Longitude indices wrap at Greenwich in the source's 0 to 359.75 degree grid.
    values = snapshot[row_start:row_stop, native_columns]
    sample = RegularGridInterpolator((LATITUDE[row_start:row_stop], columns * GRID_STEP_DEG), values,
                                     bounds_error=True)
    omega = sample(np.column_stack((lat, lon))).astype(np.float32)
    if not np.isfinite(omega).any():
        raise ValueError(f"No valid W500 within 500 km for ROW_ID {row.ROW_ID}")
    return omega, bool(np.any(np.diff(native_columns) != 1))


def source_snapshot(ds, index):
    values = np.ma.asarray(ds["var135"][index, 0, ::-1, :], dtype=np.float32).filled(np.nan)
    return values


def preflight(endpoints):
    reference = MSWEP / "results" / "MSWEP_RW_MOTION_RELATIVE_COMPOSITES.nc"
    with Dataset(reference) as ds:
        for name in ("x_km", "y_km"):
            reference_axis = ds[name][:]
            np.testing.assert_array_equal(reference_axis[[0, -1]], AXIS[[0, -1]])
            assert 0 in reference_axis and 0 in AXIS
    assert AXIS.size == 41 and N_CELLS == 1257

    x = np.array([0., 0., 300., -300., 353.553390593, 0.])
    y = np.array([0., 500., 0., 0., 353.553390593, -500.])
    geographic = CRS.from_proj4(f"+proj=longlat +R={EARTH_RADIUS_M} +no_defs")
    for lat, lon, motion in ((15, 179.9, 90), (-30, -179.9, 260), (32, 0.1, 0)):
        target_lat, target_lon = inverse_aeqd(lat, lon, motion, x, y)
        local = CRS.from_proj4(f"+proj=aeqd +R={EARTH_RADIUS_M} +lat_0={lat} +lon_0={lon} +units=m")
        east, north = Transformer.from_crs(geographic, local, always_xy=True).transform(target_lon, target_lat)
        angle = np.deg2rad(motion)
        np.testing.assert_allclose(east / 1000, x * np.cos(angle) + y * np.sin(angle), atol=1e-8)
        np.testing.assert_allclose(north / 1000, y * np.cos(angle) - x * np.sin(angle), atol=1e-8)

    chosen = [endpoints.loc[endpoints.USA_LON.abs().nsmallest(2).index],
              endpoints.loc[endpoints.USA_LON.abs().nlargest(2).index]]
    for _, group in endpoints.groupby("HEMISPHERE"):
        chosen.append(group.sort_values("ISO_TIME").iloc[[0, -1]])
        chosen.append(group.loc[[group.MOTION_SPEED_MS.idxmin()]])
    checks = []
    for row in pd.concat(chosen).drop_duplicates("ROW_ID").itertuples(index=False):
        tag = row.RAIN_TIME_ID
        month = pd.Timestamp(row.ISO_TIME).strftime("%Y%m")
        path = LEGACY / tag[:4] / f"row_{row.ROW_ID:09d}_{tag}.csv.gz"
        old = pd.read_csv(path, usecols=["LAT", "LON", "W500"]).dropna()
        assert len(old) >= 20
        points = old.iloc[np.linspace(0, len(old) - 1, 20, dtype=int)]
        with Dataset(source_path(month), "r") as ds:
            snapshot = source_snapshot(ds, source_coordinates(ds)[row.ISO_TIME])
        lat_index = np.rint((points.LAT.to_numpy() + 90) / GRID_STEP_DEG).astype(int)
        lon_index = np.rint(points.LON.to_numpy() / GRID_STEP_DEG).astype(int) % N_LONGITUDE
        np.testing.assert_allclose(LATITUDE[lat_index], points.LAT, atol=2e-5, rtol=0)
        np.testing.assert_allclose((lon_index * GRID_STEP_DEG + 180) % 360 - 180, points.LON, atol=2e-5, rtol=0)
        raw = snapshot[lat_index, lon_index]
        np.testing.assert_allclose(raw, points.W500, atol=1e-7, rtol=2e-7)
        omega, seam = project_snapshot(snapshot, row)
        checks.append({"row_id": int(row.ROW_ID), "hemisphere": row.HEMISPHERE, "time_utc": row.ISO_TIME,
                       "legacy_cells_checked": len(points), "valid_target_cells": int(np.isfinite(omega).sum()),
                       "maximum_native_error_pa_s": float(np.max(np.abs(raw - points.W500.to_numpy()))),
                       "crosses_native_longitude_seam": seam})
    return {"same_center_and_extent_as_mswep": True, "verified_geometry_against_proj": True,
            "target_cells": N_CELLS, "record_checks": checks}


def project_month(task):
    month, records, script_hash = task
    source = source_path(month)
    details = source.stat()
    fingerprint = f"{script_hash}:{details.st_size}:{details.st_mtime_ns}\n{records.to_csv(index=False)}"
    fingerprint = hashlib.sha256(fingerprint.encode()).hexdigest()
    path = CACHE / f"{month}.npz"
    ids = records.ROW_ID.to_numpy()
    if path.exists():
        try:
            with np.load(path) as stored:
                if (stored["fingerprint"].item() == fingerprint and np.array_equal(stored["row_id"], ids)
                        and stored["omega"].shape == (len(records), N_CELLS)
                        and stored["seam"].shape == (len(records),)):
                    return month, len(records), True
        except (OSError, ValueError, KeyError):
            pass

    omega = np.empty((len(records), N_CELLS), dtype=np.float32)
    seam = np.zeros(len(records), dtype=bool)
    with Dataset(source, "r") as ds:
        index = source_coordinates(ds)
        for stamp, group in records.groupby("ISO_TIME", sort=True):
            snapshot = source_snapshot(ds, index[stamp])
            for row in group.itertuples():
                omega[row.Index], seam[row.Index] = project_snapshot(snapshot, row)
    temporary = path.with_name(f"{month}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, row_id=ids, omega=omega, seam=seam, fingerprint=fingerprint)
    temporary.replace(path)
    return month, len(records), False


def paired_means(windows, snapshots):
    pairs = np.zeros(N_CELLS, dtype=np.int32)
    totals = np.zeros((3, N_CELLS), dtype=np.float64)
    for row in windows.itertuples(index=False):
        start, end = snapshots[row.ROW_ID_S], snapshots[row.ROW_ID_E]
        valid = np.isfinite(start) & np.isfinite(end)
        pairs[valid] += 1
        totals[0, valid] += start[valid]
        totals[1, valid] += end[valid]
        totals[2, valid] += start[valid].astype(np.float64) - end[valid]
    means = np.divide(totals, pairs, out=np.full_like(totals, np.nan), where=pairs > 0)
    np.testing.assert_allclose(means[0] - means[1], means[2], rtol=0, atol=1e-12, equal_nan=True)
    grids = np.full((3, *MASK.shape), np.nan, dtype=np.float32)
    grids[:, MASK] = means
    counts = np.zeros(MASK.shape, dtype=np.int32)
    counts[MASK] = pairs
    return grids, counts


def write_result(fields, counts, stats):
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    temporary = RESULT.with_name(f"{RESULT.stem}.{os.getpid()}.tmp.nc")
    with Dataset(temporary, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("hemisphere", len(HEMISPHERES))
        for axis, positive in (("x", "to the right of TC motion"), ("y", "in the direction of TC motion")):
            ds.createDimension(axis, len(AXIS))
            coordinate = ds.createVariable(f"{axis}_km", "i4", (axis,))
            coordinate[:] = AXIS
            coordinate.units = "km"
            coordinate.comment = f"Positive {positive}"
        hemisphere = ds.createVariable("hemisphere", "i4", ("hemisphere",))
        hemisphere[:] = [1, -1]
        hemisphere.flag_values = np.array([1, -1], dtype=np.int32)
        hemisphere.flag_meanings = "northern southern"
        ds.createVariable("within_500_km", "i1", ("y", "x"))[:] = MASK.astype(np.int8)
        radius = ds.createVariable("radius_km", "f4", ("y", "x"))
        radius[:] = RADIUS
        radius.units = "km"
        dims = ("hemisphere", "y", "x")
        ds.createVariable("valid_paired_windows", "i4", dims)[:] = counts
        for name in ("n_windows", "n_storms"):
            ds.createVariable(name, "i4", ("hemisphere",))[:] = [stats[hem][name] for hem in HEMISPHERES]
        descriptions = {
            "omega500_start": "Mean 500-hPa omega at 0 h, positive for downward motion",
            "omega500_end": "Mean 500-hPa omega at 24 h, positive for downward motion",
            "minus_omega500_end_minus_start": "Change in -omega, 24 h minus 0 h; positive for enhanced ascent or reduced descent",
        }
        for index, (name, description) in enumerate(descriptions.items()):
            data = ds.createVariable(name, "f4", dims, fill_value=np.float32(np.nan))
            data[:] = fields[:, index]
            data.units = "Pa s-1"
            data.long_name = description
        ds.title = "ERA5 500-hPa vertical motion during open-ocean rapid weakening"
        ds.source_variable = "ECMWF table 128, parameter 135 at 50000 Pa"
        ds.source_cohort = str(MSWEP / "intermediate" / "windows.csv")
        ds.projection = "Storm-centered spherical azimuthal equidistant, aligned with TC motion"
        ds.earth_radius_km = EARTH_RADIUS_M / 1000
        ds.grid_spacing_km = STEP_KM
        ds.radius_limit_km = RADIUS_KM
        ds.start_relative_hour = 0
        ds.end_relative_hour = 24
        ds.method = "Bilinear on native ERA5 grid; equally weighted over paired valid RW windows in each target cell"
    temporary.replace(RESULT)


def composite(windows, endpoints, months):
    snapshots = {}
    seam_count = 0
    for month in months:
        with np.load(CACHE / f"{month}.npz") as stored:
            snapshots.update(zip(stored["row_id"], stored["omega"]))
            seam_count += int(stored["seam"].sum())
    assert set(snapshots) == set(endpoints.ROW_ID)
    fields, counts, stats = [], [], {}
    for hemisphere, group in windows.groupby("HEMISPHERE", sort=True):
        grids, pairs = paired_means(group, snapshots)
        diff, valid = grids[2, MASK], pairs[MASK]
        ordinary = group[["MOTION_SOURCE_S", "MOTION_SOURCE_E"]].eq("BASE_MOTION_VECTOR").all(axis=1)
        reference, _ = paired_means(group.loc[ordinary], snapshots)
        stats[hemisphere] = {
            "n_windows": len(group), "n_storms": int(group.SID.nunique()),
            "min_valid_pairs": int(valid.min()), "max_valid_pairs": int(valid.max()),
            "cells_with_full_coverage": int(np.count_nonzero(valid == len(group))),
            "min_delta_minus_omega_pa_s": float(np.nanmin(diff)), "max_delta_minus_omega_pa_s": float(np.nanmax(diff)),
            "p98_abs_delta_minus_omega_pa_s": float(np.nanpercentile(np.abs(diff), 98)),
            "windows_with_estimated_motion": int((~ordinary).sum()),
            "max_change_excluding_estimated_motion_pa_s": float(np.nanmax(np.abs(grids[2] - reference[2]))),
        }
        fields.append(grids)
        counts.append(pairs)
    write_result(np.stack(fields), np.stack(counts), stats)
    stats.update({"target_cells": N_CELLS, "unique_endpoints": len(snapshots), "windows": len(windows),
                  "monthly_caches": len(months), "projected_endpoints_crossing_native_longitude_seam": seam_count})
    return stats


def report(name, data):
    text = json.dumps(data, indent=2)
    (ROOT / "logs" / name).write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    windows, endpoints = read_cohort(INTERMEDIATE)
    if args.preflight:
        report("projection_preflight.json", preflight(endpoints))
        return

    CACHE.mkdir(parents=True, exist_ok=True)
    sources = (Path(__file__).read_bytes(), Path(__file__).with_name("prepare_windows.py").read_bytes())
    code_hash = hashlib.sha256(b"\n".join(sources)).hexdigest()
    tasks = [(month, group.reset_index(drop=True), code_hash) for month, group in
             endpoints.groupby(pd.to_datetime(endpoints.ISO_TIME).dt.strftime("%Y%m"), sort=True)]
    done = reused = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (_, count, cache_hit) in enumerate(pool.map(project_month, tasks), start=1):
            done += count
            reused += cache_hit
            if index % 25 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} months, {done}/{len(endpoints)} endpoints, {reused} reused", flush=True)
    report("composite_qc.json", composite(windows, endpoints, [month for month, _, _ in tasks]))


if __name__ == "__main__":
    main()
