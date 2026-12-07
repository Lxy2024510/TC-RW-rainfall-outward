"""Build storm-motion-relative changes in ERA5 500 hPa–PB mean convergence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from netCDF4 import Dataset, date2num
import numpy as np
import pandas as pd
from pyproj import CRS, Geod, Transformer
from scipy.interpolate import RegularGridInterpolator

from prepare_windows import PROJECT, ROOT, TABLES, W500, read_cohort, report

SOURCE = PROJECT / "Data/Raw/ERA5/PRESS_LEV_HOU"
LEGACY = PROJECT / "Data/Intermediate/ERA5/Convergence/FUHE_CONVERGENCE_LAYERS"
CACHE = TABLES / "projected"
RESULT = PROJECT / "Data/Figure_data/Revision/Motion_relative_clouds" / "ERA5_CONV_500PB_RW_MOTION_RELATIVE_COMPOSITES_25KM.nc"
LEVELS_HPA = np.array([500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000])
HEMISPHERES = ("NH", "SH")
RADIUS_KM, STEP_KM = 500, 25
EARTH_RADIUS_M = 6_371_000
AXIS = np.arange(-RADIUS_KM, RADIUS_KM + STEP_KM, STEP_KM, dtype=np.int32)
X, Y = np.meshgrid(AXIS, AXIS)
RADIUS = np.hypot(X, Y)
MASK = RADIUS <= RADIUS_KM
N_CELLS = int(MASK.sum())
GEOD = Geod(a=EARTH_RADIUS_M, b=EARTH_RADIUS_M)
NATIVE_STEP = 0.25
LATITUDE = np.arange(-90.0, 90.125, NATIVE_STEP)
LONGITUDE = np.arange(0, 360, NATIVE_STEP)
SP_TAG = "sp0"
DIV_TAGS = tuple(f"div{level}" for level in LEVELS_HPA)
TAGS = (SP_TAG, *DIV_TAGS)


@dataclass(frozen=True)
class Patch:
    latitude: np.ndarray
    longitude: np.ndarray
    rows: slice
    columns: np.ndarray
    targets: np.ndarray


def source_path(tag, month):
    return SOURCE / f"{tag}_1980_2025_nc" / f"{tag}_{month}.nc"


def open_sources(month, stamps, stack):
    files = {}
    dates = pd.DatetimeIndex(stamps).to_pydatetime().tolist()
    for tag in TAGS:
        ds = stack.enter_context(Dataset(source_path(tag, month), "r"))
        surface = tag == SP_TAG
        variable = ds["var134" if surface else "var155"]
        dimensions = ("time", "lat", "lon") if surface else ("time", "plev", "lat", "lon")
        if variable.dimensions != dimensions or int(variable.table) != 128:
            raise ValueError(f"Unexpected ERA5 parameter or dimensions in {ds.filepath()}")
        if not surface:
            np.testing.assert_array_equal(ds["plev"][:], [int(tag[3:]) * 100])
        np.testing.assert_array_equal(ds["lat"][:], LATITUDE[::-1])
        np.testing.assert_array_equal(ds["lon"][:], LONGITUDE)
        time = ds["time"]
        required = date2num(dates, time.units, getattr(time, "calendar", "standard"))
        available = np.asarray(time[:])
        if not np.all(np.diff(available) > 0):
            raise ValueError(f"Non-increasing time axis in {ds.filepath()}")
        index = available.searchsorted(required)
        if np.any(index >= len(available)) or not np.array_equal(available[index], required):
            raise ValueError(f"Missing exact ERA5 endpoint time in {ds.filepath()}")
        variable.set_var_chunk_cache(size=5 * 1024**2, nelems=17, preemption=1.0)
        files[tag] = variable, dict(zip(stamps, index))
    return files


def snapshot(source, stamp):
    field, times = source
    indices = (times[stamp], slice(None, None, -1), slice(None))
    if field.ndim == 4:
        indices = (indices[0], 0, *indices[1:])
    return np.ma.asarray(field[indices], dtype=np.float32).filled(np.nan)


def inverse_aeqd(lat, lon, motion, x=X[MASK], y=Y[MASK]):
    meters = 1000.0 * np.hypot(x, y)
    bearings = motion + np.degrees(np.arctan2(x, y))
    target_lon, target_lat, _ = GEOD.fwd(np.full_like(meters, lon), np.full_like(meters, lat), bearings, meters)
    return target_lat, lon + (target_lon - lon + 180.0) % 360.0 - 180.0


def interpolation_patch(row):
    lat, lon = inverse_aeqd(row.USA_LAT, row.USA_LON, row.MOTION_AZIMUTH_DEG)
    start = np.searchsorted(LATITUDE, lat.min(), side="right") - 1
    stop = np.searchsorted(LATITUDE, lat.max(), side="left") + 1
    columns = np.arange(int(np.floor(lon.min() / NATIVE_STEP)), int(np.ceil(lon.max() / NATIVE_STEP)) + 1)
    return Patch(LATITUDE[start:stop], columns * NATIVE_STEP, slice(start, stop),
                 columns % len(LONGITUDE), np.column_stack((lat, lon)))


def pressure_weighted_convergence(divergence, pressure_pa):
    """Apply the archived 500–PB trapezoidal average at native grid cells."""
    valid_pressure = np.isfinite(pressure_pa) & (pressure_pa >= LEVELS_HPA[0] * 100)
    intervals = np.diff(LEVELS_HPA)[:, None, None]
    active = valid_pressure & (pressure_pa >= LEVELS_HPA[1:, None, None] * 100)
    depth = np.sum(np.where(active, intervals, 0), axis=0)
    midpoint = (divergence[:-1].astype(np.float64) + divergence[1:]) / 2
    total = np.sum(np.where(active, midpoint * intervals, 0), axis=0)
    weighted = np.divide(-total, depth, out=np.full(pressure_pa.shape, np.nan), where=depth > 0)
    pb = np.where(valid_pressure, LEVELS_HPA[0] + depth, np.nan)
    return weighted, pb


def calculate_native_fields(sources, stamp, patches):
    ps = snapshot(sources[SP_TAG], stamp)
    pressure = [ps[patch.rows, patch.columns] for patch in patches]
    profiles = [np.full((len(LEVELS_HPA), *field.shape), np.nan, dtype=np.float32) for field in pressure]
    for index, (level, tag) in enumerate(zip(LEVELS_HPA, DIV_TAGS)):
        needed = [np.any(field >= level * 100) for field in pressure]
        if not any(needed):
            break
        divergence = snapshot(sources[tag], stamp)
        for patch, target, required in zip(patches, profiles, needed):
            if required:
                target[index] = divergence[patch.rows, patch.columns]
    return [pressure_weighted_convergence(profile, ps) for profile, ps in zip(profiles, pressure)]


def project(patch, native):
    interpolator = RegularGridInterpolator((patch.latitude, patch.longitude), native, bounds_error=True)
    return interpolator(patch.targets).astype(np.float32)


def verify_geometry():
    reference = W500 / "results" / "ERA5_W500_RW_MOTION_RELATIVE_COMPOSITES_25KM.nc"
    with Dataset(reference) as ds:
        assert ds.grid_spacing_km == STEP_KM
        np.testing.assert_array_equal(ds["x_km"][:], AXIS)
        np.testing.assert_array_equal(ds["y_km"][:], AXIS)
        np.testing.assert_array_equal(ds["within_500_km"][:], MASK)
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


def verify_vertical_average():
    # A linear profile integrates exactly by trapezoids. Missing values below PB are irrelevant.
    profiles = np.broadcast_to(LEVELS_HPA[:, None, None] * 1e-8, (len(LEVELS_HPA), 1, 5)).copy()
    profiles[-1, 0, 1] = np.nan
    profiles[5, 0, 2] = np.nan
    ps = np.array([[101000., 99900., 99900., 50000., np.nan]])
    weighted, pb = pressure_weighted_convergence(profiles, ps)
    np.testing.assert_array_equal(pb, [[1000., 975., 975., 500., np.nan]])
    np.testing.assert_allclose(weighted, [[-7.5e-6, -7.375e-6, np.nan, np.nan, np.nan]], atol=1e-15)


def preflight(endpoints):
    verify_geometry()
    verify_vertical_average()
    chosen = [endpoints.loc[endpoints.USA_LON.abs().nlargest(2).index]]
    for _, group in endpoints.groupby("HEMISPHERE"):
        chosen.append(group.sort_values("ISO_TIME").iloc[[0, -1]])
        chosen.append(group.loc[[group.MOTION_SPEED_MS.idxmin()]])
    checks = []
    for row in pd.concat(chosen).drop_duplicates("ROW_ID").itertuples(index=False):
        tag = row.RAIN_TIME_ID
        month = pd.Timestamp(row.ISO_TIME).strftime("%Y%m")
        path = LEGACY / tag[:4] / f"row_{row.ROW_ID:09d}_{tag}.csv.gz"
        prior = pd.read_csv(path, usecols=["LAT", "LON", "PB_HPA", "CONV_WEIGHTED_500_PB"])
        patch = interpolation_patch(row)
        with ExitStack() as stack:
            sources = open_sources(month, [row.ISO_TIME], stack)
            (native, pb), = calculate_native_fields(sources, row.ISO_TIME, [patch])
        lon = row.USA_LON + (prior.LON - row.USA_LON + 180.0) % 360.0 - 180.0
        shared = prior.LAT.between(patch.latitude[0], patch.latitude[-1]) & lon.between(patch.longitude[0], patch.longitude[-1])
        iy = np.rint((prior.LAT[shared].to_numpy() - patch.latitude[0]) / NATIVE_STEP).astype(int)
        ix = np.rint((lon[shared].to_numpy() - patch.longitude[0]) / NATIVE_STEP).astype(int)
        old = prior.loc[shared, "CONV_WEIGHTED_500_PB"].to_numpy()
        assert len(old) >= 100
        np.testing.assert_allclose(patch.latitude[iy], prior.LAT[shared], atol=2e-5, rtol=0)
        np.testing.assert_allclose(patch.longitude[ix], lon[shared], atol=2e-5, rtol=0)
        np.testing.assert_allclose(pb[iy, ix], prior.PB_HPA[shared], atol=0, rtol=0, equal_nan=True)
        np.testing.assert_allclose(native[iy, ix], old, atol=2e-12, rtol=2e-7, equal_nan=True)
        checks.append({"row_id": int(row.ROW_ID), "hemisphere": row.HEMISPHERE, "time_utc": row.ISO_TIME,
                       "legacy_cells_checked": len(old), "maximum_native_error_s1": float(np.nanmax(np.abs(native[iy, ix] - old))),
                       "valid_target_cells": int(np.isfinite(project(patch, native)).sum())})
    return {"target_grid_matches_w500": True, "geometry_verified_against_proj": True,
            "verified_analytic_profiles": True, "target_cells": N_CELLS, "record_checks": checks}


def project_month(task):
    month, records, code_hash = task
    sources = [(tag, source_path(tag, month).stat()) for tag in TAGS]
    source_versions = [(tag, stat.st_size, stat.st_mtime_ns) for tag, stat in sources]
    fingerprint = hashlib.sha256(f"{code_hash}:{source_versions}\n{records.to_csv(index=False)}".encode()).hexdigest()
    path = CACHE / f"{month}.npz"
    ids = records.ROW_ID.to_numpy()
    if path.exists():
        try:
            with np.load(path) as stored:
                if (stored["fingerprint"].item() == fingerprint and np.array_equal(stored["row_id"], ids)
                        and stored["convergence"].shape == (len(records), N_CELLS)
                        and stored["pb_counts"].shape == (len(records), len(LEVELS_HPA))):
                    return month, len(records), True
        except (OSError, ValueError, KeyError):
            pass

    values = np.empty((len(records), N_CELLS), dtype=np.float32)
    pb_counts = np.zeros((len(records), len(LEVELS_HPA)), dtype=np.int32)
    groups = records.groupby("ISO_TIME", sort=True)
    with ExitStack() as stack:
        datasets = open_sources(month, list(groups.groups), stack)
        for stamp, group in groups:
            rows = list(group.itertuples())
            patches = [interpolation_patch(row) for row in rows]
            for row, patch, (native, pb) in zip(rows, patches, calculate_native_fields(datasets, stamp, patches)):
                values[row.Index] = project(patch, native)
                if not np.isfinite(values[row.Index]).any():
                    raise ValueError(f"No valid 500–PB convergence for ROW_ID {row.ROW_ID}")
                # PB statistics count native cells in the 500 km circle, excluding the interpolation halo.
                lon, lat = np.meshgrid(patch.longitude, patch.latitude)
                _, _, distance = GEOD.inv(np.full_like(lon, row.USA_LON), np.full_like(lat, row.USA_LAT), lon, lat)
                selected = pb[distance <= RADIUS_KM * 1000]
                pb_counts[row.Index] = np.count_nonzero(selected[:, None] == LEVELS_HPA, axis=0)
    temporary = path.with_name(f"{month}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, row_id=ids, convergence=values, pb_counts=pb_counts, fingerprint=fingerprint)
    temporary.replace(path)
    return month, len(records), False


def aggregate(windows, snapshots):
    pairs = np.zeros(N_CELLS, dtype=np.int32)
    totals = np.zeros((3, N_CELLS), dtype=np.float64)
    for row in windows.itertuples(index=False):
        start, end = snapshots[row.ROW_ID_S], snapshots[row.ROW_ID_E]
        valid = np.isfinite(start) & np.isfinite(end)
        pairs[valid] += 1
        totals[0, valid] += start[valid]
        totals[1, valid] += end[valid]
        totals[2, valid] += end[valid].astype(np.float64) - start[valid]
    means = np.divide(totals, pairs, out=np.full_like(totals, np.nan), where=pairs > 0)
    np.testing.assert_allclose(means[1] - means[0], means[2], atol=1e-15, rtol=0, equal_nan=True)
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
        for axis, direction in (("x", "to the right of TC motion"), ("y", "in the direction of TC motion")):
            ds.createDimension(axis, len(AXIS))
            coordinate = ds.createVariable(f"{axis}_km", "i4", (axis,))
            coordinate[:] = AXIS
            coordinate.units = "km"
            coordinate.comment = f"Positive {direction}"
        hemisphere = ds.createVariable("hemisphere", "i4", ("hemisphere",))
        hemisphere[:] = [1, -1]
        hemisphere.flag_values = np.array([1, -1], dtype=np.int32)
        hemisphere.flag_meanings = "northern southern"
        ds.createVariable("within_500_km", "i1", ("y", "x"))[:] = MASK.astype(np.int8)
        dims = ("hemisphere", "y", "x")
        ds.createVariable("valid_paired_windows", "i4", dims)[:] = counts
        for name in ("n_windows", "n_storms"):
            ds.createVariable(name, "i4", ("hemisphere",))[:] = [stats[hem][name] for hem in HEMISPHERES]
        for index, (name, description) in enumerate((
            ("convergence_500pb_start", "Mean 500 hPa–PB convergence at 0 h"),
            ("convergence_500pb_end", "Mean 500 hPa–PB convergence at 24 h"),
            ("convergence_500pb_end_minus_start", "Change from 0 h to 24 h in 500 hPa–PB convergence"),
        )):
            var = ds.createVariable(name, "f4", dims, fill_value=np.float32(np.nan))
            var[:] = fields[:, index]
            var.units = "s-1"
            var.long_name = description
        ds.title = "ERA5 500 hPa–PB convergence during open-ocean rapid weakening"
        ds.vertical_definition = "Trapezoidal pressure-weighted mean of minus divergence from 500 hPa to deepest level at or above surface. PB-to-surface remainder excluded."
        ds.projection = "Storm-centered spherical azimuthal equidistant, aligned with TC motion"
        ds.earth_radius_km = EARTH_RADIUS_M / 1000
        ds.grid_spacing_km = STEP_KM
        ds.radius_limit_km = RADIUS_KM
        ds.start_relative_hour = 0
        ds.end_relative_hour = 24
        ds.sign_convention = "Convergence is positive; positive change indicates enhanced convergence or reduced divergence."
        ds.method = "Compute layer means on native ERA5 grid, bilinearly interpolate, difference per window and average paired cells with equal window weights."
        ds.source_cohort = str(W500 / "intermediate" / "windows.csv")
    temporary.replace(RESULT)


def composite(windows, endpoints, months):
    snapshots, pb = {}, {}
    for month in months:
        with np.load(CACHE / f"{month}.npz") as stored:
            ids = stored["row_id"]
            snapshots.update(zip(ids, stored["convergence"]))
            pb.update(zip(ids, stored["pb_counts"]))
    assert set(snapshots) == set(endpoints.ROW_ID)
    fields, counts, stats = [], [], {}
    for hemisphere, group in windows.groupby("HEMISPHERE", sort=True):
        grids, pairs = aggregate(group, snapshots)
        diff, valid = grids[2, MASK], pairs[MASK]
        ordinary = group[["MOTION_SOURCE_S", "MOTION_SOURCE_E"]].eq("BASE_MOTION_VECTOR").all(axis=1)
        reference, _ = aggregate(group.loc[ordinary], snapshots)
        endpoint_pb = [pb[row_id] for row_id in endpoints.loc[endpoints.HEMISPHERE.eq(hemisphere), "ROW_ID"]]
        stats[hemisphere] = {
            "n_windows": len(group), "n_storms": int(group.SID.nunique()),
            "min_valid_pairs": int(valid.min()), "max_valid_pairs": int(valid.max()),
            "cells_with_full_coverage": int(np.count_nonzero(valid == len(group))),
            "min_change_s1": float(np.nanmin(diff)), "max_change_s1": float(np.nanmax(diff)),
            "p98_abs_change_s1": float(np.nanpercentile(np.abs(diff), 98)),
            "native_pb_hpa_grid_counts": {str(level): int(count) for level, count in zip(LEVELS_HPA, np.sum(endpoint_pb, axis=0)) if count},
            "windows_with_estimated_motion": int((~ordinary).sum()),
            "max_change_excluding_estimated_motion_s1": float(np.nanmax(np.abs(grids[2] - reference[2]))),
        }
        fields.append(grids)
        counts.append(pairs)
    write_result(np.stack(fields), np.stack(counts), stats)
    stats.update({"target_cells": N_CELLS, "unique_endpoints": len(snapshots), "windows": len(windows),
                  "monthly_caches": len(months)})
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    windows, endpoints = read_cohort()
    if args.preflight:
        report("projection_preflight.json", preflight(endpoints))
        return

    CACHE.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    groups = endpoints.groupby(pd.to_datetime(endpoints.ISO_TIME).dt.strftime("%Y%m"), sort=True)
    tasks = [(month, group.reset_index(drop=True), code_hash) for month, group in groups]
    done = reused = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (_, count, cache_hit) in enumerate(pool.map(project_month, tasks), start=1):
            done += count
            reused += cache_hit
            if index % 10 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} months, {done}/{len(endpoints)} endpoints, {reused} cache hits", flush=True)
    report("composite_qc.json", composite(windows, endpoints, [month for month, _, _ in tasks]))


if __name__ == "__main__":
    main()
