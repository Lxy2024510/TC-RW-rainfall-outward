"""Build storm-motion-relative MSWEP composites using paired RW endpoints."""
import argparse
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from netCDF4 import Dataset, num2date
import numpy as np
import pandas as pd
from pyproj import CRS, Geod, Transformer
from scipy.interpolate import RegularGridInterpolator

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "Data/Intermediate/Revision/Motion_relative/MSWEP"
SOURCE = PROJECT / "Data/Raw/MSWEP"
REFERENCE = PROJECT / "Data/Intermediate/MSWEP"
CACHE = ROOT / "intermediate" / "projected"
RESULT = PROJECT / "Data/Figure_data/Revision/Motion_relative_clouds" / "MSWEP_RW_MOTION_RELATIVE_COMPOSITES.nc"
EARTH_RADIUS_KM = 6371
RADIUS_KM, STEP_KM = 500, 10
AXIS = np.arange(-RADIUS_KM, RADIUS_KM + STEP_KM, STEP_KM, dtype=np.int32)
X, Y = np.meshgrid(AXIS, AXIS)
RADIUS = np.hypot(X, Y)
MASK = RADIUS <= RADIUS_KM
N_CELLS = int(MASK.sum())
GEOD = Geod(a=EARTH_RADIUS_KM * 1000, b=EARTH_RADIUS_KM * 1000)
HEMISPHERES = ("NH", "SH")
PLOT_FIELDS = ("rain_start", "rain_end", "rain_end_minus_start")


def unwrap(lon, center):
    return center + (np.asarray(lon) - center + 180.) % 360. - 180.


def inverse_aeqd(lat, lon, motion, x=X[MASK], y=Y[MASK]):
    """Inverse AEQD after defining +y along motion and +x to its right."""
    meters = 1000. * np.hypot(x, y)
    bearing = motion + np.degrees(np.arctan2(x, y))
    out_lon, out_lat, _ = GEOD.fwd(np.full(meters.shape, lon), np.full(meters.shape, lat), bearing, meters)
    return out_lat, unwrap(out_lon, lon)


def bracketing_slice(axis, targets):
    lower, upper = targets.min(), targets.max()
    assert axis[0] <= lower <= upper <= axis[-1], "Targets outside the native grid."
    return slice(max(0, np.searchsorted(axis, lower, side="right") - 1),
                 min(len(axis), np.searchsorted(axis, upper, side="left") + 1))


def source_patch(ds, target_lat, target_lon, center_lon):
    native_lat = np.asarray(ds["lat"][:], dtype=np.float64)
    native_lon = np.asarray(ds["lon"][:], dtype=np.float64)
    reverse_lat = native_lat[0] > native_lat[-1]
    lat = native_lat[::-1] if reverse_lat else native_lat
    assert np.all(np.diff(lat) > 0) and np.all(np.diff(native_lon) > 0)
    rows = bracketing_slice(lat, target_lat)
    file_rows = slice(len(lat) - rows.stop, len(lat) - rows.start) if reverse_lat else rows

    local_lon = unwrap(native_lon, center_lon)
    order = np.argsort(local_lon)
    cols = order[bracketing_slice(local_lon[order], target_lon)]
    # At the date line the locally adjacent columns are in two on-disk slices.
    pieces = np.split(cols, np.flatnonzero(np.diff(cols) != 1) + 1)
    field = ds["precipitation"]
    slabs = [
        np.ma.asarray(field[0, file_rows, int(part[0]):int(part[-1]) + 1], dtype=np.float64).filled(np.nan)
        for part in pieces
    ]
    values = np.concatenate(slabs, axis=1) if len(slabs) > 1 else slabs[0]
    if reverse_lat:
        values = values[::-1]
    assert values.shape == (rows.stop - rows.start, len(cols))
    return lat[rows], local_lon[cols], values, len(pieces) > 1


def source_file(tag):
    return SOURCE / tag[:4] / f"{tag}.nc"


def verify_source(ds, tag):
    time = ds["time"]
    assert time.shape == (1,) and ds["precipitation"].dimensions == ("time", "lat", "lon")
    date = num2date(time[0], time.units, getattr(time, "calendar", "standard"))
    assert date.strftime("%Y%j.%H") == tag and (date.minute, date.second) == (0, 0), (tag, date)
    units = getattr(ds["precipitation"], "units", "").strip().lower()
    assert units in {"mm", "mm 3h-1", "mm/3h", "mm/3hr", "mm/3hours", "mm/3hour"}, units


def sample_endpoint(ds, row):
    lat, lon = inverse_aeqd(row.USA_LAT, row.USA_LON, row.MOTION_AZIMUTH_DEG)
    ys, xs, values, seam = source_patch(ds, lat, lon, row.USA_LON)
    interpolator = RegularGridInterpolator((ys, xs), values, bounds_error=True)
    rain = interpolator(np.column_stack((lat, lon)))
    finite = rain[np.isfinite(rain)]
    assert len(finite) and (finite >= 0).all(), (row.ROW_ID, row.RAIN_TIME_ID)
    return rain.astype(np.float32), seam


def verify_geometry():
    x = np.array([0., 0., 300., -300., 353.553390593, 0.])
    y = np.array([0., 500., 0., 0., 353.553390593, -500.])
    geographic = CRS.from_proj4("+proj=longlat +R=6371000 +no_defs")
    for lat, lon, motion in [(15, 179.9, 90), (-30, -179.9, 260), (40, 150, 0)]:
        point_lat, point_lon = inverse_aeqd(lat, lon, motion, x, y)
        local = CRS.from_proj4(f"+proj=aeqd +R=6371000 +lat_0={lat} +lon_0={lon} +units=m")
        east, north = Transformer.from_crs(geographic, local, always_xy=True).transform(point_lon, point_lat)
        angle = np.radians(motion)
        np.testing.assert_allclose(east / 1000, x * np.cos(angle) + y * np.sin(angle), atol=1e-8)
        np.testing.assert_allclose(north / 1000, y * np.cos(angle) - x * np.sin(angle), atol=1e-8)


def preflight(endpoints):
    verify_geometry()
    chosen = [endpoints.loc[endpoints.USA_LON.abs().nlargest(3).index]]
    for _, group in endpoints.groupby("HEMISPHERE"):
        chosen.append(group.sort_values("ISO_TIME").iloc[[0, -1]])
        chosen.append(group.loc[[group.MOTION_SPEED_MS.idxmin()]])
    samples = pd.concat(chosen).drop_duplicates("ROW_ID")
    checks = []
    for row in samples.itertuples(index=False):
        tag = row.RAIN_TIME_ID
        filename = REFERENCE / tag[:4] / f"row_{row.ROW_ID:09d}_{tag}.csv.gz"
        original = pd.read_csv(filename, usecols=["LAT", "LON", "PRECIP_3H"]).dropna()
        assert len(original) >= 20
        points = original.iloc[np.linspace(0, len(original) - 1, 20, dtype=int)]
        longitude = unwrap(points.LON, row.USA_LON)
        with Dataset(source_file(tag)) as ds:
            verify_source(ds, tag)
            rain, seam = sample_endpoint(ds, row)
            ys, xs, values, _ = source_patch(ds, points.LAT.to_numpy(), longitude, row.USA_LON)
            iy = np.abs(ys[:, None] - points.LAT.to_numpy()).argmin(axis=0)
            ix = np.abs(xs[:, None] - longitude).argmin(axis=0)
            np.testing.assert_allclose(ys[iy], points.LAT, atol=2e-5, rtol=0)
            np.testing.assert_allclose(xs[ix], longitude, atol=2e-5, rtol=0)
            # The archived CSV stores native fields at float32 precision.
            np.testing.assert_allclose(values[iy, ix], points.PRECIP_3H, atol=1e-7, rtol=2e-7)
            max_error = float(np.max(np.abs(values[iy, ix] - points.PRECIP_3H.to_numpy())))
        checks.append({"row_id": row.ROW_ID, "time_id": tag, "hemisphere": row.HEMISPHERE,
                       "source_cells_verified": len(points), "crosses_date_line": bool(seam),
                       "valid_projected_cells": int(np.isfinite(rain).sum()),
                       "maximum_native_check_error_mm_3h": max_error})
    return {"geometry_verified_against_PROJ": True, "record_checks": checks, "target_cells": N_CELLS}


def cache_year(task):
    year, records, script_sha = task
    path = CACHE / f"{year}.npz"
    sources = [(tag, source_file(tag).stat().st_mtime_ns) for tag in records.RAIN_TIME_ID.unique()]
    signature = hashlib.sha256((records.to_csv(index=False) + str(sources) + script_sha).encode()).hexdigest()
    if path.exists():
        try:
            with np.load(path) as stored:
                if stored["signature"].item() == signature:
                    assert np.array_equal(stored["rows"], records.ROW_ID)
                    return year, len(records), "reused"
        except (OSError, KeyError, ValueError, AssertionError):
            pass

    samples = np.empty((len(records), N_CELLS), dtype=np.float32)
    seams = np.zeros(len(records), dtype=bool)
    for tag, group in records.groupby("RAIN_TIME_ID", sort=False):
        with Dataset(source_file(tag)) as ds:
            verify_source(ds, tag)
            for row in group.itertuples():
                samples[row.Index], seams[row.Index] = sample_endpoint(ds, row)
    temporary = CACHE / f"{year}.{os.getpid()}.tmp.npz"
    np.savez_compressed(temporary, rows=records.ROW_ID.to_numpy(), rain=samples, seams=seams,
                        signature=signature)
    temporary.replace(path)
    return year, len(records), "calculated"


def aggregate(windows, atlas):
    paired = np.zeros(N_CELLS, dtype=np.int32)
    total = np.zeros((3, N_CELLS), dtype=np.float64)
    for row in windows.itertuples(index=False):
        start, end = atlas[row.ROW_ID_S], atlas[row.ROW_ID_E]
        valid = np.isfinite(start) & np.isfinite(end)
        paired[valid] += 1
        total[0, valid] += start[valid]
        total[1, valid] += end[valid]
        total[2, valid] += end[valid].astype(np.float64) - start[valid]
    avg = np.divide(total, paired, out=np.full_like(total, np.nan), where=paired > 0)
    np.testing.assert_allclose(avg[1] - avg[0], avg[2], atol=1e-12, rtol=0, equal_nan=True)
    fields = np.full((3, *X.shape), np.nan, dtype=np.float32)
    fields[:, MASK] = avg
    counts = np.zeros(X.shape, dtype=np.int32)
    counts[MASK] = paired
    stats = {"windows": len(windows), "unique_sid": windows.SID.nunique(),
             "minimum_valid_pairs_per_cell": int(paired.min()), "maximum_valid_pairs_per_cell": int(paired.max()),
             "cells_with_full_coverage": int(np.count_nonzero(paired == len(windows))),
             "min_difference_mm_3h": float(np.nanmin(avg[2])),
             "max_difference_mm_3h": float(np.nanmax(avg[2]))}
    return fields, counts, stats


def write_result(fields, counts, stats):
    temporary = RESULT.with_name(f"{RESULT.stem}.{os.getpid()}.tmp.nc")
    with Dataset(temporary, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("hemisphere", 2)
        ds.createDimension("x", len(AXIS))
        ds.createDimension("y", len(AXIS))
        hemi = ds.createVariable("hemisphere", "i4", ("hemisphere",))
        hemi[:] = [1, -1]
        hemi.flag_values = np.array([1, -1], dtype="i4")
        hemi.flag_meanings = "northern southern"
        for axis, positive in [("x", "to the right of TC motion"), ("y", "in the direction of TC motion")]:
            coordinate = ds.createVariable(axis + "_km", "i4", (axis,))
            coordinate[:] = AXIS
            coordinate.units = "km"
            coordinate.comment = f"Positive {positive}"
        ds.createVariable("within_500_km", "i1", ("y", "x"))[:] = MASK.astype("i1")
        ds.createVariable("radius_km", "f4", ("y", "x"))[:] = RADIUS
        ds["radius_km"].units = "km"
        dims = ("hemisphere", "y", "x")
        ds.createVariable("valid_paired_windows", "i4", dims)[:] = counts
        ds.createVariable("n_windows", "i4", ("hemisphere",))[:] = [stats[h]["windows"] for h in HEMISPHERES]
        ds.createVariable("n_storms", "i4", ("hemisphere",))[:] = [stats[h]["unique_sid"] for h in HEMISPHERES]
        for i, field in enumerate(PLOT_FIELDS):
            var = ds.createVariable(field, "f4", dims, fill_value=np.float32(np.nan))
            var[:] = fields[:, i]
            var.units = "mm"
            var.comment = "3-hour precipitation; equally weighted per valid RW window"
        ds.title = "Motion-relative MSWEP precipitation for open-ocean rapid weakening"
        ds.projection = "Storm-centered spherical azimuthal equidistant, aligned with TC motion"
        ds.earth_radius_km = EARTH_RADIUS_KM
        ds.grid_spacing_km = STEP_KM
        ds.radius_limit_km = RADIUS_KM
        ds.start_relative_hour = 0
        ds.end_relative_hour = 24
        ds.precipitation_filter = "None; zeros retained"
        ds.motion_source = "BASE u_speed_ms and v_speed_ms; nearest distinct bracketing fixes for stationary endpoints"
        ds.source_windows = "Archived open-ocean non-ET RW from the 700PB R200-R500 analysis"
        ds.sampling = "Bilinear interpolation on the native MSWEP latitude-longitude grid"
    temporary.replace(RESULT)


def composite(windows, endpoints, years):
    atlas, seam = {}, 0
    for year in years:
        with np.load(CACHE / f"{year}.npz") as stored:
            atlas.update(zip(stored["rows"], stored["rain"]))
            seam += int(stored["seams"].sum())
    assert set(atlas) == set(endpoints.ROW_ID)
    fields, counts, stats = [], [], {}
    for hemi in HEMISPHERES:
        selected = windows.loc[windows.HEMISPHERE.eq(hemi)]
        panel, paired, summary = aggregate(selected, atlas)
        ordinary = selected[["MOTION_SOURCE_S", "MOTION_SOURCE_E"]].eq("BASE_MOTION_VECTOR").all(axis=1)
        if not ordinary.all():
            without_stationary, _, _ = aggregate(selected.loc[ordinary], atlas)
            summary["windows_with_estimated_direction"] = int((~ordinary).sum())
            summary["max_change_in_difference_if_excluded_mm_3h"] = float(
                np.nanmax(np.abs(panel[2] - without_stationary[2])))
        fields.append(panel)
        counts.append(paired)
        stats[hemi] = summary
    write_result(np.stack(fields), np.stack(counts), stats)
    stats["total_windows"] = len(windows)
    stats["unique_endpoints"] = len(endpoints)
    stats["endpoint_grids_crossing_date_line"] = seam
    stats["cells_inside_500_km"] = N_CELLS
    return stats


def report(filename, data):
    text = json.dumps(data, indent=2)
    (ROOT / "logs" / filename).write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    endpoints = pd.read_csv(ROOT / "intermediate" / "endpoints.csv", dtype={"RAIN_TIME_ID": str})
    if args.preflight:
        report("projection_preflight.json", preflight(endpoints))
        return
    windows = pd.read_csv(ROOT / "intermediate" / "windows.csv")
    assert len(windows) == 1787 and windows.SID.nunique() == 421
    assert endpoints.ROW_ID.is_unique and set(endpoints.ROW_ID) == set(windows.ROW_ID_S) | set(windows.ROW_ID_E)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    tasks = [(year, group.reset_index(drop=True), script_sha)
             for year, group in endpoints.groupby(endpoints.ISO_TIME.str[:4])]
    completed = 0
    with Pool(args.workers) as pool:
        for year, n, status in pool.imap_unordered(cache_year, tasks):
            completed += n
            print(f"{year} {status}: {completed}/{len(endpoints)} endpoints", flush=True)
    report("composite_qc.json", composite(windows, endpoints, [year for year, *_ in tasks]))


if __name__ == "__main__":
    main()
