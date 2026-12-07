"""Compare the archived Fig. 2a distance rule with an 850 hPa vorticity mask."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from netCDF4 import Dataset, num2date
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "Data/Processed/Revision/MSWEP_Vorticity/Open_ocean"
INTERMEDIATE = ROOT / "intermediate"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
CLEANED = PROJECT / "Data/Processed/MSWEP/Windows/24H/PRE_DATA_IBT_1982_2024_MSWEP_TH30_24H_SLIDING_ET_CLEANED.csv"
REFERENCE = PROJECT / "Data/Processed/MSWEP_BOOTSTRAP_RESULTS/TH30/PRE_DATA_IBT_1982_2024_MSWEP_TH30_OPEN_OCEAN_AREA_BOOTSTRAP_TABLE.csv"
COHORT = PROJECT / "Data/Intermediate/Revision/Motion_relative/MSWEP/intermediate"
RAIN_GRID = PROJECT / "Data/Intermediate/MSWEP"
VORTICITY = PROJECT / "Data/Raw/ERA5/pressure_levels/relative_vorticity/3h_Average"
KEYS = ["SID", "ROW_ID_S", "ROW_ID_E"]
ZONES = ("0_200", "200_500")
METHODS = ("distance", "distance_vorticity")
PHASES = ("S", "E")
THRESHOLD = np.float32(1e-5)
LATITUDE = np.arange(90.0, -90.125, -0.25)
LONGITUDE = np.arange(0.0, 360.0, 0.25)


@dataclass(frozen=True)
class HeavyRain:
    latitude: np.ndarray
    longitude: np.ndarray
    distance: np.ndarray
    area: np.ndarray


def save_report(name, values):
    text = json.dumps(values, indent=2)
    (LOGS / name).write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def area_field(zone, phase):
    return f"MSWEP_AREA_30_{zone}_{phase}"


def load_inputs():
    selection = ["CAL_DIST_REAL_S", "CAL_DIST_REAL_E", "COUNT_ET_24H", "DIFF_USA_WIND"]
    areas = [area_field(zone, phase) for zone in ZONES for phase in PHASES]
    diffs = [f"DIFF_MSWEP_AREA_30_{zone}" for zone in ZONES]
    tags = [f"RAIN_TIME_ID_{phase}" for phase in PHASES]
    data = pd.read_csv(CLEANED, usecols=KEYS + selection + areas + diffs + tags,
                       dtype={name: str for name in tags})
    wanted = (data.CAL_DIST_REAL_S.gt(500) & data.CAL_DIST_REAL_E.gt(500)
              & data.COUNT_ET_24H.eq(0) & data.DIFF_USA_WIND.le(-30))
    windows = data.loc[wanted].reset_index(drop=True)
    reference_keys = pd.read_csv(COHORT / "windows.csv", usecols=KEYS)
    compare = windows[KEYS].merge(reference_keys, how="outer", validate="one_to_one", indicator=True)
    assert len(data) == 86471 and len(windows) == 1787 and windows.SID.nunique() == 421
    assert compare._merge.eq("both").all()

    endpoints = pd.read_csv(COHORT / "endpoints.csv", dtype={"RAIN_TIME_ID": str})
    assert endpoints.ROW_ID.is_unique and len(endpoints) == 3415
    assert set(endpoints.ROW_ID) == set(windows.ROW_ID_S) | set(windows.ROW_ID_E)
    for phase in PHASES:
        match = endpoints.set_index("ROW_ID").loc[windows[f"ROW_ID_{phase}"]]
        np.testing.assert_array_equal(match.RAIN_TIME_ID, windows[f"RAIN_TIME_ID_{phase}"])
    benchmark = pd.read_csv(REFERENCE)
    benchmark = benchmark.loc[benchmark.INTENSITY_GROUP_CODE.eq("LE_5TH")].set_index("DISTANCE_ZONE").loc[list(ZONES)]
    assert benchmark.COMMON_VALID_WINDOW_COUNT.eq(len(windows)).all()
    assert benchmark.BOOTSTRAP_UNIT.eq("24-hour window").all()
    assert benchmark.BOOTSTRAP_COUNT.eq(5000).all() and benchmark.RANDOM_SEED.nunique() == 1
    windows.to_csv(INTERMEDIATE / "FIG2A_RW_WINDOWS.csv", index=False)
    endpoints.to_csv(INTERMEDIATE / "FIG2A_RW_ENDPOINTS.csv", index=False)
    return windows, endpoints, benchmark


def load_rain(row):
    tag = row.RAIN_TIME_ID
    path = RAIN_GRID / tag[:4] / f"row_{row.ROW_ID:09d}_{tag}.csv.gz"
    names = ["LAT", "LON", "DIST_KM", "AREA_KM2", "PRECIP_3H"]
    source = pd.read_csv(path, usecols=names, dtype={name: np.float32 for name in names})
    heavy = source.loc[source.PRECIP_3H.ge(30), names[:-1]].to_numpy()
    if not np.isfinite(heavy).all() or (heavy[:, 3] <= 0).any():
        raise ValueError(f"Invalid heavy-rain grid cells in {path}")
    return HeavyRain(*heavy.T)


def vorticity_source(month, dataset):
    variable = dataset["vo"]
    if int(variable.GRIB_paramId) != 138 or variable.units != "s**-1":
        raise ValueError(f"Unexpected vorticity parameter or units in {dataset.filepath()}")
    if variable.dimensions == ("time", "pressure_level", "latitude", "longitude"):
        np.testing.assert_array_equal(dataset["pressure_level"][:], [850.])
        assert dataset["pressure_level"].units == "hPa"
    elif variable.dimensions == ("time", "latitude", "longitude"):
        with Dataset(VORTICITY.parent / "hourly" / f"vorticity_{month}.nc") as source:
            np.testing.assert_array_equal(source["pressure_level"][:], [850.])
            assert source["pressure_level"].units == "hPa" and int(source["vo"].GRIB_paramId) == 138
    else:
        raise ValueError(f"Unexpected vo dimensions in {dataset.filepath()}")
    np.testing.assert_array_equal(dataset["latitude"][:], LATITUDE)
    np.testing.assert_array_equal(dataset["longitude"][:], LONGITUDE)
    time = dataset["time"]
    stamps = [x.strftime("%Y-%m-%d %H:%M:%S") for x in num2date(time[:], time.units, time.calendar)]
    assert len(stamps) == len(set(stamps))
    return variable, {stamp: index for index, stamp in enumerate(stamps)}


def snapshot(variable, time_index):
    field = variable[time_index, 0] if variable.ndim == 4 else variable[time_index]
    return np.ma.asarray(field, dtype=np.float32).filled(np.nan)


def nearest_vorticity(field, latitude, longitude):
    """Match a regular 0.25-degree grid with a periodic longitude axis."""
    lat_index = np.rint((90.0 - latitude.astype(np.float64)) * 4).astype(np.intp)
    lon_index = np.rint(longitude.astype(np.float64) * 4).astype(np.intp) % LONGITUDE.size
    return field[lat_index, lon_index]


def zone_masks(distance):
    return ((distance >= 0) & (distance <= 200), (distance > 200) & (distance <= 500))


def select_cyclonic(field, latitude, longitude):
    vo = nearest_vorticity(field, latitude, longitude)
    signed = np.where(latitude >= 0, vo, -vo)
    return signed >= THRESHOLD, ~np.isfinite(vo)


def endpoint_summary(row, rain, field):
    if field is None:
        selected = np.zeros(rain.area.size, dtype=bool)
        missing = np.ones(rain.area.size, dtype=bool)
    else:
        selected, missing = select_cyclonic(field, rain.latitude, rain.longitude)
    info = {"ROW_ID": row.ROW_ID, "SID": row.SID, "ISO_TIME": row.ISO_TIME, "RAIN_TIME_ID": row.RAIN_TIME_ID,
            "HEMISPHERE": row.HEMISPHERE, "VORTICITY_TIME_AVAILABLE": field is not None}
    for zone, mask in zip(ZONES, zone_masks(rain.distance)):
        info[f"distance_{zone}"] = float(rain.area[mask].sum(dtype=np.float64))
        info[f"rain_cells_{zone}"] = int(mask.sum())
        info[f"missing_vo_{zone}"] = int((mask & missing).sum())
        info[f"distance_vorticity_{zone}"] = (np.nan if field is None or (mask & missing).any()
                                             else float(rain.area[mask & selected].sum(dtype=np.float64)))
    return info


def process_month(month, records):
    path = VORTICITY / f"vorticity_{month}_3h.nc"
    if not path.is_file():
        return [endpoint_summary(row, load_rain(row), None) for row in records.itertuples(index=False)]
    result = []
    with Dataset(path) as d:
        variable, index = vorticity_source(month, d)
        for stamp, group in records.groupby("ISO_TIME", sort=True):
            rain = [(row, load_rain(row)) for row in group.itertuples(index=False)]
            field = snapshot(variable, index[stamp]) if stamp in index else None
            result.extend(endpoint_summary(row, cells, field) for row, cells in rain)
    return result


def validate_preflight(endpoints):
    field = np.zeros((LATITUDE.size, LONGITUDE.size), dtype=np.float32)
    field[320, 0] = np.float32(2e-5)
    field[400, 1439] = np.float32(-2e-5)
    latitude = np.array([10., -10., -10., 10.])
    longitude = np.array([359.95, -.25, 0., -.25])
    matched, missing = select_cyclonic(field, latitude, longitude)
    np.testing.assert_array_equal(matched, [True, True, False, False])
    assert not missing.any()
    chosen = [endpoints.loc[endpoints.USA_LON.abs().nlargest(2).index]]
    for _, group in endpoints.groupby("HEMISPHERE"):
        chosen.append(group.sort_values("ISO_TIME").iloc[[0, -1]])
    pilot = pd.concat(chosen).drop_duplicates("ROW_ID")
    records = [record for month, group in pilot.groupby(pilot.ISO_TIME.str[:7].str.replace("-", "", regex=False))
               for record in process_month(month, group)]
    assert all(r["VORTICITY_TIME_AVAILABLE"] and all(r[f"missing_vo_{zone}"] == 0 for zone in ZONES) for r in records)
    save_report("preflight.json", {"verified_cyclic_longitude_and_hemisphere": True,
                                    "threshold_s1": 1e-5, "endpoint_checks": records})


def paired_areas(windows, endpoints):
    by_id = endpoints.set_index("ROW_ID", verify_integrity=True)
    out = windows.copy()
    vals = np.empty((len(out), len(ZONES), len(PHASES), len(METHODS)), dtype=np.float64)
    observed_max = 0.0
    for phase_i, phase in enumerate(PHASES):
        matched = by_id.loc[out[f"ROW_ID_{phase}"]]
        for zone_i, zone in enumerate(ZONES):
            for method_i, method in enumerate(METHODS):
                field = f"{method}_{zone}"
                vals[:, zone_i, phase_i, method_i] = matched[field].to_numpy()
                out[f"{field}_{phase}"] = vals[:, zone_i, phase_i, method_i]
            original = out[area_field(zone, phase)].to_numpy()
            new = vals[:, zone_i, phase_i, 0]
            observed_max = max(observed_max, float(np.max(np.abs(new - original))))
            np.testing.assert_allclose(new, original, atol=.002, rtol=0)
            vortex = vals[:, zone_i, phase_i, 1]
            assert np.all(np.isnan(vortex) | ((vortex >= 0) & (vortex <= new)))
    for zone_i, zone in enumerate(ZONES):
        for method_i, method in enumerate(METHODS):
            out[f"delta_{method}_{zone}"] = vals[:, zone_i, 1, method_i] - vals[:, zone_i, 0, method_i]
        out[f"delta_method_difference_{zone}"] = out[f"delta_distance_vorticity_{zone}"] - out[f"delta_distance_{zone}"]
    out["COMMON_VALID"] = np.isfinite(vals).all(axis=(1, 2, 3))
    return out, vals, observed_max


def bootstrap_means(values, seed, replicates):
    shape = (replicates, *values.shape[1:])
    means = np.empty(shape, dtype=np.float64)
    rng = np.random.default_rng(seed)
    for start in range(0, replicates, 32):
        stop = min(start + 32, replicates)
        draw = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[draw].mean(axis=1, dtype=np.float64)
    return means


def interval(values):
    return np.percentile(values, (2.5, 97.5), axis=0)


def retained_fraction(areas):
    original = areas[..., 0]
    return np.divide(areas[..., 1], original, out=np.full_like(original, np.nan), where=original > 0) * 100


def summarize(pairs, areas, benchmark, max_error):
    nboot = int(benchmark.BOOTSTRAP_COUNT.iloc[0])
    seed = int(benchmark.RANDOM_SEED.iloc[0])
    # Reproduce the original means and CIs on the exact archived window order.
    base = areas[:, :, 1, 0] - areas[:, :, 0, 0]
    originals = benchmark[["MEAN_CHANGE", "BOOTSTRAP_CI_LOWER", "BOOTSTRAP_CI_UPPER"]].to_numpy().T
    base_boot = bootstrap_means(base, seed, nboot)
    reproduced = np.vstack((base.mean(axis=0), interval(base_boot)))
    np.testing.assert_allclose(reproduced, originals, atol=.002, rtol=0)

    complete = pairs.COMMON_VALID.to_numpy()
    if not complete.any():
        raise ValueError("No window has two valid endpoints for both methods")
    data = areas[complete]
    means = data.mean(axis=0)
    boot = bootstrap_means(data, seed, nboot)
    delta = means[:, 1] - means[:, 0]
    boot_delta = boot[:, :, 1] - boot[:, :, 0]
    delta_ci = interval(boot_delta)
    difference = delta[:, 1] - delta[:, 0]
    boot_difference = boot_delta[:, :, 1] - boot_delta[:, :, 0]
    difference_ci = interval(boot_difference)
    retention = retained_fraction(means)
    boot_retention = retained_fraction(boot)
    retention_ci = interval(boot_retention)
    retention_change_ci = interval(boot_retention[:, :, 1] - boot_retention[:, :, 0])

    changes, ratios = [], []
    for zi, zone in enumerate(ZONES):
        for mi, method in enumerate(METHODS):
            changes.append({"zone": zone, "method": method, "windows": int(complete.sum()),
                            "mean_change_km2": delta[zi, mi], "ci95_low_km2": delta_ci[0, zi, mi],
                            "ci95_high_km2": delta_ci[1, zi, mi]})
        changes.append({"zone": zone, "method": "vorticity_minus_distance", "windows": int(complete.sum()),
                        "mean_change_km2": difference[zi], "ci95_low_km2": difference_ci[0, zi],
                        "ci95_high_km2": difference_ci[1, zi]})
        for pi, hour in enumerate((0, 24)):
            ratios.append({"zone": zone, "hour": hour, "windows": int(complete.sum()),
                           "mean_distance_area_km2": means[zi, pi, 0],
                           "mean_vorticity_area_km2": means[zi, pi, 1],
                           "retained_pct": retention[zi, pi], "ci95_low_pct": retention_ci[0, zi, pi],
                           "ci95_high_pct": retention_ci[1, zi, pi],
                           "retention_change_pp_24h_minus_0h": retention[zi, 1] - retention[zi, 0],
                           "change_ci95_low_pp": retention_change_ci[0, zi],
                           "change_ci95_high_pp": retention_change_ci[1, zi]})
    pd.DataFrame(changes).to_csv(RESULTS / "FIG2A_AREA_CHANGE_PAIRED_BOOTSTRAP.csv", index=False, float_format="%.8f")
    pd.DataFrame(ratios).to_csv(RESULTS / "FIG2A_AREA_RETENTION_BY_ENDPOINT.csv", index=False, float_format="%.8f")
    np.savez_compressed(RESULTS / "FIG2A_PAIRED_BOOTSTRAP_REPLICATES.npz", area_means=boot,
                        area_changes=boot_delta, paired_method_differences=boot_difference,
                        retention_pct=boot_retention, zones=ZONES, methods=METHODS, hours=[0, 24], seed=seed)
    report = {"windows": len(pairs), "common_valid_windows": int(complete.sum()),
              "common_valid_storms": int(pairs.loc[complete, "SID"].nunique()),
              "baseline_max_endpoint_error_km2": max_error,
              "baseline_max_summary_error_km2": float(np.max(np.abs(reproduced - originals))),
              "bootstrap_unit": "24-hour window, paired between methods", "bootstrap_seed": seed,
              "bootstrap_replicates": nboot, "retention_change_ci95_high_pp": dict(zip(ZONES, retention_change_ci[1]))}
    save_report("analysis_qc.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    for directory in (INTERMEDIATE, RESULTS, LOGS):
        directory.mkdir(parents=True, exist_ok=True)
    windows, endpoints, benchmark = load_inputs()
    if args.preflight:
        validate_preflight(endpoints)
        return
    groups = endpoints.groupby(endpoints.ISO_TIME.str[:7].str.replace("-", "", regex=False))
    output = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(process_month, month, records) for month, records in groups]
        for done, task in enumerate(as_completed(tasks), start=1):
            output.extend(task.result())
            if done % 30 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} months, {len(output)}/{len(endpoints)} endpoints", flush=True)
    per_endpoint = pd.DataFrame(output).sort_values("ROW_ID")
    per_endpoint.to_csv(INTERMEDIATE / "FIG2A_ENDPOINT_HEAVY_RAIN_AREAS.csv", index=False)
    pairs, areas, max_error = paired_areas(windows, per_endpoint)
    pairs.to_csv(INTERMEDIATE / "FIG2A_PAIRED_WINDOW_AREAS.csv", index=False)
    gaps = per_endpoint.loc[~per_endpoint.VORTICITY_TIME_AVAILABLE | per_endpoint[[f"missing_vo_{z}" for z in ZONES]].gt(0).any(axis=1)]
    gaps.to_csv(LOGS / "missing_vorticity.csv", index=False)
    summarize(pairs, areas, benchmark, max_error)


if __name__ == "__main__":
    main()
