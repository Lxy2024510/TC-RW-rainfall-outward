"""Recalculate the EX_FIG2B TH30 metric with the validated vorticity mask."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from netCDF4 import Dataset
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "Data/Processed/Revision/MSWEP_Vorticity/Global_R30"
from calculate import CLEANED, RAIN_GRID, VORTICITY, select_cyclonic, snapshot, vorticity_source

INTERMEDIATE = ROOT / "intermediate"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
METHODS = ("distance", "physics")
SEED = 20261126
BOOTSTRAP_COUNT = 5000
SNAPSHOT_COLUMNS = {
    "row": "ROW_ID", "time": "RAIN_TIME_ID", "r30": "MSWEP_DIST_30",
}


def report(filename, data):
    text = json.dumps(data, ensure_ascii=False, indent=2)
    (LOGS / filename).write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def load_cohort():
    base = ["SID", "DIFF_USA_WIND", "DIFF_MSWEP_DIST_30", "COUNT_ET_24H", "CAL_DIST_REAL_S", "CAL_DIST_REAL_E"]
    ends = [f"{name}_{phase}" for name in SNAPSHOT_COLUMNS.values() for phase in ("S", "E")]
    data = pd.read_csv(CLEANED, usecols=base + ends, dtype={"RAIN_TIME_ID_S": str, "RAIN_TIME_ID_E": str})
    valid = np.isfinite(data.DIFF_MSWEP_DIST_30) & np.isfinite(data.DIFF_USA_WIND)
    windows = data.loc[valid & data.DIFF_USA_WIND.le(-30)].copy().reset_index(drop=True)
    assert len(windows) == 6012 and windows.SID.nunique() == 1227
    assert not windows.duplicated(["SID", "ROW_ID_S", "ROW_ID_E"]).any()
    columns = list(SNAPSHOT_COLUMNS.values())
    endpoints = pd.concat([windows[["SID", *(f"{name}_{phase}" for name in columns)]].rename(
        columns={f"{name}_{phase}": name for name in columns}) for phase in ("S", "E")], ignore_index=True)
    verify = endpoints.groupby("ROW_ID")[["SID", "RAIN_TIME_ID", "MSWEP_DIST_30"]].nunique(dropna=False)
    assert verify.eq(1).all().all()
    endpoints = endpoints.drop_duplicates("ROW_ID").sort_values("ROW_ID")
    assert len(endpoints) == 11434 and endpoints.RAIN_TIME_ID.nunique() == 10970
    timestamps = endpoints.RAIN_TIME_ID.map(lambda stamp: datetime.strptime(stamp, "%Y%j.%H"))
    endpoints["ISO_TIME"] = timestamps.dt.strftime("%Y-%m-%d %H:%M:%S")
    endpoints["MONTH"] = timestamps.dt.strftime("%Y%m")
    np.testing.assert_allclose(windows.MSWEP_DIST_30_E - windows.MSWEP_DIST_30_S,
                               windows.DIFF_MSWEP_DIST_30, atol=1e-7, rtol=0)
    return windows, endpoints


def load_heavy_grids(row):
    tag = row.RAIN_TIME_ID
    path = RAIN_GRID / tag[:4] / f"row_{row.ROW_ID:09d}_{tag}.csv.gz"
    fields = ["LAT", "LON", "DIST_KM", "PRECIP_3H", "RAIN_VOLUME_M3"]
    dtype = {column: np.float32 if column != "RAIN_VOLUME_M3" else np.float64 for column in fields}
    grid = pd.read_csv(path, usecols=fields, dtype=dtype)
    # RUN2 uses a 0.01 km tolerance on the final 400–500 km bin.
    selected = grid.loc[grid.PRECIP_3H.ge(30) & grid.DIST_KM.between(0, 500.01)]
    lat, lon, radius, volume = (selected[field].to_numpy() for field in ("LAT", "LON", "DIST_KM", "RAIN_VOLUME_M3"))
    if not (np.isfinite(selected[fields].to_numpy()).all() and len(volume) and (volume > 0).all()):
        raise ValueError(f"Invalid grid weights for original valid endpoint: {path}")
    return lat, lon, radius, volume


def summarize_endpoint(row, field):
    lat, lon, radius, volume = load_heavy_grids(row)
    weighted = volume * radius
    total = float(volume.sum(dtype=np.float64))
    r30 = float(weighted.sum(dtype=np.float64) / total)
    if not np.isclose(r30, row.MSWEP_DIST_30, atol=1e-6, rtol=0):
        raise ValueError(f"ROW_ID {row.ROW_ID}: original R30 {row.MSWEP_DIST_30} differs from {r30}")
    selected = np.zeros_like(radius, dtype=bool)
    missing_count = 0
    if field is None:
        state = "MISSING_VORTICITY_TIME"
    else:
        selected, missing = select_cyclonic(field, lat, lon)
        missing_count = int(missing.sum())
        state = "MISSING_VORTICITY_GRID" if missing_count else "VALID" if selected.any() else "NO_RETAINED_HEAVY_RAIN"
    screened_volume = float(volume[selected].sum(dtype=np.float64)) if state in ("VALID", "NO_RETAINED_HEAVY_RAIN") else np.nan
    screened_r30 = float(weighted[selected].sum(dtype=np.float64) / screened_volume) if state == "VALID" else np.nan
    return {"ROW_ID": row.ROW_ID, "SID": row.SID, "RAIN_TIME_ID": row.RAIN_TIME_ID, "ISO_TIME": row.ISO_TIME,
            "reference_R30_km": row.MSWEP_DIST_30, "distance_R30_km": r30, "physics_R30_km": screened_r30,
            "distance_rain_volume_m3": total, "physics_rain_volume_m3": screened_volume,
            "heavy_grid_count": len(radius), "retained_grid_count": int(selected.sum()),
            "missing_vorticity_grid_count": missing_count, "physics_status": state}


def process_month(month, records):
    result = []
    path = VORTICITY / f"vorticity_{month}_3h.nc"
    if not path.is_file():
        return [summarize_endpoint(row, None) for row in records.itertuples(index=False)]
    with Dataset(path) as ds:
        field, index = vorticity_source(month, ds)
        for stamp, group in records.groupby("ISO_TIME", sort=True):
            native = snapshot(field, index[stamp]) if stamp in index else None
            result.extend(summarize_endpoint(row, native) for row in group.itertuples(index=False))
    return result


def pairs_table(windows, endpoints):
    out = windows.copy()
    lookup = endpoints.set_index("ROW_ID", verify_integrity=True)
    fields = ["distance_R30_km", "physics_R30_km", "physics_status"]
    for phase in ("S", "E"):
        matched = lookup.loc[out[f"ROW_ID_{phase}"]]
        np.testing.assert_array_equal(matched.RAIN_TIME_ID, out[f"RAIN_TIME_ID_{phase}"])
        for field in fields:
            out[f"{field}_{phase}"] = matched[field].to_numpy()
    for method in METHODS:
        out[f"{method}_delta_R30_km"] = out[f"{method}_R30_km_E"] - out[f"{method}_R30_km_S"]
    np.testing.assert_allclose(out.distance_delta_R30_km, out.DIFF_MSWEP_DIST_30, atol=1e-6, rtol=0)
    out["PHYSICS_COMMON_VALID"] = np.isfinite(out.physics_delta_R30_km)
    out["delta_R30_physics_minus_distance_km"] = out.physics_delta_R30_km - out.distance_delta_R30_km
    return out


def describe(group, method, values):
    assert np.isfinite(values).all() and len(values)
    q05, q25, q50, q75, q95 = np.percentile(values, [5, 25, 50, 75, 95])
    return {"sample": group, "method": method, "N_WINDOWS": len(values),
            "N_POSITIVE": int((values > 0).sum()), "POSITIVE_PERCENT": float(100 * (values > 0).mean()),
            "MEAN_KM": float(values.mean()), "P05_KM": q05, "P25_KM": q25, "MEDIAN_KM": q50, "P75_KM": q75, "P95_KM": q95}


def paired_bootstrap(pairs):
    values = pairs[[f"{method}_delta_R30_km" for method in METHODS]].to_numpy()
    block, storms = pd.factorize(pairs.SID, sort=True)
    rng = np.random.default_rng(SEED)
    samples = np.empty((BOOTSTRAP_COUNT, 2, len(METHODS)))
    for i in range(BOOTSTRAP_COUNT):
        draw = rng.integers(0, len(storms), size=len(storms))
        weights = np.bincount(draw, minlength=len(storms))[block]
        selected = np.repeat(values, weights, axis=0)
        samples[i, 0] = np.median(selected, axis=0)
        samples[i, 1] = 100 * (selected > 0).mean(axis=0)
    return samples


def build_statistics(pairs, endpoints):
    matched = pairs.loc[pairs.PHYSICS_COMMON_VALID]
    summary = [describe("original", "distance", pairs.distance_delta_R30_km.to_numpy()),
               *(describe("paired", method, matched[f"{method}_delta_R30_km"].to_numpy()) for method in METHODS)]
    pd.DataFrame(summary).to_csv(RESULTS / "EX_FIG2B_R30_STATISTICS.csv", index=False, float_format="%.9f")
    samples = paired_bootstrap(matched)
    deltas = samples[:, :, 1] - samples[:, :, 0]
    np.savez_compressed(RESULTS / "EX_FIG2B_R30_SID_BOOTSTRAP.npz", estimates=samples, differences=deltas,
                        statistic=["median_km", "positive_percent"], methods=METHODS, seed=SEED)
    low, high = np.percentile(deltas, [2.5, 97.5], axis=0)
    contrasts = []
    for i, (label, column) in enumerate((("median_delta_R30_km", "MEDIAN_KM"),
                                          ("positive_probability_difference_pp", "POSITIVE_PERCENT"))):
        a, b = summary[1][column], summary[2][column]
        contrasts.append({"STATISTIC": label, "DISTANCE_ONLY": a, "PHYSICS_BASED": b,
                          "PHYSICS_MINUS_DISTANCE": b - a, "CI95_LOW": low[i], "CI95_HIGH": high[i],
                          "N_WINDOWS": len(matched), "N_TC": int(matched.SID.nunique())})
    pd.DataFrame(contrasts).to_csv(RESULTS / "EX_FIG2B_R30_PAIRED_CONTRASTS.csv", index=False, float_format="%.9f")
    counts = (pairs.groupby(["physics_status_S", "physics_status_E"], dropna=False).size()
              .rename("N_WINDOWS").reset_index())
    counts.to_csv(RESULTS / "EX_FIG2B_R30_ENDPOINT_STATUS.csv", index=False)
    invalid_s = pairs.physics_status_S.ne("VALID")
    invalid_e = pairs.physics_status_E.ne("VALID")
    report("calculation_qc.json", {"windows_original": len(pairs), "storms_original": int(pairs.SID.nunique()),
                                  "windows_common_valid": len(matched), "storms_common_valid": int(matched.SID.nunique()),
                                  "ET_windows_original": int(pairs.COUNT_ET_24H.gt(0).sum()),
                                  "unique_endpoints": len(endpoints), "physics_endpoint_counts": endpoints.physics_status.value_counts().to_dict(),
                                  "invalid_start_windows": int(invalid_s.sum()), "invalid_end_windows": int(invalid_e.sum()),
                                  "both_invalid_windows": int((invalid_s & invalid_e).sum()),
                                  "max_endpoint_reproduction_error_km": float((endpoints.distance_R30_km - endpoints.reference_R30_km).abs().max()),
                                  "max_window_reproduction_error_km": float((pairs.distance_delta_R30_km - pairs.DIFF_MSWEP_DIST_30).abs().max()),
                                  "bootstrap_replicates": BOOTSTRAP_COUNT, "bootstrap_unit": "paired SID cluster", "bootstrap_seed": SEED})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    arguments = parser.parse_args()
    for folder in (INTERMEDIATE, RESULTS, LOGS):
        folder.mkdir(parents=True, exist_ok=True)
    windows, endpoints = load_cohort()
    if arguments.preflight:
        subset = endpoints.iloc[np.linspace(0, len(endpoints) - 1, 8, dtype=int)]
        results = [row for month, group in subset.groupby("MONTH") for row in process_month(month, group)]
        assert all(row["physics_status"] in ("VALID", "NO_RETAINED_HEAVY_RAIN") for row in results)
        report("preflight.json", {"checked_endpoints": len(results), "maximum_error_km": max(
            abs(row["distance_R30_km"] - row["reference_R30_km"]) for row in results)})
        return

    groups = endpoints.groupby("MONTH")
    endpoint_rows = []
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        jobs = [pool.submit(process_month, month, records) for month, records in groups]
        for done, task in enumerate(as_completed(jobs), start=1):
            endpoint_rows.extend(task.result())
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} months, {len(endpoint_rows)}/{len(endpoints)} endpoints", flush=True)
    endpoint_results = pd.DataFrame(endpoint_rows).sort_values("ROW_ID")
    pairs = pairs_table(windows, endpoint_results)
    endpoint_results.to_csv(INTERMEDIATE / "R30_ENDPOINTS.csv", index=False)
    pairs.to_csv(INTERMEDIATE / "R30_PAIRED_WINDOWS.csv", index=False)
    build_statistics(pairs, endpoint_results)


if __name__ == "__main__":
    main()
