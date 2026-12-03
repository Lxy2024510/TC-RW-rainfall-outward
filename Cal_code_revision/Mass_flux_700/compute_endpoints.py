"""Isolated 700-PB, 200/500-km product; existing inputs are read-only."""
import os
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import hashlib
import importlib.util
import json
from multiprocessing import Pool
from pathlib import Path
import time
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "Data/Processed/Revision/Mass_flux/700PB"
ARCHIVE = PROJECT / "Data/Processed/ERA5/Mass_flux/Endpoints/PRE_DATA_IBT_1982_2024_MSWEP30_RADIAL_MASS_FLUX_500PB_500_700_700PB_CLOSED_RINGS.csv"
OLD_WINDOWS = PROJECT / "Data/Processed/ERA5/Mass_flux/Windows/24H/PRE_DATA_IBT_1982_2024_MSWEP30_RADIAL_MASS_FLUX_NON_ET_REGIONAL_RW_STEADY_RI_WINDOWS.csv"
GRID = PROJECT / "Data/Intermediate/ERA5/Mass_flux/UV_550KM"
LEVELS = [700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
F200, F500, NET = "F200_700_PB_KG_S", "F500_700_PB_KG_S", "F500_MINUS_F200_700_PB_KG_S"
FINAL = ROOT / "endpoints" / "PRE_DATA_IBT_1982_2024_MSWEP30_MASS_FLUX_700PB_R200_R500.csv"
spec = importlib.util.spec_from_file_location("legacy_integration", PROJECT / "Cal_code_revision/ERA5/Mass_flux/RUN3_CALCULATE_ALL_RADIAL_MASS_FLUX.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)

def save_csv(frame, path):
    path = Path(path)
    assert path.resolve().is_relative_to(ROOT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def original_manifest():
    files = [ARCHIVE, OLD_WINDOWS,
        PROJECT / "Cal_code_revision/ERA5/Mass_flux/RUN3_CALCULATE_ALL_RADIAL_MASS_FLUX.py",
        PROJECT / "Cal_code_revision/ERA5/Mass_flux/RUN4_BUILD_RADIAL_MASS_FLUX_WINDOWS.py",
        PROJECT / "Cal_code_revision/ERA5/Mass_flux/RUN5_BOOTSTRAP_RADIAL_MASS_FLUX.py"]
    ROOT.mkdir(parents=True, exist_ok=True)
    current = {str(p): {"sha256": sha(p), "bytes": p.stat().st_size} for p in files}
    target = ROOT / "ORIGINAL_FILES_MANIFEST.json"
    if target.exists():
        assert json.loads(target.read_text()) == current, "An original input changed since this run started"
    else:
        target.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current

def path_for(kind, row, rain):
    return GRID / kind / rain[:4] / f"row_{row:09d}_{rain}.csv.gz"

def read_rings(row, rain, radii):
    first = pd.read_csv(path_for("INFLOW_700", row, rain),
        usecols=["LAT", "LON", "DIST_KM", "AREA_KM2", "RADIAL_VEL"])
    distance = first.DIST_KM.to_numpy(float)
    mask = np.zeros(len(first), dtype=bool)
    for radius in radii:
        mask |= np.isfinite(distance) & (distance >= radius - 12.5) & (distance <= radius + 12.5)
    selected = first.loc[mask]
    lat, lon = selected.LAT.to_numpy(float), selected.LON.to_numpy(float)
    profiles = np.full((mask.sum(), 16), np.nan)
    profiles[:, 4] = selected.RADIAL_VEL.to_numpy(float)
    def aligned(table):
        assert len(table) == len(mask), "Grid length mismatch"
        part = table.loc[mask]
        np.testing.assert_allclose(part.LAT, lat, rtol=0, atol=1e-7)
        np.testing.assert_allclose(part.LON, lon, rtol=0, atol=1e-7)
        return part
    for index, level in enumerate(LEVELS[1:], start=5):
        part = aligned(pd.read_csv(path_for(f"INFLOW_{level}", row, rain),
                                   usecols=["LAT", "LON", "RADIAL_VEL"]))
        profiles[:, index] = part.RADIAL_VEL.to_numpy(float)
    surface = aligned(pd.read_csv(path_for("SP0_550KM", row, rain), usecols=["LAT", "LON", "SP0"]))
    return {"distance_km": selected.DIST_KM.to_numpy(float),
            "area_km2": selected.AREA_KM2.to_numpy(float),
            "radial_ms": profiles, "sp0_pa": legacy.normalize_sp0_to_pa(surface.SP0)}

def calculate(row, rain, radii=(200,)):
    data = read_rings(row, rain, radii)
    transport, bottom = legacy.integrate_to_surface(data["radial_ms"], data["sp0_pa"], 700.)
    product = {"name": "700_PB", "top_hpa": 700., "surface_bottom": True}
    result = {"ROW_ID": row}
    errors = []
    for radius in radii:
        values, error = legacy.calculate_ring_flux(data, transport, radius, product, bottom)
        result.update(values)
        if error:
            errors.append(error)
    result["NEW_FLUX_ERROR"] = " | ".join(errors)
    return result

def load_archive():
    table = pd.read_csv(ARCHIVE, dtype={"SID": str, "RAIN_TIME_ID": str}, low_memory=False)
    assert table.ROW_ID.is_unique and len(table) == 211857
    table["ISO_TIME"] = pd.to_datetime(table.ISO_TIME)
    table["RAIN_TIME_ID"] = table.ISO_TIME.dt.strftime("%Y%j.%H")
    return table

def preflight(table):
    eligible = table.loc[np.isfinite(table[F500])].copy()
    assert len(eligible) == 131718
    selected = eligible.iloc[np.linspace(0, len(eligible)-1, 10).astype(int)]
    coastal = eligible.loc[eligible.CAL_DIST_REAL.le(500)]
    selected = pd.concat([selected, coastal.iloc[np.linspace(0, len(coastal)-1, 6).astype(int)]]).drop_duplicates("ROW_ID")
    started, rows = time.monotonic(), []
    for row in selected.itertuples(index=False):
        calculated = calculate(int(row.ROW_ID), row.RAIN_TIME_ID, radii=(200, 500))
        old = getattr(row, F500)
        err = abs(calculated[F500] - old)
        assert err <= 6e-10 * max(abs(old), abs(calculated[F500])) + 1e-5, (row.ROW_ID, err)
        for suffix in ["VALID_AREA_FRACTION", "TOTAL_GRID_COUNT", "VALID_GRID_COUNT"]:
            key = "F500_700_PB_" + suffix
            np.testing.assert_allclose(calculated[key], getattr(row, key), rtol=1e-9, atol=1e-9)
        rows.append({"ROW_ID": row.ROW_ID, "CAL_DIST_REAL": row.CAL_DIST_REAL,
                     "ARCHIVED_F500_KG_S": old, "RECOMPUTED_F500_KG_S": calculated[F500],
                     "F500_ABS_ERROR_KG_S": err, "NEW_F200_KG_S": calculated[F200],
                     "NEW_F200_VALID_AREA_FRACTION": calculated["F200_700_PB_VALID_AREA_FRACTION"]})
    save_csv(pd.DataFrame(rows), ROOT / "validation" / "PREFLIGHT_16_RECORDS.csv")
    print(json.dumps({"stage": "preflight", "eligible_records": len(eligible),
        "control_records": len(rows), "seconds": time.monotonic()-started,
        "max_abs_f500_error_kg_s": max(r["F500_ABS_ERROR_KG_S"] for r in rows)}, indent=2), flush=True)

def month_worker(task):
    month, records = task
    target = ROOT / "cache" / f"{month}.csv"
    if target.exists():
        cached = pd.read_csv(target)
        if set(cached.ROW_ID) == {r[0] for r in records} and cached.NEW_FLUX_ERROR.fillna("").eq("").all():
            return {"month": month, "rows": len(cached), "reused": True, "errors": 0}
    rows = []
    for row, rain in records:
        try:
            rows.append(calculate(row, rain))
        except Exception as exc:
            rows.append({"ROW_ID": row, "NEW_FLUX_ERROR": f"{type(exc).__name__}: {exc}"})
    frame = pd.DataFrame(rows)
    save_csv(frame, target)
    return {"month": month, "rows": len(frame), "reused": False,
            "errors": int(frame.NEW_FLUX_ERROR.fillna("").ne("").sum())}

def compute(table, workers):
    eligible = table.loc[np.isfinite(table[F500])].copy()
    tasks = []
    for month, group in eligible.groupby(eligible.ISO_TIME.dt.strftime("%Y%m")):
        tasks.append((month, [(int(r.ROW_ID), r.RAIN_TIME_ID) for r in group.itertuples(index=False)]))
    log = ROOT / "logs" / "PROGRESS.jsonl"
    log.parent.mkdir(exist_ok=True)
    started, completed = time.monotonic(), 0
    print(json.dumps({"stage": "compute_start", "records": len(eligible), "months": len(tasks), "workers": workers}), flush=True)
    with Pool(workers) as pool, log.open("a", encoding="utf-8") as stream:
        for info in pool.imap_unordered(month_worker, tasks):
            completed += info["rows"]
            info.update(completed=completed, total=len(eligible), elapsed_seconds=round(time.monotonic()-started, 2))
            stream.write(json.dumps(info)+"\n")
            stream.flush()
            print(json.dumps(info), flush=True)
    result = pd.concat([pd.read_csv(ROOT / "cache" / f"{month}.csv") for month, _ in tasks], ignore_index=True)
    assert result.ROW_ID.is_unique and len(result) == len(eligible)
    failures = result.loc[result.NEW_FLUX_ERROR.fillna("").ne("")]
    save_csv(failures, ROOT / "logs" / "FAILED_RECORDS.csv")
    if len(failures):
        raise RuntimeError(f"{len(failures)} records failed; see logs/FAILED_RECORDS.csv")
    endpoint = table.merge(result, on="ROW_ID", how="left", validate="one_to_one")
    endpoint[NET] = endpoint[F500] - endpoint[F200]
    endpoint["ORIGINAL_FLUX_STATUS"] = endpoint.FLUX_STATUS
    good = np.isfinite(endpoint[[F200, F500, NET]].to_numpy()).all(axis=1)
    endpoint["FLUX_700PB_R200_R500_STATUS"] = np.where(good, "OK", "NOT_AVAILABLE")
    endpoint.loc[~good, "FLUX_STATUS"] = "NOT_AVAILABLE"
    save_csv(endpoint, FINAL)
    save_csv(result, ROOT / "endpoints" / "NEW_F200_700PB_RESULTS.csv")
    summary = {"all_endpoint_rows": len(endpoint), "computed_new_f200": len(result),
        "valid_new_product": int(good.sum()), "failed_records": len(failures),
        "workers": workers, "seconds": time.monotonic()-started,
        "min_f200_valid_area_fraction": float(result.F200_700_PB_VALID_AREA_FRACTION.min()),
        "definition": "700 hPa to min(local surface pressure,1000 hPa), closed 25-km rings; positive inward"}
    (ROOT / "ENDPOINT_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    original_manifest()
    print(json.dumps({"stage": "endpoints_complete", **summary}), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    original_manifest()
    archive = load_archive()
    if args.preflight:
        preflight(archive)
    else:
        compute(archive, args.workers)
