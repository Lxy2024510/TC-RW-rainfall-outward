"""Read each year's pressure files in inode order to reduce rotating-disk seeks.

Uses verified layer additivity only with identical complete valid grids;
falls back to direct 700-PB integration for all other records.
"""
import os
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import json
from multiprocessing import Pool
import time
import numpy as np
import pandas as pd
import compute_endpoints as base

def year_worker(task):
    year, records = task
    pending, completed, fallback, errors = {}, {}, {}, {}
    original = {r[0]: r for r in records}
    def ordered(kind, ids):
        directory = base.GRID / kind / year
        inodes = {entry.name: entry.inode() for entry in os.scandir(directory)}
        return sorted(ids, key=lambda row: inodes.get(f"row_{row:09d}_{original[row][1]}.csv.gz", 10**20))
    # Stage-major and inode-order access keeps reads local within each field.
    for row in ordered("INFLOW_700", list(original)):
        _, rain, old_flux, full = original[row][:4]
        if not full:
            fallback[row] = rain
            continue
        try:
            first = pd.read_csv(base.path_for("INFLOW_700", row, rain),
                usecols=["LAT", "LON", "DIST_KM", "AREA_KM2", "RADIAL_VEL"])
            mask = first.DIST_KM.between(187.5, 212.5).to_numpy()
            part = first.loc[mask]
            if not mask.any():
                fallback[row] = rain
                continue
            profiles = np.full((len(part), 5), np.nan)
            profiles[:, 4] = part.RADIAL_VEL.to_numpy(float)
            pending[row] = {"rain": rain, "old": old_flux, "mask": mask,
                "lat": part.LAT.to_numpy(float), "lon": part.LON.to_numpy(float),
                "area": part.AREA_KM2.to_numpy(float), "dist": part.DIST_KM.to_numpy(float),
                "profiles": profiles}
        except Exception as exc:
            errors[row] = str(exc)
    print(json.dumps({"year":year,"field":"700","loaded":len(pending),"fallback":len(fallback)}),flush=True)
    def aligned(frame, p):
        if len(frame) != len(p["mask"]):
            raise ValueError("Grid count mismatch")
        part = frame.loc[p["mask"]]
        if not (np.allclose(part.LAT, p["lat"], rtol=0, atol=1e-7)
                and np.allclose(part.LON, p["lon"], rtol=0, atol=1e-7)):
            raise ValueError("Grid alignment mismatch")
        return part
    for row in ordered("SP0_550KM", list(pending)):
        p = pending[row]
        try:
            frame = pd.read_csv(base.path_for("SP0_550KM", row, p["rain"]), usecols=["LAT", "LON", "SP0"])
            pressure = base.legacy.normalize_sp0_to_pa(aligned(frame, p).SP0)
            if not (np.isfinite(pressure).all() and (pressure > 70000).all()
                    and np.isfinite(p["area"]).all() and (p["area"] > 0).all()):
                fallback[row] = p["rain"]
                del pending[row]
            else:
                p["pressure"] = pressure
        except Exception as exc:
            errors[row] = str(exc)
            del pending[row]
    for i, level in enumerate([500, 550, 600, 650]):
        kind = f"INFLOW_{level}"
        for row in ordered(kind, list(pending)):
            p = pending[row]
            try:
                frame = pd.read_csv(base.path_for(kind, row, p["rain"]), usecols=["LAT", "LON", "RADIAL_VEL"])
                p["profiles"][:, i] = aligned(frame, p).RADIAL_VEL.to_numpy(float)
            except Exception as exc:
                errors[row] = str(exc)
                del pending[row]
        print(json.dumps({"year":year,"field":level,"loaded":len(pending)}),flush=True)
    for row, p in pending.items():
        if not np.isfinite(p["profiles"]).all():
            fallback[row] = p["rain"]
            continue
        data = {"distance_km": p["dist"], "area_km2": p["area"], "sp0_pa": p["pressure"]}
        upper_transport = np.trapz(p["profiles"], x=np.array([500, 550, 600, 650, 700])*100., axis=1) / 9.80665
        upper_flux = np.average(upper_transport, weights=p["area"]) * 2*np.pi*200000.
        flux = p["old"] - upper_flux
        transport = np.full(len(p["area"]), flux/(2*np.pi*200000.))
        bottom = np.minimum(p["pressure"]/100, 1000.)
        result, error = base.legacy.calculate_ring_flux(data, transport, 200,
            {"name": "700_PB", "top_hpa": 700., "surface_bottom": True}, bottom)
        result.update(ROW_ID=row, NEW_FLUX_ERROR=error,
            CALCULATION_METHOD="500PB_MINUS_500_700_IDENTICAL_FULL_COVERAGE",
            ARCHIVED_500PB_ROUNDING_BOUND_KG_S=6e-10*abs(p["old"])+1e-5)
        completed[row] = result
    for row, rain in fallback.items():
        try:
            result = base.calculate(row, rain)
            result["CALCULATION_METHOD"] = "DIRECT_700_PB"
            completed[row] = result
        except Exception as exc:
            errors[row] = str(exc)
    for row, error in errors.items():
        completed[row] = {"ROW_ID": row, "NEW_FLUX_ERROR": error}
    assert set(completed) == set(original)
    frame = pd.DataFrame(completed.values())
    # Canonical rain ID contains day-of-year; use original timestamp month.
    month_map = {r[0]: r[4] for r in records}
    frame["YEAR_MONTH"] = frame.ROW_ID.map(month_map)
    for month, part in frame.groupby("YEAR_MONTH"):
        base.save_csv(part.drop(columns="YEAR_MONTH"), base.ROOT / "cache" / f"{month}.csv")
    return {"year": year, "rows": len(frame), "direct": len(fallback),
        "errors": len(errors), "fast": len(pending)-sum(row in fallback for row in pending)}

def main(workers, test_year):
    base.original_manifest()
    table = base.load_archive()
    eligible = table.loc[np.isfinite(table[base.F500])].copy()
    eligible["YEAR_MONTH"] = eligible.ISO_TIME.dt.strftime("%Y%m")
    tasks, reused = [], 0
    needed = []
    for month, group in eligible.groupby("YEAR_MONTH"):
        path = base.ROOT / "cache" / f"{month}.csv"
        if path.exists():
            cached = pd.read_csv(path)
            if set(cached.ROW_ID) == set(group.ROW_ID) and cached.NEW_FLUX_ERROR.fillna("").eq("").all():
                reused += len(cached)
                continue
        needed.append(group)
    remaining = pd.concat(needed, ignore_index=True) if needed else eligible.iloc[:0]
    if test_year:
        remaining = remaining.loc[remaining.ISO_TIME.dt.year.eq(test_year)]
    for year, group in remaining.groupby(remaining.ISO_TIME.dt.strftime("%Y")):
        records = [(int(r.ROW_ID), r.RAIN_TIME_ID, r.F200_500_PB_KG_S,
            bool(r.F200_500_PB_VALID_GRID_COUNT == r.F200_500_PB_TOTAL_GRID_COUNT
                 and r.F200_500_PB_VALID_AREA_FRACTION >= 1-1e-12), r.YEAR_MONTH)
            for r in group.itertuples(index=False)]
        tasks.append((year, records))
    start, completed = time.monotonic(), reused
    print(json.dumps({"stage":"batch_start","workers":workers,"reused":reused,
                      "remaining":len(remaining),"years":len(tasks)}),flush=True)
    with Pool(workers) as pool:
        for info in pool.imap_unordered(year_worker, tasks):
            completed += info["rows"]
            info.update(completed=completed,total=len(eligible),elapsed_seconds=round(time.monotonic()-start,2))
            with (base.ROOT/"logs"/"BATCH_PROGRESS.jsonl").open("a") as stream:
                stream.write(json.dumps(info)+"\n")
            print(json.dumps(info),flush=True)
    if test_year:
        return
    # Reuse the collector without rereading grids: every monthly task is cached.
    base.compute(table, workers)
    result = pd.concat([pd.read_csv(path) for path in sorted((base.ROOT/"cache").glob("*.csv"))],ignore_index=True)
    methods = result.CALCULATION_METHOD.fillna("DIRECT_700_PB").value_counts().to_dict()
    (base.ROOT/"CALCULATION_METHOD_COUNTS.json").write_text(json.dumps(methods,indent=2),encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--test-year",type=int)
    args=parser.parse_args()
    main(args.workers,args.test_year)
