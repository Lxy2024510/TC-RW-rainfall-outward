"""Compute the lower-layer 300-km boundary for the archived regional RW windows."""
import argparse
from multiprocessing import Pool
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "Data/Processed/Revision/Mass_flux/700PB_R300_R500"
PREVIOUS = PROJECT / "Data/Processed/Revision/Mass_flux/700PB"
import compute_endpoints as original

WINDOW_FILE = "NON_ET_REGIONAL_RW_STEADY_RI_WINDOWS.csv"
F300 = "F300_700_PB_KG_S"
F500 = original.F500
COVERAGE = "F300_700_PB_VALID_AREA_FRACTION"
PRODUCT = {"name": "700_PB", "top_hpa": 700.0, "surface_bottom": True}
COORDS = ["LAT", "LON"]
EXPECTED_WINDOWS = {"OPEN_OCEAN": 1787, "NEAR_COAST": 3668}


def save(frame, path):
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def read_records():
    usecols = ["SID", "SPATIAL_TYPE", "INTENSITY_GROUP", "COUNT_ET_24H"]
    usecols += [c + "_" + side for c in ("ROW_ID", "ISO_TIME", F500) for side in ("S", "E")]
    windows = pd.read_csv(PREVIOUS / "windows" / WINDOW_FILE, usecols=usecols,
                          parse_dates=["ISO_TIME_S", "ISO_TIME_E"])
    selected = windows[windows.INTENSITY_GROUP.eq("RW")]
    assert selected.groupby("SPATIAL_TYPE").size().to_dict() == EXPECTED_WINDOWS
    assert selected.COUNT_ET_24H.eq(0).all()
    assert (selected.ISO_TIME_E - selected.ISO_TIME_S).eq(pd.Timedelta(hours=24)).all()
    by_side = []
    for side in ("S", "E"):
        columns = {c + "_" + side: c for c in ("ROW_ID", "ISO_TIME", F500)}
        by_side.append(selected[["SID", "SPATIAL_TYPE", *columns]].rename(columns=columns))
    ends = pd.concat(by_side).drop_duplicates()
    records = ends.drop(columns="SPATIAL_TYPE").drop_duplicates()
    assert records.ROW_ID.is_unique and len(records) == 10435 and np.isfinite(records[F500]).all()
    records["RAIN_TIME_ID"] = records.ISO_TIME.dt.strftime("%Y%j.%H")
    return ends, records


def grid_path(kind, row, rain):
    return original.path_for(kind, row, rain)


def read_year(task):
    year, records, cache = task
    target = cache / f"{year}.csv"
    if target.is_file():
        cached = pd.read_csv(target)
        if (cached.ROW_ID.is_unique and set(cached.ROW_ID) == set(records)
                and np.isfinite(cached[[F300, COVERAGE]]).all().all()):
            return year, len(cached)

    # Each field is read in on-disk inode order to reduce seeking.
    def ordered(kind):
        paths = {grid_path(kind, row, rain).name: row for row, rain in records.items()}
        with os.scandir(original.GRID / kind / year) as entries:
            files = sorted(
                (entry.inode(), paths[entry.name], entry.path)
                for entry in entries if entry.name in paths
            )
        if len(files) != len(records):
            found = {row for _, row, _ in files}
            raise FileNotFoundError(f"{year} {kind} missing Row IDs {sorted(set(records) - found)[:20]}")
        return files

    rings = {}
    for _, row, path in ordered("INFLOW_700"):
        field = pd.read_csv(path, usecols=[*COORDS, "DIST_KM", "AREA_KM2", "RADIAL_VEL"])
        inside = field.DIST_KM.between(287.5, 312.5).to_numpy()
        ring = field.loc[inside]
        assert len(ring) > 0, path
        profiles = np.full((len(ring), len(original.legacy.PRESSURE_LEVELS_HPA)), np.nan)
        top_index = len(original.legacy.PRESSURE_LEVELS_HPA) - len(original.LEVELS)
        profiles[:, top_index] = ring.RADIAL_VEL.to_numpy()
        rings[row] = (inside, ring[COORDS].to_numpy(), {
            "distance_km": ring.DIST_KM.to_numpy(),
            "area_km2": ring.AREA_KM2.to_numpy(),
            "radial_ms": profiles,
        })

    def aligned(path, row, variable):
        inside, coordinates, _ = rings[row]
        table = pd.read_csv(path, usecols=[*COORDS, variable])
        assert len(table) == len(inside), path
        ring = table.loc[inside]
        np.testing.assert_allclose(ring[COORDS], coordinates, rtol=0, atol=1e-7, err_msg=path)
        return ring[variable]

    for index, level in enumerate(original.LEVELS[1:], start=top_index + 1):
        for _, row, path in ordered(f"INFLOW_{level}"):
            rings[row][2]["radial_ms"][:, index] = aligned(path, row, "RADIAL_VEL")
    for _, row, path in ordered("SP0_550KM"):
        rings[row][2]["sp0_pa"] = original.legacy.normalize_sp0_to_pa(aligned(path, row, "SP0"))

    rows = []
    for row, (_, _, ring) in rings.items():
        integral, bottom = original.legacy.integrate_to_surface(ring["radial_ms"], ring["sp0_pa"], 700.0)
        result, error = original.legacy.calculate_ring_flux(ring, integral, 300, PRODUCT, bottom)
        if error:
            raise ValueError(f"Row ID {row}: {error}")
        rows.append({"ROW_ID": row, **result})
    save(pd.DataFrame(rows), target)
    return year, len(rows)


def controls(ends, archive=None):
    sample = []
    for _, part in ends.sort_values("ISO_TIME").groupby("SPATIAL_TYPE"):
        sample.append(part.iloc[np.linspace(0, len(part) - 1, 8, dtype=int)])
    selected = pd.concat(sample).drop_duplicates("ROW_ID")
    rows = []
    for row in selected.itertuples(index=False):
        calculated = original.calculate(row.ROW_ID, row.ISO_TIME.strftime("%Y%j.%H"),
                                        radii=(300, 500))
        assert not calculated["NEW_FLUX_ERROR"], calculated
        old = getattr(row, F500)
        np.testing.assert_allclose(calculated[F500], old, rtol=6e-10, atol=1e-5)
        if archive is not None:
            stored = archive.loc[row.ROW_ID]
            for name in (F300, COVERAGE, "F300_700_PB_VALID_GRID_COUNT"):
                np.testing.assert_allclose(calculated[name], stored[name], rtol=1e-11, atol=1e-6)
        rows.append({"ROW_ID": row.ROW_ID, "SPATIAL_TYPE": row.SPATIAL_TYPE,
                     "ISO_TIME": row.ISO_TIME, F300: calculated[F300], COVERAGE: calculated[COVERAGE],
                     "F500_ARCHIVE_KG_S": old, "F500_CONTROL_KG_S": calculated[F500]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    ends, records = read_records()
    if args.preflight:
        check = controls(ends)
        sample = check.iloc[[0, -1]]
        with TemporaryDirectory(dir=OUT) as directory:
            for year, part in sample.groupby(sample.ISO_TIME.dt.strftime("%Y")):
                cache = Path(directory)
                read_year((year, dict(zip(part.ROW_ID, part.ISO_TIME.dt.strftime("%Y%j.%H"))), cache))
                trial = pd.read_csv(cache / f"{year}.csv").set_index("ROW_ID")
                np.testing.assert_allclose(trial.loc[part.ROW_ID, [F300, COVERAGE]],
                                           part[[F300, COVERAGE]], rtol=1e-11, atol=1e-6)
        save(check, OUT / "PREFLIGHT_DIRECT_INTEGRATION.csv")
        print(f"{len(check)} independent controls and {len(sample)} batch preflight records passed.", flush=True)
        return

    cache = OUT / "cache"
    tasks = [
        (year, dict(zip(group.ROW_ID, group.RAIN_TIME_ID)), cache)
        for year, group in records.groupby(records.ISO_TIME.dt.strftime("%Y"))
    ]
    completed = 0
    with Pool(args.workers) as pool:
        for year, count in pool.imap_unordered(read_year, tasks):
            completed += count
            print(f"{year}: {completed}/{len(records)} endpoints calculated", flush=True)
    integrated = pd.concat([pd.read_csv(cache / f"{year}.csv") for year, _, _ in tasks])
    assert integrated.ROW_ID.is_unique and len(integrated) == len(records)
    final = records.merge(integrated, on="ROW_ID", validate="one_to_one")
    assert len(final) == len(records) and np.isfinite(final[[F300, F500]]).all().all()
    final["F500_MINUS_F300_700_PB_KG_S"] = final[F500] - final[F300]
    check = controls(ends, final.set_index("ROW_ID"))
    save(check, OUT / "VALIDATION_DIRECT_INTEGRATION.csv")
    save(final.sort_values("ROW_ID"), OUT / "RW_700PB_R300_R500_ENDPOINTS.csv")
    print(f"Completed {len(final)} endpoints. {len(check)} validation controls passed.", flush=True)


if __name__ == "__main__":
    main()
