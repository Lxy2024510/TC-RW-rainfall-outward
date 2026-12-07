"""Freeze the MSWEP RW cohort and verify the ERA5 coordinate and time coverage."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from netCDF4 import Dataset, num2date
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "Data/Intermediate/Revision/Motion_relative/W500"
MSWEP = PROJECT / "Data/Intermediate/Revision/Motion_relative/MSWEP"
SOURCE = PROJECT / "Data/Raw/ERA5/PRESS_LEV_HOU/w500_1980_2025_nc"
INTERMEDIATE = ROOT / "intermediate"
COHORT_QC = ROOT / "logs" / "cohort_qc.json"
GRID_STEP_DEG = 0.25


def source_path(month):
    return SOURCE / f"w500_{month}.nc"


def source_coordinates(ds):
    field = ds["var135"]
    if field.dimensions != ("time", "plev", "lat", "lon"):
        raise ValueError(f"Unexpected var135 dimensions in {ds.filepath()}")
    if not np.array_equal(ds["plev"][:], [50000.0]) or ds["plev"].units != "Pa":
        raise ValueError(f"Expected 500 hPa in {ds.filepath()}")
    # This archive identifies the field by ECMWF GRIB table 128 and variable 135.
    if int(field.table) != 128:
        raise ValueError(f"Unexpected ECMWF parameter table in {ds.filepath()}")
    np.testing.assert_array_equal(ds["lat"][:], np.arange(90, -90.125, -GRID_STEP_DEG))
    np.testing.assert_array_equal(ds["lon"][:], np.arange(0, 360, GRID_STEP_DEG))
    time = ds["time"]
    dates = num2date(time[:], time.units, getattr(time, "calendar", "standard"))
    keys = [date.strftime("%Y-%m-%d %H:%M:%S") for date in dates]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate ERA5 times in {ds.filepath()}")
    return {key: index for index, key in enumerate(keys)}


def read_cohort(directory):
    windows = pd.read_csv(directory / "windows.csv", dtype={"RAIN_TIME_ID_S": str, "RAIN_TIME_ID_E": str})
    endpoints = pd.read_csv(directory / "endpoints.csv", dtype={"RAIN_TIME_ID": str})
    assert windows.HEMISPHERE.value_counts().to_dict() == {"NH": 996, "SH": 791}
    assert windows.SID.nunique() == 421 and len(endpoints) == 3415
    assert endpoints.ROW_ID.is_unique and not windows.duplicated(["ROW_ID_S", "ROW_ID_E"]).any()
    assert set(endpoints.ROW_ID) == set(windows.ROW_ID_S) | set(windows.ROW_ID_E)
    assert (pd.to_datetime(windows.ISO_TIME_E) - pd.to_datetime(windows.ISO_TIME_S) == pd.Timedelta(hours=24)).all()
    assert np.isfinite(endpoints[["USA_LAT", "USA_LON", "MOTION_AZIMUTH_DEG"]]).all().all()
    assert (np.where(endpoints.USA_LAT > 0, "NH", "SH") == endpoints.HEMISPHERE).all()
    by_id = endpoints.set_index("ROW_ID")
    for suffix in ("S", "E"):
        match = by_id.loc[windows[f"ROW_ID_{suffix}"].to_numpy()].reset_index(drop=True)
        for field in ("SID", "HEMISPHERE"):
            np.testing.assert_array_equal(match[field], windows[field])
        for field in ("ISO_TIME", "USA_LAT", "USA_LON", "MOTION_AZIMUTH_DEG", "MOTION_SOURCE"):
            np.testing.assert_array_equal(match[field], windows[f"{field}_{suffix}"])
    return windows, endpoints


def prepare():
    source_tables = MSWEP / "intermediate"
    windows, endpoints = read_cohort(source_tables)
    minutes = pd.to_datetime(endpoints.ISO_TIME)
    np.testing.assert_array_equal(minutes.dt.strftime("%Y%j.%H"), endpoints.RAIN_TIME_ID)
    assert (minutes == minutes.dt.floor("3h")).all()

    missing = []
    groups = endpoints.groupby(minutes.dt.strftime("%Y%m"))
    for month, group in groups:
        with Dataset(source_path(month), "r") as ds:
            time_index = source_coordinates(ds)
        missing.extend(sorted(set(group.ISO_TIME) - time_index.keys()))
    if missing:
        raise ValueError(f"Missing {len(missing)} exact ERA5 times: {missing[:10]}")

    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    COHORT_QC.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ("windows.csv", "endpoints.csv"):
        source = source_tables / name
        copyfile(source, INTERMEDIATE / name)
        hashes[name] = hashlib.sha256((INTERMEDIATE / name).read_bytes()).hexdigest()
    summary = {
        "cohort_source": str(source_tables), "cohort_sha256": hashes,
        "windows": len(windows), "storms": int(windows.SID.nunique()),
        "windows_per_hemisphere": windows.HEMISPHERE.value_counts().to_dict(),
        "unique_endpoints": len(endpoints), "unique_era5_times": int(minutes.nunique()),
        "checked_months": len(groups), "missing_times": 0,
        "first_time_utc": str(minutes.min()), "last_time_utc": str(minutes.max()),
        "source_variable": "ECMWF table 128 parameter 135 at 50000 Pa",
        "source_units": "Pa s-1 (ECMWF parameter definition)",
    }
    report = json.dumps(summary, indent=2)
    COHORT_QC.write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    prepare()
