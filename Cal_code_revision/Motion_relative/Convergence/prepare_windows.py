"""Freeze the same open-ocean RW samples and motion as the W500 composite."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "Data/Intermediate/Revision/Motion_relative/Convergence"
W500 = PROJECT / "Data/Intermediate/Revision/Motion_relative/W500"
TABLES = ROOT / "intermediate"
LOGS = ROOT / "logs"


def read_cohort(directory=TABLES):
    windows = pd.read_csv(directory / "windows.csv", dtype={"RAIN_TIME_ID_S": str, "RAIN_TIME_ID_E": str})
    endpoints = pd.read_csv(directory / "endpoints.csv", dtype={"RAIN_TIME_ID": str})
    assert windows.HEMISPHERE.value_counts().to_dict() == {"NH": 996, "SH": 791}
    assert windows.SID.nunique() == 421 and len(endpoints) == 3415
    assert endpoints.ROW_ID.is_unique and not windows.duplicated(["ROW_ID_S", "ROW_ID_E"]).any()
    assert set(endpoints.ROW_ID) == set(windows.ROW_ID_S) | set(windows.ROW_ID_E)
    assert (pd.to_datetime(windows.ISO_TIME_E) - pd.to_datetime(windows.ISO_TIME_S) == pd.Timedelta(hours=24)).all()
    assert np.isfinite(endpoints[["USA_LAT", "USA_LON", "MOTION_AZIMUTH_DEG"]]).all().all()
    assert (np.where(endpoints.USA_LAT > 0, "NH", "SH") == endpoints.HEMISPHERE).all()
    times = pd.to_datetime(endpoints.ISO_TIME)
    np.testing.assert_array_equal(times.dt.strftime("%Y%j.%H"), endpoints.RAIN_TIME_ID)
    assert (times == times.dt.floor("3h")).all()
    by_id = endpoints.set_index("ROW_ID")
    for suffix in ("S", "E"):
        match = by_id.loc[windows[f"ROW_ID_{suffix}"].to_numpy()].reset_index(drop=True)
        for field in ("SID", "HEMISPHERE"):
            np.testing.assert_array_equal(match[field], windows[field])
        for field in ("ISO_TIME", "USA_LAT", "USA_LON", "MOTION_AZIMUTH_DEG", "MOTION_SOURCE", "RAIN_TIME_ID"):
            np.testing.assert_array_equal(match[field], windows[f"{field}_{suffix}"])
    return windows, endpoints


def report(filename, summary):
    LOGS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2)
    (LOGS / filename).write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def prepare():
    source = W500 / "intermediate"
    windows, endpoints = read_cohort(source)
    TABLES.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ("windows.csv", "endpoints.csv"):
        copyfile(source / name, TABLES / name)
        hashes[name] = hashlib.sha256((TABLES / name).read_bytes()).hexdigest()
    report("cohort_qc.json", {"source": str(source), "sha256": hashes,
                              "windows": len(windows), "storms": int(windows.SID.nunique()),
                              "windows_by_hemisphere": windows.HEMISPHERE.value_counts().to_dict(),
                              "endpoints": len(endpoints), "distinct_utc_times": int(endpoints.ISO_TIME.nunique()),
                              "months_needed": int(endpoints.ISO_TIME.str[:7].nunique())})


if __name__ == "__main__":
    prepare()
