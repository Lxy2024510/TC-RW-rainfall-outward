"""Freeze the archived open-ocean non-ET RW windows and their two endpoints."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from pyproj import Geod

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "Data/Intermediate/Revision/Motion_relative/MSWEP"
WINDOWS = PROJECT / "Data/Processed/Revision/Mass_flux/700PB/windows/NON_ET_REGIONAL_RW_STEADY_RI_WINDOWS.csv"
BASE = PROJECT / "Data/Processed/IBTrACS/PRE_DATA_IBT_1982_2024_BASE.csv"
MOTION = ["USA_LAT", "USA_LON", "u_speed_ms", "v_speed_ms"]
N_WINDOWS, N_STORMS = 1787, 421
GEOD = Geod(a=6371000, b=6371000)


def save_table(frame, path):
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def validate_rain_ids(ids, timestamps):
    canonical = timestamps.dt.strftime("%Y%j.%H")
    midnight_short = canonical.str.endswith(".00") & ids.eq(canonical.str[:-1])
    assert (ids.eq(canonical) | midnight_short).all(), "RAIN_TIME_ID does not match UTC time."
    return canonical


def resolve_stationary(track, endpoints):
    audit = []
    for row in endpoints.loc[endpoints.MOTION_SPEED_MS.eq(0)].itertuples():
        nearby = track.loc[track.SID.eq(row.SID)
                           & track.ISO_TIME.between(row.ISO_TIME - pd.Timedelta(hours=24),
                                                   row.ISO_TIME + pd.Timedelta(hours=24))
                           & np.isfinite(track.USA_LAT) & np.isfinite(track.USA_LON)]
        same_lat = np.isclose(nearby.USA_LAT, row.USA_LAT, atol=1e-8, rtol=0)
        delta_lon = (nearby.USA_LON - row.USA_LON + 180.) % 360. - 180.
        other = nearby.loc[~(same_lat & np.isclose(delta_lon, 0., atol=1e-8, rtol=0))]
        before = other.loc[other.ISO_TIME.lt(row.ISO_TIME)].sort_values("ISO_TIME")
        after = other.loc[other.ISO_TIME.gt(row.ISO_TIME)].sort_values("ISO_TIME")
        assert len(before) and len(after), f"Unresolved stationary endpoint: {row.ROW_ID}"
        earlier, later = before.iloc[-1], after.iloc[0]
        azimuth, _, distance = GEOD.inv(earlier.USA_LON, earlier.USA_LAT, later.USA_LON, later.USA_LAT)
        assert np.isfinite(azimuth) and distance > 0, row.ROW_ID
        endpoints.loc[row.Index, "MOTION_AZIMUTH_DEG"] = azimuth % 360
        endpoints.loc[row.Index, "MOTION_SOURCE"] = "BRACKET_TRACK_DISPLACEMENT"
        audit.append({
            "SID": row.SID, "ROW_ID": row.ROW_ID, "ISO_TIME": row.ISO_TIME,
            "ROW_ID_BEFORE": earlier.ROW_ID, "ISO_TIME_BEFORE": earlier.ISO_TIME,
            "ROW_ID_AFTER": later.ROW_ID, "ISO_TIME_AFTER": later.ISO_TIME,
            "displacement_km": distance / 1000., "replacement_azimuth_deg": azimuth % 360,
        })
    return pd.DataFrame(audit)


def main():
    w = pd.read_csv(WINDOWS, parse_dates=["ISO_TIME_S", "ISO_TIME_E"],
                    dtype={"SID": str, "RAIN_TIME_ID_S": str, "RAIN_TIME_ID_E": str})
    w = w.loc[w.SPATIAL_TYPE.eq("OPEN_OCEAN") & w.INTENSITY_GROUP.eq("RW")].copy()
    assert len(w) == N_WINDOWS and w.SID.nunique() == N_STORMS
    assert not w.duplicated(["SID", "ROW_ID_S", "ROW_ID_E"]).any()
    assert w.COUNT_ET_24H.eq(0).all()
    assert w[["CAL_DIST_REAL_S", "CAL_DIST_REAL_E"]].gt(500).all().all()
    assert w.DIFF_USA_WIND.le(-30).all()
    assert (w.ISO_TIME_E - w.ISO_TIME_S).eq(pd.Timedelta(hours=24)).all()

    columns = ["SID", "ISO_TIME", "RAIN_TIME_ID", *MOTION]
    track = pd.read_csv(BASE, usecols=columns, parse_dates=["ISO_TIME"],
                        dtype={"SID": str, "RAIN_TIME_ID": str})
    # RUN1 and the radial-wind scripts assign the original zero-based row order.
    track.insert(0, "ROW_ID", np.arange(len(track), dtype=np.int64))
    for side in ("S", "E"):
        time, rain = f"ISO_TIME_{side}", f"RAIN_TIME_ID_{side}"
        assert w[time].eq(w[time].dt.floor("3h")).all(), "Off-schedule endpoint."
        w[rain] = validate_rain_ids(w[rain], w[time])

    row_ids = set(w.ROW_ID_S) | set(w.ROW_ID_E)
    base = track.loc[track.ROW_ID.isin(row_ids)].copy()
    assert len(base) == len(row_ids)
    base["RAIN_TIME_ID"] = validate_rain_ids(base.RAIN_TIME_ID, base.ISO_TIME)
    fields = base[MOTION].to_numpy()
    assert np.isfinite(fields).all(), "Non-finite center or motion component."
    assert base.USA_LAT.abs().lt(90).all() and base.USA_LAT.ne(0).all()
    base["MOTION_SPEED_MS"] = np.hypot(base.u_speed_ms, base.v_speed_ms)
    base["MOTION_AZIMUTH_DEG"] = np.degrees(np.arctan2(base.u_speed_ms, base.v_speed_ms)) % 360
    base["MOTION_SOURCE"] = "BASE_MOTION_VECTOR"
    motion_audit = resolve_stationary(track, base)
    base["HEMISPHERE"] = np.where(base.USA_LAT.gt(0), "NH", "SH")

    core = ["SID", "ROW_ID_S", "ISO_TIME_S", "RAIN_TIME_ID_S", "ROW_ID_E", "ISO_TIME_E",
            "RAIN_TIME_ID_E", "CAL_DIST_REAL_S", "CAL_DIST_REAL_E", "DIFF_USA_WIND"]
    paired = w[core].copy()
    for side in ("S", "E"):
        names = {name: f"{name}_{side}" for name in base.columns if name != "SID"}
        keys = ["SID", names["ROW_ID"], names["ISO_TIME"], names["RAIN_TIME_ID"]]
        paired = paired.merge(base.rename(columns=names), on=keys, how="left", validate="many_to_one",
                              indicator=True)
        assert paired.pop("_merge").eq("both").all(), f"Unmatched endpoint ({side})."
    assert paired.HEMISPHERE_S.eq(paired.HEMISPHERE_E).all(), "A window crosses the equator."
    paired["HEMISPHERE"] = paired.pop("HEMISPHERE_S")
    paired = paired.drop(columns="HEMISPHERE_E")

    save_table(paired, ROOT / "intermediate" / "windows.csv")
    save_table(base.sort_values("ROW_ID"), ROOT / "intermediate" / "endpoints.csv")
    save_table(motion_audit, ROOT / "logs" / "stationary_motion_audit.csv")
    report = {
        "source_windows": str(WINDOWS),
        "source_base": str(BASE),
        "windows": len(paired),
        "unique_sid": paired.SID.nunique(),
        "unique_endpoints": len(base),
        "unique_mswep_slices": base.RAIN_TIME_ID.nunique(),
        "hemispheres": paired.groupby("HEMISPHERE").SID.agg(["size", "nunique"]).to_dict("index"),
        "minimum_endpoint_motion_speed_m_s": float(base.MOTION_SPEED_MS.min()),
        "cross_equator_windows": 0,
        "zero_motion_endpoints": len(motion_audit),
        "zero_motion_rule": "Geodesic bearing between nearest distinct before/after track fixes within 24 h",
        "endpoint_time_hours": [0, 24],
    }
    text = json.dumps(report, indent=2)
    (ROOT / "logs" / "cohort_qc.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
