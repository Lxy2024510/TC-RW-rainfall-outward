#!/usr/bin/env python3
"""Select first RW per SID from TH30 CLEANED; audit +/-24h and composite.

RW = wind(t0+24h)-wind(t0) <= -30 kt. No coast or ET exclusions.
Selection is made BEFORE checking record completeness. Never substitute a
later RW. Means are descriptive, equal-weight across storms at each time.
Only TH30 precipitation metrics are included. No missing values are imputed.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]

import numpy as np
import pandas as pd

HOURS = np.arange(-24, 25, 3, dtype=int)
META = ["SID", "NAME", "ROW_ID_S", "ROW_ID_E", "ISO_TIME_S",
        "ISO_TIME_E", "DIFF_USA_WIND", "COUNT_ET_24H"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_data(cleaned_path, base_path):
    windows = pd.read_csv(cleaned_path, usecols=META, dtype={"SID": "string"})
    base = pd.read_csv(base_path, dtype={"SID": "string", "RAIN_TIME_ID": "string"},
                       low_memory=False)
    for frame, timecols in [(windows, ["ISO_TIME_S", "ISO_TIME_E"]),
                             (base, ["ISO_TIME"])]:
        require(frame["SID"].notna().all(), "Missing SID")
        for col in timecols:
            frame[col] = pd.to_datetime(frame[col], errors="raise")
            require(frame[col].notna().all(), "Missing time: " + col)
            require(frame[col].eq(frame[col].dt.floor("3h")).all(),
                    "Non-exact 3h timestamp: " + col)
    require(not base.duplicated(["SID", "ISO_TIME"]).any(), "Duplicate base SID/time")
    require(not base["ROW_ID"].duplicated().any(), "Duplicate base ROW_ID")
    require(not windows.duplicated(["SID", "ISO_TIME_S"]).any(), "Duplicate window")
    require((windows["ISO_TIME_E"] - windows["ISO_TIME_S"])
            .eq(pd.Timedelta(hours=24)).all(), "Non-24h window")
    windows["DIFF_USA_WIND"] = pd.to_numeric(windows["DIFF_USA_WIND"], errors="raise")
    require(np.isfinite(windows["DIFF_USA_WIND"]).all(), "Invalid wind change")
    return windows, base


def select_events(windows):
    candidates = windows.loc[windows["DIFF_USA_WIND"].le(-30)].copy()
    require(len(candidates) > 0, "No RW candidates")
    events = candidates.sort_values(["SID", "ISO_TIME_S", "ROW_ID_S"]) \
        .drop_duplicates("SID", keep="first").copy()
    counts = candidates.groupby("SID").size()
    events["RW_CANDIDATE_COUNT"] = events["SID"].map(counts)
    events = events.rename(columns={"ISO_TIME_S": "T0", "ISO_TIME_E": "RW_END",
                                    "DIFF_USA_WIND": "RW_WIND_CHANGE_KT"})
    events["EVENT_ID"] = events["SID"] + "_" + events["T0"].dt.strftime("%Y%m%d%H")
    events["WINDOW_START"] = events["T0"] - pd.Timedelta(hours=24)
    events["WINDOW_END"] = events["T0"] + pd.Timedelta(hours=24)
    return candidates, events.reset_index(drop=True)


def align_records(events, base):
    grid = events[["EVENT_ID", "SID", "T0"]].merge(
        pd.DataFrame({"RELATIVE_HOUR": HOURS}), how="cross")
    grid["ISO_TIME"] = grid["T0"] + pd.to_timedelta(grid["RELATIVE_HOUR"], unit="h")
    aligned = grid.merge(base, on=["SID", "ISO_TIME"], how="left",
                         validate="one_to_one", indicator=True)
    aligned["RECORD_PRESENT"] = aligned.pop("_merge").eq("both")
    aligned["PHASE"] = np.select(
        [aligned["RELATIVE_HOUR"].lt(0), aligned["RELATIVE_HOUR"].eq(0)],
        ["PRE_RW", "RW_START"], default="RW_WINDOW")
    aligned = aligned.sort_values(["EVENT_ID", "RELATIVE_HOUR"]).reset_index(drop=True)
    # Validate both RW endpoint identities AND their actual base wind values.
    endpoint = base.set_index(["SID", "ISO_TIME"])
    for event in events.itertuples(index=False):
        start = endpoint.loc[(event.SID, event.T0)]
        end = endpoint.loc[(event.SID, event.RW_END)]
        require(int(start.ROW_ID) == int(event.ROW_ID_S), "Start ROW_ID mismatch")
        require(int(end.ROW_ID) == int(event.ROW_ID_E), "End ROW_ID mismatch")
        change = float(end.USA_WIND) - float(start.USA_WIND)
        require(np.isclose(change, event.RW_WIND_CHANGE_KT, rtol=0, atol=1e-8),
                "RW wind mismatch: " + event.SID)
        require(change <= -30, "Non-RW event")
    return aligned


def audit_events(events, aligned, base):
    spans = base.groupby("SID")["ISO_TIME"].agg(["min", "max"])
    audits = []
    for event in events.itertuples(index=False):
        rows = aligned.loc[aligned["EVENT_ID"].eq(event.EVENT_ID)]
        absent = rows.loc[~rows["RECORD_PRESENT"]]
        span = spans.loc[event.SID]
        audits.append({
            "EVENT_ID": event.EVENT_ID, "SID": event.SID, "T0": event.T0,
            "EXPECTED_RECORDS": 17, "PRESENT_RECORDS": int(rows.RECORD_PRESENT.sum()),
            "MISSING_RECORDS": len(absent), "IS_COMPLETE_17": len(absent) == 0,
            "PRESENT_PRE_RW": int((rows.RECORD_PRESENT & rows.RELATIVE_HOUR.lt(0)).sum()),
            "PRESENT_RW_START": int((rows.RECORD_PRESENT & rows.RELATIVE_HOUR.eq(0)).sum()),
            "PRESENT_RW_WINDOW": int((rows.RECORD_PRESENT & rows.RELATIVE_HOUR.gt(0)).sum()),
            "MISSING_RELATIVE_HOURS": ";".join(str(int(x)) for x in absent.RELATIVE_HOUR),
            "BEFORE_SOURCE_START": int(absent.ISO_TIME.lt(span["min"]).sum()),
            "AFTER_SOURCE_END": int(absent.ISO_TIME.gt(span["max"]).sum()),
            "INTERNAL_GAPS": int(absent.ISO_TIME.between(span["min"], span["max"]).sum()),
        })
    audit = pd.DataFrame(audits)
    availability = aligned.groupby("RELATIVE_HOUR")["RECORD_PRESENT"] \
        .agg(["size", "sum"]).reset_index().rename(
            columns={"size": "EXPECTED_EVENTS", "sum": "PRESENT_EVENTS"})
    availability["MISSING_EVENTS"] = availability.EXPECTED_EVENTS - availability.PRESENT_EVENTS
    require(audit.MISSING_RECORDS.sum() == availability.MISSING_EVENTS.sum(),
            "Missing count mismatch")
    return audit, availability


def composite(aligned, audit, metric_columns):
    complete_ids = audit.loc[audit.IS_COMPLETE_17, "EVENT_ID"]
    available = aligned.loc[aligned.RECORD_PRESENT].copy()
    for col in metric_columns:
        available[col] = pd.to_numeric(available[col], errors="raise").replace(
            [np.inf, -np.inf], np.nan)
    records = []
    cohorts = [("ALL_AVAILABLE_EVENTS", available, len(audit)),
               ("COMPLETE_17_EVENTS", available.loc[
                   available.EVENT_ID.isin(complete_ids)], len(complete_ids))]
    for cohort, data, total in cohorts:
        for hour in HOURS:
            group = data.loc[data.RELATIVE_HOUR.eq(hour)]
            require(not group.SID.duplicated().any(), "Multiple contributions per SID/time")
            for metric in metric_columns:
                values = group[metric].dropna()
                records.append({
                    "COHORT": cohort, "RELATIVE_HOUR": int(hour), "METRIC": metric,
                    "COHORT_EVENT_COUNT": total, "RECORD_COUNT": len(group),
                    "VALID_COUNT": len(values), "MISSING_METRIC_COUNT": len(group)-len(values),
                    "ABSENT_RECORD_COUNT": total-len(group),
                    "MEAN": values.mean(), "SD": values.std(ddof=1),
                    "MEDIAN": values.median(), "ZERO_COUNT": int(values.eq(0).sum()),
                })
    return pd.DataFrame(records)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned", type=Path, default=PROJECT / "Data/Processed/MSWEP/Windows/24H/PRE_DATA_IBT_1982_2024_MSWEP_TH30_24H_SLIDING_ET_CLEANED.csv")
    parser.add_argument("--base", type=Path, default=PROJECT / "Data/Processed/MSWEP/Thresholds/PRE_DATA_IBT_1982_2024_MSWEP_THRESHOLD_30.csv")
    parser.add_argument("--output", type=Path, default=PROJECT / "Data/Processed/Revision/First_RW_48h")
    args = parser.parse_args()
    # An existing populated output is never overwritten implicitly.
    require(not args.output.exists() or not any(args.output.iterdir()),
            "Output directory already populated; choose a new --output")
    windows, base = load_data(args.cleaned, args.base)
    candidates, events = select_events(windows)
    aligned = align_records(events, base)
    audit, availability = audit_events(events, aligned, base)
    events = events.merge(audit[["EVENT_ID", "IS_COMPLETE_17", "PRESENT_RECORDS"]],
                          on="EVENT_ID", validate="one_to_one")
    aligned = aligned.merge(audit[["EVENT_ID", "IS_COMPLETE_17"]],
                            on="EVENT_ID", validate="many_to_one")
    metric_columns = [c for c in base.columns if
                      c.startswith(("MSWEP_AREA_30_", "MSWEP_VOLUME_30_"))]
    metric_columns += [c for c in ["USA_WIND", "USA_RMW", "USA_R34_MEAN_KM",
        "USA_R64_MEAN_KM", "STORM_SPEED", "CAL_DIST_REAL", "DIST2LAND",
        "RAIN_POINT", "RAIN_POINT_30", "MSWEP_DIST_30"] if c in base.columns]
    means = composite(aligned, audit, metric_columns)
    summary = {
        "input_cleaned_windows": len(windows), "rw_candidate_windows": len(candidates),
        "first_rw_events_unique_tc": len(events),
        "complete_17_events": int(audit.IS_COMPLETE_17.sum()),
        "incomplete_events": int((~audit.IS_COMPLETE_17).sum()),
        "complete_fraction": float(audit.IS_COMPLETE_17.mean()),
        "expected_records": len(aligned), "actual_records": int(aligned.RECORD_PRESENT.sum()),
        "missing_records": int((~aligned.RECORD_PRESENT).sum()),
        "before_source_start": int(audit.BEFORE_SOURCE_START.sum()),
        "after_source_end": int(audit.AFTER_SOURCE_END.sum()),
        "internal_gaps": int(audit.INTERNAL_GAPS.sum()),
        "et_events_retained": int(events.COUNT_ET_24H.gt(0).sum()),
        "selection": "TH30 24H CLEANED; earliest start per SID with wind change <= -30 kt",
        "relative_hours": HOURS.tolist(), "filters": "No ET/coast/basin exclusions",
        "missing_policy": "No imputation; no replacement by later RW; all events retained",
        "composite_policy": "Equal storm weight per time, metric-wise finite observations; descriptive only",
        "precip_threshold": "30 mm/3h; snapshot metrics, not 48h accumulation",
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "inputs": {str(p): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                   for p in [args.cleaned, args.base]},
        "script_sha256": sha256(Path(__file__)),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {"FIRST_RW_EVENTS.csv": events,
              "FIRST_RW_48H_RECORDS.csv": aligned.loc[aligned.RECORD_PRESENT],
              "FIRST_RW_48H_ALIGNED_GRID.csv": aligned,
              "FIRST_RW_48H_COMPLETENESS.csv": audit,
              "FIRST_RW_48H_MISSING_TIMES.csv": aligned.loc[~aligned.RECORD_PRESENT,
                  ["EVENT_ID", "SID", "T0", "RELATIVE_HOUR", "ISO_TIME", "PHASE"]],
              "FIRST_RW_48H_AVAILABILITY.csv": availability,
              "FIRST_RW_48H_COMPOSITE.csv": means}
    for name, frame in tables.items():
        frame.to_csv(args.output / name, index=False, date_format="%Y-%m-%d %H:%M:%S")
    (args.output / "RUN_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nAvailability by relative hour:\n" + availability.to_string(index=False))
    print("\nRecord-count distribution:\n" + audit.PRESENT_RECORDS.value_counts().sort_index().to_string())
    print("\nSUCCESS: " + str(args.output))


if __name__ == "__main__":
    main()
