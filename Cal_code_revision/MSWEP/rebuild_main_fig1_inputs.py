"""Generate the violin samples and 5-degree RW probability grid for Main Fig. 1."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
WINDOWS = PROJECT / "Data/Processed/Revision/Sensitivity/windows/PRE_DATA_IBT_1982_2024_MSWEP_TH30_24H_SLIDING_ET_CLEANED.csv"
TRACK = PROJECT / "Data/Figure_data/Revision/Extended_data/Fig10/PRE_DATA_IBT_1982_2024_MSWEP_THRESHOLD_30.csv"
OUTPUT = PROJECT / "Data/Figure_data/Revision/Main_fig1"
VIOLIN_FIELDS = dict(USA_LAT_S="START_LAT", BASIN_S="START_BASIN",
                     DIFF_USA_WIND="DELTA_WIND_KT", DIFF_MSWEP_DIST_30="DELTA_R30_KM")


def violin_samples(path):
    data = pd.read_csv(path, usecols=VIOLIN_FIELDS, dtype={"BASIN_S": str}, keep_default_na=False)
    for column in ("USA_LAT_S", "DIFF_USA_WIND", "DIFF_MSWEP_DIST_30"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    valid = np.isfinite(data[["DIFF_USA_WIND", "DIFF_MSWEP_DIST_30"]]).all(axis=1)
    data["BASIN_S"] = data.BASIN_S.str.strip().str.upper()
    return data.loc[valid, list(VIOLIN_FIELDS)].rename(columns=VIOLIN_FIELDS)


def probability_grid(path):
    fields = ["SID", "ISO_TIME", "USA_LAT", "USA_LON", "USA_WIND", "MSWEP_DIST_30"]
    track = pd.read_csv(path, usecols=fields, parse_dates=["ISO_TIME"])
    start = track[["SID", "ISO_TIME", "USA_WIND", "MSWEP_DIST_30"]].copy()
    start["END"] = start.ISO_TIME + pd.Timedelta(hours=24)
    start["MIDPOINT"] = start.ISO_TIME + pd.Timedelta(hours=12)
    end = start[["SID", "ISO_TIME", "USA_WIND", "MSWEP_DIST_30"]].rename(columns={
        "ISO_TIME": "END", "USA_WIND": "WIND_END", "MSWEP_DIST_30": "R30_END",
    })
    middle = track[["SID", "ISO_TIME", "USA_LAT", "USA_LON"]].rename(columns={"ISO_TIME": "MIDPOINT"})
    pairs = start.merge(end, on=["SID", "END"], how="inner", validate="one_to_one")
    pairs = pairs.merge(middle, on=["SID", "MIDPOINT"], how="inner", validate="one_to_one")
    delta = pairs.R30_END - pairs.MSWEP_DIST_30
    valid = (pairs.WIND_END - pairs.USA_WIND).le(-30) & np.isfinite(delta)
    valid &= pairs.USA_LAT.between(-90, 90) & pairs.USA_LON.between(-180, 360)
    points = pairs.loc[valid, ["USA_LAT", "USA_LON"]]
    delta = delta.loc[valid]
    grid = pd.DataFrame(dict(
        GRID_LON_MIN=np.floor((points.USA_LON % 360) / 5) * 5,
        GRID_LAT_MIN=np.floor(points.USA_LAT.clip(upper=np.nextafter(90., -np.inf)) / 5) * 5,
        GT0_COUNT=delta.gt(0), GT50_COUNT=delta.gt(50),
    ))
    result = grid.groupby(["GRID_LON_MIN", "GRID_LAT_MIN"], as_index=False).agg(
        RW_COUNT=("GT0_COUNT", "size"), GT0_COUNT=("GT0_COUNT", "sum"), GT50_COUNT=("GT50_COUNT", "sum"),
    )
    return result.sort_values(["GRID_LAT_MIN", "GRID_LON_MIN"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=WINDOWS)
    parser.add_argument("--track", type=Path, default=TRACK)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    violin = violin_samples(args.windows)
    grid = probability_grid(args.track)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    violin.to_csv(args.output_dir / "VIOLIN_WINDOWS.csv", index=False)
    grid.to_csv(args.output_dir / "RW_PROBABILITY_GRID.csv", index=False)
    print(f"Rebuilt {len(violin):,} violin observations and {len(grid):,} grid cells.")


if __name__ == "__main__":
    main()
