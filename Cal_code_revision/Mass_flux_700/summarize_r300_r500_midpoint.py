"""Recompute the Fig. R15b coastal-proximity analysis from the bundled records."""

import argparse
from pathlib import Path

from summarize_r300_r500 import CHANGE, COMPONENTS, N_BOOT, PROJECT, SEED, VARIABLES

import numpy as np
import pandas as pd


WINDOWS_PATH = Path("Processed/Revision/Mass_flux/700PB_R300_R500/RW_700PB_R300_R500_MIDPOINT_WINDOWS.csv")
TRACK_PATH = Path("Figure_data/Revision/Extended_data/Fig10/PRE_DATA_IBT_1982_2024_MSWEP_THRESHOLD_30.csv")
REFERENCE_PATH = Path("Figure_data/Revision/Mass_flux/700PB/RW_700PB_R300_R500_REGIONAL_SUMMARY.csv")
SUMMARY_NAME = "RW_700PB_R300_R500_MIDPOINT_FIG7H_OPEN_OCEAN_GROUP_SUMMARY.csv"
DEFAULT_OUTPUT = PROJECT / "Results_revision/Calculation/Mass_flux_700_R300_R500_midpoint"
F300, NET, F500 = VARIABLES
NEARSHORE_GROUPS = ("NEAR_0_200", "NEAR_200_500")
GROUP_DEFINITIONS = {
    "OPEN_OCEAN": "Fig. 7h: coast distance >500 km at start and end",
    "NEAR_0_200": "0 <= midpoint coast distance < 200 km",
    "NEAR_200_500": "200 <= midpoint coast distance <= 500 km",
}
METRIC_COLUMNS = ["COMPONENT", "N_WINDOWS", "N_TC", "MEAN_START_KG_S", "MEAN_END_KG_S",
                  "MEAN_CHANGE_KG_S", "CI95_LOWER_KG_S", "CI95_UPPER_KG_S"]


def build_windows(data_dir):
    times = ["ISO_TIME_S", "ISO_TIME_E"]
    boundary_columns = [f"{flux}_{side}" for flux in (F300, F500) for side in ("S", "E")]
    columns = ["SID", *times, "COUNT_ET_24H", "DIFF_USA_WIND", *boundary_columns]
    windows = pd.read_csv(data_dir / WINDOWS_PATH, usecols=columns, parse_dates=times,
                          float_precision="round_trip")
    windows = windows.loc[windows.COUNT_ET_24H.eq(0) & windows.DIFF_USA_WIND.le(-30)].copy()
    if not (windows.ISO_TIME_E - windows.ISO_TIME_S).eq(pd.Timedelta(hours=24)).all():
        raise ValueError("Expected exact 24-h RW windows.")
    if windows.SID.isna().any() or windows.duplicated(["SID", *times]).any():
        raise ValueError("Missing storm identifiers or duplicate RW windows.")
    if not np.isfinite(windows[boundary_columns]).all().all():
        raise ValueError("Missing or invalid boundary fluxes at the start or end of a window.")

    windows["ISO_TIME_M"] = windows.ISO_TIME_S + pd.Timedelta(hours=12)
    track = pd.read_csv(data_dir / TRACK_PATH, usecols=["SID", "ISO_TIME", "CAL_DIST_REAL"],
                        parse_dates=["ISO_TIME"], float_precision="round_trip")
    track = track.rename(columns={"ISO_TIME": "ISO_TIME_M", "CAL_DIST_REAL": "CAL_DIST_REAL_M"})
    windows = windows.merge(track, on=["SID", "ISO_TIME_M"], how="left", validate="many_to_one")
    if not np.isfinite(windows.CAL_DIST_REAL_M).all():
        raise ValueError("Missing observed coast distance at the RW midpoint.")
    windows = windows.loc[windows.CAL_DIST_REAL_M.ge(0)].copy()
    distance = windows.CAL_DIST_REAL_M
    windows["GROUP"] = np.select([distance.lt(200), distance.le(500)], NEARSHORE_GROUPS,
                                 default="MIDPOINT_OPEN_OCEAN")

    # Fluxes are positive inward, so net influx is F500 minus F300.
    for side in ("S", "E"):
        windows[f"{NET}_{side}"] = windows[f"{F500}_{side}"] - windows[f"{F300}_{side}"]
    for variable, change in zip(VARIABLES, CHANGE):
        windows[change] = windows[f"{variable}_E"] - windows[f"{variable}_S"]
    return windows


def summarize_nearshore(windows):
    # Match the original joint bootstrap using all storms in the midpoint cohort.
    sids = sorted(windows.SID.unique())
    draws = np.random.default_rng(SEED).multinomial(len(sids), np.full(len(sids), 1 / len(sids)), size=N_BOOT)
    results = []
    for group in NEARSHORE_GROUPS:
        part = windows.loc[windows.GROUP.eq(group)]
        storms = part.groupby("SID")
        sums = storms[CHANGE].sum().reindex(sids, fill_value=0).to_numpy()
        counts = storms.size().reindex(sids, fill_value=0).to_numpy()
        sampled_counts = draws @ counts
        if (sampled_counts == 0).any():
            raise ValueError(f"Empty bootstrap sample for {group}.")
        lower, upper = np.quantile((draws @ sums) / sampled_counts[:, None], [.025, .975], axis=0)
        for i, (variable, component, change) in enumerate(zip(VARIABLES, COMPONENTS, CHANGE)):
            results.append({"GROUP": group, "COMPONENT": component, "N_WINDOWS": len(part),
                            "N_TC": storms.ngroups, "MEAN_START_KG_S": part[f"{variable}_S"].mean(),
                            "MEAN_END_KG_S": part[f"{variable}_E"].mean(), "MEAN_CHANGE_KG_S": part[change].mean(),
                            "CI95_LOWER_KG_S": lower[i], "CI95_UPPER_KG_S": upper[i]})
    return pd.DataFrame(results)


def read_ocean_reference(data_dir):
    reference = pd.read_csv(data_dir / REFERENCE_PATH, float_precision="round_trip")
    ocean = reference.loc[reference.SPATIAL_TYPE.eq("OPEN_OCEAN"), ["SPATIAL_TYPE", *METRIC_COLUMNS]]
    if sorted(ocean.COMPONENT) != sorted(COMPONENTS) or not ocean.N_WINDOWS.eq(1787).all():
        raise ValueError("Expected the original Fig. 7h open-ocean reference with 1,787 RW windows.")
    return ocean.rename(columns={"SPATIAL_TYPE": "GROUP"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "Data", help="Package Data directory.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    windows = build_windows(args.data_dir)
    ocean = read_ocean_reference(args.data_dir)
    summary = pd.concat([ocean, summarize_nearshore(windows)], ignore_index=True)
    summary.insert(1, "GROUP_DEFINITION", summary.GROUP.map(GROUP_DEFINITIONS))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / SUMMARY_NAME
    temporary = output.with_suffix(".tmp")
    summary.to_csv(temporary, index=False)
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
