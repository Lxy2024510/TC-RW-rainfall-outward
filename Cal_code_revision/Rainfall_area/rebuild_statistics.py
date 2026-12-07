"""Rebuild Extended Data Fig. 4 rainfall-area counts and environment tests."""

import argparse
from pathlib import Path

import pandas as pd

import EX_FIG4B as shear
import EX_FIG4C as translation
import EX_FIG4E as temperature
import EX_FIG4F as humidity


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "Data/Figure_data/Revision"
AREA_SAMPLE = PROJECT / "Data/Processed/Revision/Rainfall_area_pies/NON_ET_RW_5992_WITH_INNER_AREA_CHANGE.csv"
DISTANCE = "MSWEP_DISTANCE_CHANGE_GROUP"
AREA_GROUPS = ["AREA_INCREASE", "AREA_DECREASE", "AREA_NO_CHANGE"]
DISTANCE_GROUPS = ["DISTANCE_INCREASE", "DISTANCE_DECREASE"]


def rainfall_counts(path):
    sample = pd.read_csv(path, usecols=[DISTANCE, "INNER_AREA_CHANGE_GROUP", "OUTER_AREA_CHANGE_GROUP"])
    tables = {}
    for region, name in (("INNER", "INNER_AREA_CHANGE_COUNTS.csv"), ("OUTER", "EX_FIG4AD_VERIFIED_COUNTS.csv")):
        counts = pd.crosstab(sample[DISTANCE], sample[f"{region}_AREA_CHANGE_GROUP"])
        counts = counts.reindex(index=DISTANCE_GROUPS, columns=AREA_GROUPS, fill_value=0)
        if counts.to_numpy().sum() != len(sample):
            raise ValueError(f"Unrecognized rainfall-area or distance categories for {region.lower()} region")
        tables[f"Rainfall_area_pies/{name}"] = counts.reset_index()
    return tables


def environmental_statistics():
    vws = shear.construct_groups(shear.read_and_validate_input())
    _, rw = translation.read_and_validate_input()
    speed = translation.construct_groups(rw)
    sst_summary, sst = temperature.read_and_validate_inputs()
    rh = humidity.construct_groups(humidity.read_and_validate_input())
    results = (
        ("e", "DIFF_VWS", shear.calculate_statistics(vws), shear.nested_subset_permutation_test(vws)),
        ("f", "DIFF_STORM_SPEED", translation.calculate_statistics(speed), translation.nested_subset_permutation_test(speed)),
        ("g", "DIFF_SST", sst_summary, temperature.nested_subset_permutation_test(sst)),
        ("h", "DIFF_RH600", humidity.calculate_statistics(rh), humidity.nested_subset_permutation_test(rh)),
    )
    rows = []
    for panel, prefix, summary, test in results:
        for order, (_, row) in enumerate(summary.iterrows()):
            rows.append(dict(
                PANEL=panel, GROUP_ORDER=order, SAMPLE_COUNT=row["SAMPLE_COUNT"],
                MEAN=row[f"{prefix}_MEAN"], CI_LOWER=row[f"{prefix}_MEAN_BOOTSTRAP_CI_LOW"],
                CI_UPPER=row[f"{prefix}_MEAN_BOOTSTRAP_CI_HIGH"],
                SIGNIFICANCE_STARS=test.iloc[0]["SIGNIFICANCE_STARS"] if order == 0 else None,
                ONE_SIDED_P_VALUE=test.iloc[0]["ONE_SIDED_P_VALUE"] if order == 0 else None,
            ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    tables = rainfall_counts(AREA_SAMPLE)
    tables["Extended_data/EX_FIG4_ENVIRONMENT.csv"] = environmental_statistics()
    for name, table in tables.items():
        path = args.output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
    print(f"Rebuilt {len(tables)} tables for Extended Data Fig. 4.")


if __name__ == "__main__":
    main()
