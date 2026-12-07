import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration and paths
# ============================================================

RW_WIND_THRESHOLD = -30.0
BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_RANDOM_SEED = 20260814
BOOTSTRAP_BATCH_SIZE = 250

CURRENT_INPUT = PROJECT / "Data/Processed/ERA5/VWS/Windows/24H" / (
    "PRE_DATA_IBT_1982_2024_MSWEP30_VWS_200_800KM_24H_SLIDING_CLEANED.csv"
)
AREA_INPUT = PROJECT / "Data/Processed/MSWEP/Windows/24H" / (
    "PRE_DATA_IBT_1982_2024_MSWEP_TH30_24H_SLIDING_ET_CLEANED.csv"
)

OUTPUT_DIR = PROJECT / "Data/Processed/MSWEP_VWS_24H_RESULTS" / (
    "RW_DIFF_VWS_BOOTSTRAP_COMPARISON_NO_ET"
)
SUMMARY_OUTPUT = OUTPUT_DIR / "RW_DIFF_VWS_BOOTSTRAP_SUMMARY.csv"
RW_SAMPLE_OUTPUT = OUTPUT_DIR / "ALL_RW_SAMPLES_WITH_CHANGE_GROUPS.csv"
PROCESSING_LOG_OUTPUT = OUTPUT_DIR / "processing_summary.csv"

MERGE_KEYS = ["SID", "ROW_ID_S", "ROW_ID_E"]
VWS_START_COLUMN = "VWS_AWMEAN_200_800_S"
VWS_END_COLUMN = "VWS_AWMEAN_200_800_E"
VWS_DIFF_COLUMN = "DIFF_VWS_AWMEAN_200_800"
MSWEP_DISTANCE_DIFF_COLUMN = "DIFF_MSWEP_DIST_30"
OUTER_AREA_START_COLUMN = "MSWEP_AREA_30_200_500_S"
OUTER_AREA_END_COLUMN = "MSWEP_AREA_30_200_500_E"
OUTER_AREA_DIFF_COLUMN = "DIFF_MSWEP_AREA_30_200_500"

AREA_GROUP_COLUMN = "OUTER_AREA_CHANGE_GROUP"
DISTANCE_GROUP_COLUMN = "MSWEP_DISTANCE_CHANGE_GROUP"
COMBINATION_GROUP_COLUMN = "AREA_DISTANCE_COMBINATION_GROUP"

AREA_GROUP_ORDER = ["AREA_INCREASE", "AREA_NO_CHANGE", "AREA_DECREASE"]
DISTANCE_GROUP_ORDER = ["DISTANCE_INCREASE", "DISTANCE_DECREASE"]


# ============================================================
# 2. General helpers
# ============================================================

def write_csv_atomic(df, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        output_path.name + f".tmp.{os.getpid()}"
    )
    try:
        df.to_csv(
            temporary_path,
            index=False,
            date_format="%Y-%m-%d %H:%M:%S",
        )
        if not temporary_path.exists() or temporary_path.stat().st_size == 0:
            raise RuntimeError(f"Temporary output missing or empty: {temporary_path}")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass


def require_columns(df, columns, table_name):
    missing = set(columns).difference(df.columns)
    if missing:
        raise KeyError(
            f"{table_name} is missing required columns: "
            + ", ".join(sorted(missing))
        )


def validate_merge_keys(df, table_name):
    require_columns(df, MERGE_KEYS, table_name)

    for column in ["ROW_ID_S", "ROW_ID_E"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df[column].isna().any():
            raise ValueError(
                f"{table_name} contains invalid {column} values: "
                f"{int(df[column].isna().sum())}"
            )
        df[column] = df[column].astype(np.int64)

    if df["SID"].isna().any():
        raise ValueError(f"{table_name} contains missing SID values")
    df["SID"] = df["SID"].astype("string")

    duplicate = df.duplicated(MERGE_KEYS, keep=False)
    if duplicate.any():
        examples = df.loc[duplicate, MERGE_KEYS].head(20).to_dict("records")
        raise ValueError(
            f"{table_name} contains duplicate merge keys: {examples}"
        )


def convert_numeric_and_require_finite(df, columns, table_name):
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        invalid = ~np.isfinite(df[column])
        if invalid.any():
            examples = df.loc[
                invalid,
                MERGE_KEYS + [column],
            ].head(20).to_dict("records")
            raise ValueError(
                f"{table_name} contains invalid {column} values: "
                f"count={int(invalid.sum())}; examples={examples}"
            )


# ============================================================
# 3. Read, validate, and merge the two 24-hour tables
# ============================================================

def read_and_merge_tables():
    print("=" * 90)
    print("Reading and merging VWS and MSWEP outer-area tables")
    print("=" * 90)

    if not CURRENT_INPUT.exists():
        raise FileNotFoundError(f"Current input does not exist: {CURRENT_INPUT}")
    if not AREA_INPUT.exists():
        raise FileNotFoundError(f"Area input does not exist: {AREA_INPUT}")

    current_df = pd.read_csv(
        CURRENT_INPUT,
        dtype={"SID": "string", "NAME": "string"},
        low_memory=False,
    )
    current_required = MERGE_KEYS + [
        "DIFF_USA_WIND",
        VWS_START_COLUMN,
        VWS_END_COLUMN,
        VWS_DIFF_COLUMN,
        MSWEP_DISTANCE_DIFF_COLUMN,
        "OBS_COUNT_24H",
        "VWS_VALID_COUNT_24H",
        "COUNT_ET_24H",
    ]
    require_columns(current_df, current_required, "Current table")
    validate_merge_keys(current_df, "Current table")

    area_usecols = MERGE_KEYS + [
        OUTER_AREA_START_COLUMN,
        OUTER_AREA_END_COLUMN,
        OUTER_AREA_DIFF_COLUMN,
        "DIFF_USA_WIND",
        "COUNT_ET_24H",
    ]
    area_df = pd.read_csv(
        AREA_INPUT,
        usecols=area_usecols,
        dtype={"SID": "string"},
        low_memory=False,
    )
    validate_merge_keys(area_df, "Area table")
    area_df = area_df.rename(
        columns={
            "DIFF_USA_WIND": "DIFF_USA_WIND_AREA_CHECK",
            "COUNT_ET_24H": "COUNT_ET_24H_AREA_CHECK",
        }
    )

    if len(current_df) != len(area_df):
        raise RuntimeError(
            "Input row counts differ: "
            f"current={len(current_df)}, area={len(area_df)}"
        )

    merged_df = current_df.merge(
        area_df,
        on=MERGE_KEYS,
        how="left",
        validate="one_to_one",
        sort=False,
        indicator=True,
    )
    unmatched = merged_df["_merge"] != "both"
    if unmatched.any():
        examples = merged_df.loc[unmatched, MERGE_KEYS].head(20).to_dict("records")
        raise RuntimeError(
            "Some current-table rows have no area-table match: "
            f"count={int(unmatched.sum())}; examples={examples}"
        )
    merged_df = merged_df.drop(columns="_merge")

    numeric_columns = [
        "DIFF_USA_WIND",
        VWS_START_COLUMN,
        VWS_END_COLUMN,
        VWS_DIFF_COLUMN,
        MSWEP_DISTANCE_DIFF_COLUMN,
        "OBS_COUNT_24H",
        "VWS_VALID_COUNT_24H",
        "COUNT_ET_24H",
        "DIFF_USA_WIND_AREA_CHECK",
        "COUNT_ET_24H_AREA_CHECK",
        OUTER_AREA_START_COLUMN,
        OUTER_AREA_END_COLUMN,
        OUTER_AREA_DIFF_COLUMN,
    ]
    convert_numeric_and_require_finite(merged_df, numeric_columns, "Merged table")

    if (merged_df[VWS_START_COLUMN] < 0.0).any():
        raise ValueError("Negative start-point VWS magnitudes were found")
    if (merged_df[VWS_END_COLUMN] < 0.0).any():
        raise ValueError("Negative end-point VWS magnitudes were found")
    if (merged_df[OUTER_AREA_START_COLUMN] < 0.0).any():
        raise ValueError("Negative start-point outer-rain-area values were found")
    if (merged_df[OUTER_AREA_END_COLUMN] < 0.0).any():
        raise ValueError("Negative end-point outer-rain-area values were found")

    reconstructed_vws_diff = (
        merged_df[VWS_END_COLUMN] - merged_df[VWS_START_COLUMN]
    )
    vws_diff_error = reconstructed_vws_diff - merged_df[VWS_DIFF_COLUMN]
    if (vws_diff_error.abs() > 1e-9).any():
        raise ValueError(
            "VWS differences fail E-minus-S validation: "
            f"count={int((vws_diff_error.abs() > 1e-9).sum())}; "
            f"max_abs_error={float(vws_diff_error.abs().max())}"
        )

    wind_mismatch = ~np.isclose(
        merged_df["DIFF_USA_WIND"],
        merged_df["DIFF_USA_WIND_AREA_CHECK"],
        rtol=0.0,
        atol=1e-10,
    )
    if wind_mismatch.any():
        raise ValueError(
            "DIFF_USA_WIND disagrees between input tables: "
            f"count={int(wind_mismatch.sum())}"
        )

    et_mismatch = (
        merged_df["COUNT_ET_24H"]
        != merged_df["COUNT_ET_24H_AREA_CHECK"]
    )
    if et_mismatch.any():
        raise ValueError(
            "COUNT_ET_24H disagrees between input tables: "
            f"count={int(et_mismatch.sum())}"
        )

    reconstructed_area_diff = (
        merged_df[OUTER_AREA_END_COLUMN]
        - merged_df[OUTER_AREA_START_COLUMN]
    )
    area_diff_error = reconstructed_area_diff - merged_df[OUTER_AREA_DIFF_COLUMN]
    if (area_diff_error.abs() > 1e-6).any():
        raise ValueError(
            "Outer-area differences fail E-minus-S validation: "
            f"count={int((area_diff_error.abs() > 1e-6).sum())}; "
            f"max_abs_error={float(area_diff_error.abs().max())}"
        )

    merged_df = merged_df.drop(
        columns=["DIFF_USA_WIND_AREA_CHECK", "COUNT_ET_24H_AREA_CHECK"]
    )
    print(f"Current-table rows: {len(current_df)}")
    print(f"Area-table rows: {len(area_df)}")
    print(f"One-to-one matched rows: {len(merged_df)}")
    print(
        "Maximum VWS E-minus-S reconstruction error: "
        f"{float(vws_diff_error.abs().max()):.12g}"
    )
    print(
        "Maximum outer-area E-minus-S reconstruction error: "
        f"{float(area_diff_error.abs().max()):.12g}"
    )
    return merged_df


# ============================================================
# 4. Construct the two comparison samples
# ============================================================

def construct_samples(merged_df):
    rw_mask = merged_df["DIFF_USA_WIND"] <= RW_WIND_THRESHOLD
    rw_df = merged_df.loc[rw_mask].copy().reset_index(drop=True)
    if rw_df.empty:
        raise RuntimeError("No RW samples were found")

    rw_count_before_et_filter = len(rw_df)
    et_mask = rw_df["COUNT_ET_24H"] > 0
    removed_et_count = int(et_mask.sum())
    rw_df = rw_df.loc[~et_mask].copy().reset_index(drop=True)
    if rw_df.empty:
        raise RuntimeError("No non-ET RW samples remain after ET filtering")
    if (rw_df["COUNT_ET_24H"] != 0).any():
        raise RuntimeError("An ET-containing RW sample remained after filtering")

    incomplete_rw = (
        (rw_df["OBS_COUNT_24H"] != 9)
        | (rw_df["VWS_VALID_COUNT_24H"] != 9)
    )
    if incomplete_rw.any():
        examples = rw_df.loc[
            incomplete_rw,
            MERGE_KEYS + ["OBS_COUNT_24H", "VWS_VALID_COUNT_24H"],
        ].head(20).to_dict("records")
        raise ValueError(
            "RW samples contain incomplete VWS windows: "
            f"count={int(incomplete_rw.sum())}; examples={examples}"
        )

    area_diff = rw_df[OUTER_AREA_DIFF_COLUMN]
    distance_diff = rw_df[MSWEP_DISTANCE_DIFF_COLUMN]

    rw_df[AREA_GROUP_COLUMN] = np.select(
        [area_diff > 0.0, area_diff == 0.0],
        ["AREA_INCREASE", "AREA_NO_CHANGE"],
        default="AREA_DECREASE",
    )
    if (distance_diff == 0.0).any():
        raise ValueError(
            "Distance differences equal to zero prevent the requested "
            "increase/decrease partition: "
            f"count={int((distance_diff == 0.0).sum())}"
        )
    rw_df[DISTANCE_GROUP_COLUMN] = np.where(
        distance_diff > 0.0,
        "DISTANCE_INCREASE",
        "DISTANCE_DECREASE",
    )
    rw_df[COMBINATION_GROUP_COLUMN] = (
        rw_df[AREA_GROUP_COLUMN] + "__" + rw_df[DISTANCE_GROUP_COLUMN]
    )

    expected_combinations = [
        f"{area_group}__{distance_group}"
        for area_group in AREA_GROUP_ORDER
        for distance_group in DISTANCE_GROUP_ORDER
    ]
    actual_combinations = set(rw_df[COMBINATION_GROUP_COLUMN])
    if actual_combinations != set(expected_combinations):
        raise RuntimeError(
            "The six requested combinations are not all represented: "
            f"found={sorted(actual_combinations)}"
        )

    combination_counts = rw_df[COMBINATION_GROUP_COLUMN].value_counts()
    if int(combination_counts.sum()) != len(rw_df):
        raise RuntimeError("Combination groups do not fully cover all RW samples")

    print("\n" + "=" * 90)
    print("Sample construction")
    print("=" * 90)
    print(f"RW samples before ET filtering: {rw_count_before_et_filter}")
    print(f"RW samples removed for COUNT_ET_24H > 0: {removed_et_count}")
    print(f"Non-ET RW samples retained: {len(rw_df)}")
    print("Six mutually exclusive area-distance combinations:")
    for combination in expected_combinations:
        print(f"  {combination}: {int(combination_counts[combination])}")
    print("ET samples in retained RW data: 0")
    return rw_df, rw_count_before_et_filter, removed_et_count


# ============================================================
# 5. Bootstrap mean and median confidence intervals
# ============================================================

def bootstrap_mean_and_median(values, rng):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Bootstrap input must be a non-empty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("Bootstrap input contains non-finite values")

    bootstrap_means = np.empty(BOOTSTRAP_ITERATIONS, dtype=np.float64)
    bootstrap_medians = np.empty(BOOTSTRAP_ITERATIONS, dtype=np.float64)
    completed = 0
    while completed < BOOTSTRAP_ITERATIONS:
        batch_size = min(
            BOOTSTRAP_BATCH_SIZE,
            BOOTSTRAP_ITERATIONS - completed,
        )
        indices = rng.integers(
            0,
            values.size,
            size=(batch_size, values.size),
        )
        samples = values[indices]
        bootstrap_means[completed:completed + batch_size] = np.mean(
            samples, axis=1
        )
        bootstrap_medians[completed:completed + batch_size] = np.median(
            samples, axis=1
        )
        completed += batch_size

    alpha = 1.0 - BOOTSTRAP_CONFIDENCE_LEVEL
    percentiles = [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    mean_ci_low, mean_ci_high = np.percentile(bootstrap_means, percentiles)
    median_ci_low, median_ci_high = np.percentile(bootstrap_medians, percentiles)

    return {
        "DIFF_VWS_MEAN": float(np.mean(values)),
        "DIFF_VWS_MEAN_BOOTSTRAP_CI_LOW": float(mean_ci_low),
        "DIFF_VWS_MEAN_BOOTSTRAP_CI_HIGH": float(mean_ci_high),
        "DIFF_VWS_MEAN_BOOTSTRAP_SE": float(np.std(bootstrap_means, ddof=1)),
        "DIFF_VWS_MEDIAN": float(np.median(values)),
        "DIFF_VWS_MEDIAN_BOOTSTRAP_CI_LOW": float(median_ci_low),
        "DIFF_VWS_MEDIAN_BOOTSTRAP_CI_HIGH": float(median_ci_high),
        "DIFF_VWS_MEDIAN_BOOTSTRAP_SE": float(
            np.std(bootstrap_medians, ddof=1)
        ),
    }


def create_bootstrap_summary(rw_df):
    sample_definitions = [
        (
            "ALL_RW",
            (
                f"DIFF_USA_WIND <= {RW_WIND_THRESHOLD}; "
                "COUNT_ET_24H == 0"
            ),
            rw_df,
        )
    ]

    area_definitions = {
        "AREA_INCREASE": f"{OUTER_AREA_DIFF_COLUMN} > 0",
        "AREA_NO_CHANGE": f"{OUTER_AREA_DIFF_COLUMN} == 0",
        "AREA_DECREASE": f"{OUTER_AREA_DIFF_COLUMN} < 0",
    }
    distance_definitions = {
        "DISTANCE_INCREASE": f"{MSWEP_DISTANCE_DIFF_COLUMN} > 0",
        "DISTANCE_DECREASE": f"{MSWEP_DISTANCE_DIFF_COLUMN} < 0",
    }
    for area_group in AREA_GROUP_ORDER:
        for distance_group in DISTANCE_GROUP_ORDER:
            combination = f"{area_group}__{distance_group}"
            group_df = rw_df.loc[
                rw_df[COMBINATION_GROUP_COLUMN] == combination
            ].copy()
            if group_df.empty:
                raise RuntimeError(f"Requested comparison group is empty: {combination}")
            definition = (
                f"DIFF_USA_WIND <= {RW_WIND_THRESHOLD}; "
                "COUNT_ET_24H == 0; "
                f"{area_definitions[area_group]}; "
                f"{distance_definitions[distance_group]}"
            )
            sample_definitions.append((combination, definition, group_df))

    seed_sequence = np.random.SeedSequence(BOOTSTRAP_RANDOM_SEED)
    child_seeds = seed_sequence.spawn(len(sample_definitions))
    records = []
    for (group_name, definition, sample_df), child_seed in zip(
        sample_definitions, child_seeds
    ):
        rng = np.random.default_rng(child_seed)
        statistics = bootstrap_mean_and_median(
            sample_df[VWS_DIFF_COLUMN].to_numpy(dtype=np.float64),
            rng,
        )
        record = {
            "SAMPLE_GROUP": group_name,
            "SAMPLE_DEFINITION": definition,
            "AREA_CHANGE_GROUP": (
                "ALL" if group_name == "ALL_RW" else group_name.split("__")[0]
            ),
            "DISTANCE_CHANGE_GROUP": (
                "ALL" if group_name == "ALL_RW" else group_name.split("__")[1]
            ),
            "SAMPLE_COUNT": int(len(sample_df)),
            "ET_SAMPLE_COUNT": int((sample_df["COUNT_ET_24H"] > 0).sum()),
            "BOOTSTRAP_ITERATIONS": BOOTSTRAP_ITERATIONS,
            "BOOTSTRAP_CONFIDENCE_LEVEL": BOOTSTRAP_CONFIDENCE_LEVEL,
            "BOOTSTRAP_RANDOM_SEED": BOOTSTRAP_RANDOM_SEED,
            "BOOTSTRAP_UNIT": "24-hour window",
            "BOOTSTRAP_METHOD": "resampling with replacement; percentile CI",
        }
        record.update(statistics)
        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 6. Main
# ============================================================

def main():
    print("=" * 90)
    print("Non-ET RW DIFF_VWS Bootstrap comparison")
    print("=" * 90)
    print(f"Current input: {CURRENT_INPUT}")
    print(f"Outer-area input: {AREA_INPUT}")
    print(f"RW definition: DIFF_USA_WIND <= {RW_WIND_THRESHOLD}")
    print("Comparison: ALL_RW plus three area-change by two distance-change groups")
    print(
        f"Bootstrap: {BOOTSTRAP_ITERATIONS} window-level resamples, "
        f"{BOOTSTRAP_CONFIDENCE_LEVEL * 100:.1f}% percentile CI, "
        f"seed={BOOTSTRAP_RANDOM_SEED}"
    )
    print("ET filtering: exclude every window with COUNT_ET_24H > 0")

    merged_df = read_and_merge_tables()
    rw_df, rw_count_before_et_filter, removed_et_count = construct_samples(
        merged_df
    )
    summary_df = create_bootstrap_summary(rw_df)

    processing_log_df = pd.DataFrame(
        [
            {
                "MERGED_ROW_COUNT": len(merged_df),
                "RW_SAMPLE_COUNT_BEFORE_ET_FILTER": rw_count_before_et_filter,
                "RW_ET_SAMPLE_REMOVED_COUNT": removed_et_count,
                "RW_SAMPLE_COUNT": len(rw_df),
                "RW_ET_SAMPLE_COUNT": int((rw_df["COUNT_ET_24H"] > 0).sum()),
                "RW_WIND_THRESHOLD": RW_WIND_THRESHOLD,
                "AREA_CHANGE_GROUPS": ">0, ==0, <0",
                "DISTANCE_CHANGE_GROUPS": ">0, <0",
                "BOOTSTRAP_ITERATIONS": BOOTSTRAP_ITERATIONS,
                "BOOTSTRAP_CONFIDENCE_LEVEL": BOOTSTRAP_CONFIDENCE_LEVEL,
                "BOOTSTRAP_RANDOM_SEED": BOOTSTRAP_RANDOM_SEED,
                "SUMMARY_OUTPUT": str(SUMMARY_OUTPUT),
                "RW_SAMPLE_OUTPUT": str(RW_SAMPLE_OUTPUT),
            }
        ]
    )

    write_csv_atomic(summary_df, SUMMARY_OUTPUT)
    write_csv_atomic(rw_df, RW_SAMPLE_OUTPUT)
    write_csv_atomic(processing_log_df, PROCESSING_LOG_OUTPUT)

    print("\n" + "=" * 90)
    print("Analysis completed successfully")
    print("=" * 90)
    display_columns = [
        "SAMPLE_GROUP",
        "SAMPLE_COUNT",
        "DIFF_VWS_MEAN",
        "DIFF_VWS_MEAN_BOOTSTRAP_CI_LOW",
        "DIFF_VWS_MEAN_BOOTSTRAP_CI_HIGH",
        "DIFF_VWS_MEDIAN",
        "DIFF_VWS_MEDIAN_BOOTSTRAP_CI_LOW",
        "DIFF_VWS_MEDIAN_BOOTSTRAP_CI_HIGH",
    ]
    print(summary_df[display_columns].to_string(index=False))
    print(f"\nBootstrap summary: {SUMMARY_OUTPUT}")
    print(f"All-RW samples with group labels: {RW_SAMPLE_OUTPUT}")
    print(f"Processing summary: {PROCESSING_LOG_OUTPUT}")


if __name__ == "__main__":
    main()

