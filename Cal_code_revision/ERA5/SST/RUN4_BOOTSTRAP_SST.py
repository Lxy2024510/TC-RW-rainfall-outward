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

CURRENT_INPUT = PROJECT / "Data/Processed/ERA5/SST/Windows/24H" / (
    "PRE_DATA_IBT_1982_2024_MSWEP30_SST_200_800KM_24H_SLIDING_CLEANED.csv"
)
AREA_INPUT = PROJECT / "Data/Processed/MSWEP/Windows/24H" / (
    "PRE_DATA_IBT_1982_2024_MSWEP_TH30_24H_SLIDING_ET_CLEANED.csv"
)

OUTPUT_DIR = PROJECT / "Data/Processed/MSWEP_SST_24H_RESULTS" / (
    "RW_DIFF_SST_BOOTSTRAP_COMPARISON_NO_ET"
)
SUMMARY_OUTPUT = OUTPUT_DIR / "RW_DIFF_SST_BOOTSTRAP_SUMMARY.csv"
RW_SAMPLE_OUTPUT = OUTPUT_DIR / "ALL_RW_SAMPLES_WITH_CHANGE_GROUPS.csv"
PROCESSING_LOG_OUTPUT = OUTPUT_DIR / "processing_summary.csv"
INCOMPLETE_OUTPUT = OUTPUT_DIR / "excluded_incomplete_pairs.csv"
ET_OUTPUT = OUTPUT_DIR / "excluded_et_rw_pairs.csv"
EXTRA_AREA_OUTPUT = OUTPUT_DIR / "area_pairs_not_in_sst_table.csv"

MERGE_KEYS = ["SID", "ROW_ID_S", "ROW_ID_E"]
SST_START_COLUMN = "SST_AWMEAN_200_800_S"
SST_END_COLUMN = "SST_AWMEAN_200_800_E"
SST_DIFF_COLUMN = "DIFF_SST_AWMEAN_200_800"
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
# 2. Helpers
# ============================================================

def write_csv_atomic(df, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    try:
        df.to_csv(
            temporary_path, index=False, date_format="%Y-%m-%d %H:%M:%S"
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
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"{table_name} contains invalid {column} values")
        array = values.to_numpy(dtype=np.float64)
        if not np.equal(array, np.floor(array)).all() or np.any(array < 0):
            raise ValueError(f"{table_name} contains non-integer/negative {column}")
        df[column] = values.astype(np.int64)
    if df["SID"].isna().any():
        raise ValueError(f"{table_name} contains missing SID values")
    df["SID"] = df["SID"].astype("string")
    duplicate = df.duplicated(MERGE_KEYS, keep=False)
    if duplicate.any():
        examples = df.loc[duplicate, MERGE_KEYS].head(20).to_dict("records")
        raise ValueError(f"{table_name} contains duplicate merge keys: {examples}")


def convert_numeric_and_require_finite(df, columns, table_name):
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        invalid = ~np.isfinite(df[column])
        if invalid.any():
            examples = df.loc[invalid, MERGE_KEYS + [column]].head(20).to_dict("records")
            raise ValueError(
                f"{table_name} contains invalid {column}: "
                f"count={int(invalid.sum())}; examples={examples}"
            )


def strict_boolean(series, column_name):
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    converted = normalized.map({"true": True, "false": False, "1": True, "0": False})
    if converted.isna().any():
        raise ValueError(f"Invalid boolean values in {column_name}")
    return converted.astype(bool)


# ============================================================
# 3. Read, validate, and merge tables
# ============================================================

def read_and_merge_tables():
    print("=" * 90)
    print("Reading and merging SST and MSWEP outer-area tables")
    print("=" * 90)
    if not CURRENT_INPUT.exists():
        raise FileNotFoundError(f"Current input does not exist: {CURRENT_INPUT}")
    if not AREA_INPUT.exists():
        raise FileNotFoundError(f"Area input does not exist: {AREA_INPUT}")

    current_df = pd.read_csv(
        CURRENT_INPUT, dtype={"SID": "string", "NAME": "string"}, low_memory=False
    )
    current_required = MERGE_KEYS + [
        "DIFF_USA_WIND", SST_START_COLUMN, SST_END_COLUMN, SST_DIFF_COLUMN,
        MSWEP_DISTANCE_DIFF_COLUMN, "OBS_COUNT_24H", "SST_VALID_COUNT_24H",
        "COMPLETE_24H_FLAG", "COMPLETE_SST_24H_FLAG", "COUNT_ET_24H",
    ]
    require_columns(current_df, current_required, "SST current table")
    validate_merge_keys(current_df, "SST current table")

    area_columns = MERGE_KEYS + [
        OUTER_AREA_START_COLUMN, OUTER_AREA_END_COLUMN, OUTER_AREA_DIFF_COLUMN,
        "DIFF_USA_WIND", "COUNT_ET_24H",
    ]
    area_df = pd.read_csv(
        AREA_INPUT, usecols=area_columns, dtype={"SID": "string"}, low_memory=False
    )
    validate_merge_keys(area_df, "Area table")
    area_df = area_df.rename(columns={
        "DIFF_USA_WIND": "DIFF_USA_WIND_AREA_CHECK",
        "COUNT_ET_24H": "COUNT_ET_24H_AREA_CHECK",
    })

    current_keys = current_df[MERGE_KEYS]
    extra_area = area_df.merge(
        current_keys, on=MERGE_KEYS, how="left", indicator=True, validate="one_to_one"
    )
    extra_area = extra_area.loc[extra_area["_merge"].eq("left_only")].drop(columns="_merge")
    write_csv_atomic(extra_area, EXTRA_AREA_OUTPUT)

    merged = current_df.merge(
        area_df, on=MERGE_KEYS, how="left", validate="one_to_one",
        sort=False, indicator=True,
    )
    unmatched = merged["_merge"].ne("both")
    if unmatched.any():
        examples = merged.loc[unmatched, MERGE_KEYS].head(20).to_dict("records")
        raise RuntimeError(
            f"SST pairs without area match: count={int(unmatched.sum())}; examples={examples}"
        )
    merged = merged.drop(columns="_merge")

    numeric = [
        "DIFF_USA_WIND", SST_START_COLUMN, SST_END_COLUMN, SST_DIFF_COLUMN,
        MSWEP_DISTANCE_DIFF_COLUMN, "OBS_COUNT_24H", "SST_VALID_COUNT_24H",
        "COUNT_ET_24H", "DIFF_USA_WIND_AREA_CHECK",
        "COUNT_ET_24H_AREA_CHECK", OUTER_AREA_START_COLUMN,
        OUTER_AREA_END_COLUMN, OUTER_AREA_DIFF_COLUMN,
    ]
    convert_numeric_and_require_finite(merged, numeric, "Merged table")
    merged["COMPLETE_24H_FLAG"] = strict_boolean(
        merged["COMPLETE_24H_FLAG"], "COMPLETE_24H_FLAG"
    )
    merged["COMPLETE_SST_24H_FLAG"] = strict_boolean(
        merged["COMPLETE_SST_24H_FLAG"], "COMPLETE_SST_24H_FLAG"
    )

    if ((merged[SST_START_COLUMN] < 150) | (merged[SST_START_COLUMN] > 350)).any():
        raise ValueError("Start SST outside 150-350 K")
    if ((merged[SST_END_COLUMN] < 150) | (merged[SST_END_COLUMN] > 350)).any():
        raise ValueError("End SST outside 150-350 K")
    if (merged[[OUTER_AREA_START_COLUMN, OUTER_AREA_END_COLUMN]] < 0).any().any():
        raise ValueError("Negative outer-rain-area values")

    sst_error = (
        merged[SST_END_COLUMN] - merged[SST_START_COLUMN] - merged[SST_DIFF_COLUMN]
    ).abs()
    if (sst_error > 1e-9).any():
        raise ValueError(
            f"SST E-minus-S validation failed: count={int((sst_error > 1e-9).sum())}; "
            f"max={float(sst_error.max())}"
        )
    area_error = (
        merged[OUTER_AREA_END_COLUMN] - merged[OUTER_AREA_START_COLUMN]
        - merged[OUTER_AREA_DIFF_COLUMN]
    ).abs()
    if (area_error > 1e-6).any():
        raise ValueError(
            f"Area E-minus-S validation failed: count={int((area_error > 1e-6).sum())}; "
            f"max={float(area_error.max())}"
        )
    if not np.isclose(
        merged["DIFF_USA_WIND"], merged["DIFF_USA_WIND_AREA_CHECK"],
        rtol=0, atol=1e-10,
    ).all():
        raise ValueError("DIFF_USA_WIND disagrees between tables")
    if not np.array_equal(
        merged["COUNT_ET_24H"].to_numpy(),
        merged["COUNT_ET_24H_AREA_CHECK"].to_numpy(),
    ):
        raise ValueError("COUNT_ET_24H disagrees between tables")

    merged = merged.drop(columns=[
        "DIFF_USA_WIND_AREA_CHECK", "COUNT_ET_24H_AREA_CHECK"
    ])
    print(f"SST-table rows: {len(current_df)}")
    print(f"Area-table rows: {len(area_df)}")
    print(f"Area-only extra rows: {len(extra_area)}")
    print(f"One-to-one matched SST rows: {len(merged)}")
    print(f"Maximum SST E-minus-S error: {float(sst_error.max()):.12g}")
    print(f"Maximum area E-minus-S error: {float(area_error.max()):.12g}")
    return merged, len(current_df), len(area_df), len(extra_area)


# ============================================================
# 4. Construct comparison samples
# ============================================================

def construct_samples(merged):
    expected_complete = merged["OBS_COUNT_24H"].eq(9)
    expected_complete_sst = expected_complete & merged["SST_VALID_COUNT_24H"].eq(9)
    if merged["COMPLETE_24H_FLAG"].ne(expected_complete).any():
        raise ValueError("COMPLETE_24H_FLAG disagrees with OBS_COUNT_24H")
    if merged["COMPLETE_SST_24H_FLAG"].ne(expected_complete_sst).any():
        raise ValueError("COMPLETE_SST_24H_FLAG disagrees with counts")

    incomplete = merged.loc[~expected_complete_sst].copy().reset_index(drop=True)
    complete = merged.loc[expected_complete_sst].copy().reset_index(drop=True)
    write_csv_atomic(incomplete, INCOMPLETE_OUTPUT)

    rw = complete.loc[complete["DIFF_USA_WIND"] <= RW_WIND_THRESHOLD].copy()
    rw = rw.reset_index(drop=True)
    if rw.empty:
        raise RuntimeError("No complete RW samples were found")
    rw_before_et = len(rw)
    et_mask = rw["COUNT_ET_24H"].gt(0)
    excluded_et = rw.loc[et_mask].copy().reset_index(drop=True)
    write_csv_atomic(excluded_et, ET_OUTPUT)
    rw = rw.loc[~et_mask].copy().reset_index(drop=True)
    if rw.empty or rw["COUNT_ET_24H"].ne(0).any():
        raise RuntimeError("No valid non-ET RW samples remain")

    area_diff = rw[OUTER_AREA_DIFF_COLUMN]
    distance_diff = rw[MSWEP_DISTANCE_DIFF_COLUMN]
    rw[AREA_GROUP_COLUMN] = np.select(
        [area_diff > 0, area_diff == 0],
        ["AREA_INCREASE", "AREA_NO_CHANGE"],
        default="AREA_DECREASE",
    )
    if distance_diff.eq(0).any():
        examples = rw.loc[
            distance_diff.eq(0), MERGE_KEYS + [MSWEP_DISTANCE_DIFF_COLUMN]
        ].head(20).to_dict("records")
        raise ValueError(
            f"Zero distance differences found: count={int(distance_diff.eq(0).sum())}; "
            f"examples={examples}"
        )
    rw[DISTANCE_GROUP_COLUMN] = np.where(
        distance_diff > 0, "DISTANCE_INCREASE", "DISTANCE_DECREASE"
    )
    rw[COMBINATION_GROUP_COLUMN] = (
        rw[AREA_GROUP_COLUMN] + "__" + rw[DISTANCE_GROUP_COLUMN]
    )

    expected_groups = [
        f"{area}__{distance}"
        for area in AREA_GROUP_ORDER for distance in DISTANCE_GROUP_ORDER
    ]
    actual_groups = set(rw[COMBINATION_GROUP_COLUMN])
    if actual_groups != set(expected_groups):
        raise RuntimeError(
            f"Not all six combinations are represented: {sorted(actual_groups)}"
        )
    counts = rw[COMBINATION_GROUP_COLUMN].value_counts()

    print("\n" + "=" * 90)
    print("Sample construction")
    print("=" * 90)
    print(f"Incomplete pairs excluded before RW selection: {len(incomplete)}")
    print(f"Complete RW samples before ET exclusion: {rw_before_et}")
    print(f"ET RW samples excluded: {len(excluded_et)}")
    print(f"Non-ET RW samples retained: {len(rw)}")
    for group in expected_groups:
        print(f"  {group}: {int(counts[group])}")
    return rw, len(incomplete), rw_before_et, len(excluded_et)


# ============================================================
# 5. Bootstrap mean and median confidence intervals
# ============================================================

def bootstrap_mean_and_median(values, rng):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Bootstrap values must be finite and non-empty")
    means = np.empty(BOOTSTRAP_ITERATIONS, dtype=np.float64)
    medians = np.empty(BOOTSTRAP_ITERATIONS, dtype=np.float64)
    completed = 0
    while completed < BOOTSTRAP_ITERATIONS:
        batch = min(BOOTSTRAP_BATCH_SIZE, BOOTSTRAP_ITERATIONS - completed)
        indices = rng.integers(0, values.size, size=(batch, values.size))
        samples = values[indices]
        means[completed:completed + batch] = samples.mean(axis=1)
        medians[completed:completed + batch] = np.median(samples, axis=1)
        completed += batch
    alpha = 1 - BOOTSTRAP_CONFIDENCE_LEVEL
    percentiles = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    mean_low, mean_high = np.percentile(means, percentiles)
    median_low, median_high = np.percentile(medians, percentiles)
    return {
        "DIFF_SST_MEAN": float(values.mean()),
        "DIFF_SST_MEAN_BOOTSTRAP_CI_LOW": float(mean_low),
        "DIFF_SST_MEAN_BOOTSTRAP_CI_HIGH": float(mean_high),
        "DIFF_SST_MEAN_BOOTSTRAP_SE": float(means.std(ddof=1)),
        "DIFF_SST_MEDIAN": float(np.median(values)),
        "DIFF_SST_MEDIAN_BOOTSTRAP_CI_LOW": float(median_low),
        "DIFF_SST_MEDIAN_BOOTSTRAP_CI_HIGH": float(median_high),
        "DIFF_SST_MEDIAN_BOOTSTRAP_SE": float(medians.std(ddof=1)),
    }


def create_bootstrap_summary(rw):
    definitions = [(
        "ALL_RW",
        f"DIFF_USA_WIND <= {RW_WIND_THRESHOLD}; COUNT_ET_24H == 0; complete SST window",
        rw,
    )]
    area_def = {
        "AREA_INCREASE": f"{OUTER_AREA_DIFF_COLUMN} > 0",
        "AREA_NO_CHANGE": f"{OUTER_AREA_DIFF_COLUMN} == 0",
        "AREA_DECREASE": f"{OUTER_AREA_DIFF_COLUMN} < 0",
    }
    distance_def = {
        "DISTANCE_INCREASE": f"{MSWEP_DISTANCE_DIFF_COLUMN} > 0",
        "DISTANCE_DECREASE": f"{MSWEP_DISTANCE_DIFF_COLUMN} < 0",
    }
    for area in AREA_GROUP_ORDER:
        for distance in DISTANCE_GROUP_ORDER:
            group = f"{area}__{distance}"
            subset = rw.loc[rw[COMBINATION_GROUP_COLUMN].eq(group)]
            if subset.empty:
                raise RuntimeError(f"Comparison group is empty: {group}")
            definition = (
                f"DIFF_USA_WIND <= {RW_WIND_THRESHOLD}; COUNT_ET_24H == 0; "
                f"complete SST window; {area_def[area]}; {distance_def[distance]}"
            )
            definitions.append((group, definition, subset))

    seeds = np.random.SeedSequence(BOOTSTRAP_RANDOM_SEED).spawn(len(definitions))
    records = []
    for (group, definition, subset), seed in zip(definitions, seeds):
        record = {
            "SAMPLE_GROUP": group,
            "SAMPLE_DEFINITION": definition,
            "AREA_CHANGE_GROUP": "ALL" if group == "ALL_RW" else group.split("__")[0],
            "DISTANCE_CHANGE_GROUP": "ALL" if group == "ALL_RW" else group.split("__")[1],
            "SAMPLE_COUNT": len(subset),
            "ET_SAMPLE_COUNT": int(subset["COUNT_ET_24H"].gt(0).sum()),
            "SST_DIFFERENCE_UNIT": "K (numerically identical to degrees Celsius)",
            "BOOTSTRAP_ITERATIONS": BOOTSTRAP_ITERATIONS,
            "BOOTSTRAP_CONFIDENCE_LEVEL": BOOTSTRAP_CONFIDENCE_LEVEL,
            "BOOTSTRAP_RANDOM_SEED": BOOTSTRAP_RANDOM_SEED,
            "BOOTSTRAP_UNIT": "24-hour window",
            "BOOTSTRAP_METHOD": "resampling with replacement; no SID clustering; percentile CI",
        }
        record.update(bootstrap_mean_and_median(
            subset[SST_DIFF_COLUMN].to_numpy(dtype=np.float64),
            np.random.default_rng(seed),
        ))
        records.append(record)
    return pd.DataFrame(records)


# ============================================================
# 6. Main
# ============================================================

def main():
    print("=" * 90)
    print("Non-ET RW DIFF_SST Bootstrap comparison")
    print("=" * 90)
    print(f"SST input: {CURRENT_INPUT}")
    print(f"Outer-area input: {AREA_INPUT}")
    print(f"RW definition: DIFF_USA_WIND <= {RW_WIND_THRESHOLD}")
    print("Comparison: ALL_RW plus 3 area-change by 2 distance-change groups")
    print("Only complete nine-point SST windows are analysed")
    print("ET filtering: exclude every window with COUNT_ET_24H > 0")
    print(
        f"Bootstrap: {BOOTSTRAP_ITERATIONS} window-level resamples, "
        f"{BOOTSTRAP_CONFIDENCE_LEVEL * 100:.1f}% percentile CI, "
        f"seed={BOOTSTRAP_RANDOM_SEED}; no SID clustering"
    )

    merged, current_count, area_count, extra_area_count = read_and_merge_tables()
    rw, incomplete_count, rw_before_et, et_removed = construct_samples(merged)
    summary = create_bootstrap_summary(rw)

    processing = pd.DataFrame([{
        "SST_INPUT_ROW_COUNT": current_count,
        "AREA_INPUT_ROW_COUNT": area_count,
        "AREA_ONLY_EXTRA_ROW_COUNT": extra_area_count,
        "MATCHED_ROW_COUNT": len(merged),
        "INCOMPLETE_PAIR_EXCLUDED_COUNT": incomplete_count,
        "RW_SAMPLE_COUNT_BEFORE_ET_FILTER": rw_before_et,
        "RW_ET_SAMPLE_REMOVED_COUNT": et_removed,
        "RW_SAMPLE_COUNT": len(rw),
        "RW_ET_SAMPLE_COUNT": int(rw["COUNT_ET_24H"].gt(0).sum()),
        "RW_WIND_THRESHOLD": RW_WIND_THRESHOLD,
        "AREA_CHANGE_GROUPS": ">0, ==0, <0",
        "DISTANCE_CHANGE_GROUPS": ">0, <0",
        "BOOTSTRAP_ITERATIONS": BOOTSTRAP_ITERATIONS,
        "BOOTSTRAP_CONFIDENCE_LEVEL": BOOTSTRAP_CONFIDENCE_LEVEL,
        "BOOTSTRAP_RANDOM_SEED": BOOTSTRAP_RANDOM_SEED,
        "SUMMARY_OUTPUT": str(SUMMARY_OUTPUT),
        "RW_SAMPLE_OUTPUT": str(RW_SAMPLE_OUTPUT),
    }])

    write_csv_atomic(summary, SUMMARY_OUTPUT)
    write_csv_atomic(rw, RW_SAMPLE_OUTPUT)
    write_csv_atomic(processing, PROCESSING_LOG_OUTPUT)

    print("\n" + "=" * 90)
    print("Analysis completed successfully")
    print("=" * 90)
    display = [
        "SAMPLE_GROUP", "SAMPLE_COUNT", "DIFF_SST_MEAN",
        "DIFF_SST_MEAN_BOOTSTRAP_CI_LOW", "DIFF_SST_MEAN_BOOTSTRAP_CI_HIGH",
        "DIFF_SST_MEDIAN", "DIFF_SST_MEDIAN_BOOTSTRAP_CI_LOW",
        "DIFF_SST_MEDIAN_BOOTSTRAP_CI_HIGH",
    ]
    print(summary[display].to_string(index=False))
    print(f"\nBootstrap summary: {SUMMARY_OUTPUT}")
    print(f"All-RW samples with groups: {RW_SAMPLE_OUTPUT}")
    print(f"Incomplete-pair log: {INCOMPLETE_OUTPUT}")
    print(f"Excluded-ET log: {ET_OUTPUT}")
    print(f"Processing summary: {PROCESSING_LOG_OUTPUT}")


if __name__ == "__main__":
    main()
