import gzip
import os
import re
import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. Paths and processing parameters
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_CSV = (
    PROJECT_ROOT
    / "Data"
    / "Processed"
    / "IBTrACS"
    / "PRE_DATA_IBT_1982_2024_BASE.csv"
)
CMORPH_ROOT = PROJECT_ROOT / "Data" / "Processed" / "CMORPH"
CMORPH_GRID_DIR = CMORPH_ROOT / "Grids_500KM"
SUMMARY_ROOT = CMORPH_ROOT / "Summary"
YEAR_CACHE_DIR = SUMMARY_ROOT / "_year_cache_v1"
LOG_DIR = SUMMARY_ROOT / "_logs"
FINAL_OUTPUT_DIR = CMORPH_ROOT / "Thresholds"

CMORPH_START_YEAR = 1998
CMORPH_END_YEAR = 2024

MAX_WORKERS = min(24, cpu_count())
POOL_CHUNKSIZE = 1
# Keep the four thresholds used by the reproducible sensitivity analysis.
THRESHOLDS = [10, 20, 30, 40]

REUSE_YEAR_CACHE = True
FAIL_ON_FILE_ERROR = True
EXPECTED_RADIUS_KM = 500.0
DISTANCE_TOLERANCE_KM = 0.01


# ============================================================
# 2. Input names and output columns
# ============================================================

GRID_FILE_PATTERN = re.compile(r"^row_(\d+)_(\d{7}\.\d{2})\.csv\.gz$")

GRID_COLUMNS = ["PRECIP_3H", "DIST_KM", "AREA_KM2", "RAIN_VOLUME_M3"]
GRID_DTYPES = {
    "PRECIP_3H": np.float32,
    "DIST_KM": np.float32,
    "AREA_KM2": np.float32,
    "RAIN_VOLUME_M3": np.float64,
}

BASE_ZONE_NAMES = ["0_100", "100_200", "200_300", "300_400", "400_500"]
ALL_ZONE_NAMES = [
    "0_100",
    "100_200",
    "200_300",
    "300_400",
    "400_500",
    "0_200",
    "200_500",
    "0_500",
]

COUNT_COLUMNS = ["ROW_ID", "RAIN_POINT", "VALID_RAIN_POINT", "NAN_RAIN_POINT"]


def threshold_label(threshold):
    value = float(threshold)
    return str(int(value)) if value.is_integer() else str(value)


def build_threshold_columns(threshold):
    label = threshold_label(threshold)
    columns = COUNT_COLUMNS + [f"RAIN_POINT_{label}"]
    columns += [f"CMORPH_AREA_{label}_{zone}" for zone in ALL_ZONE_NAMES]
    columns += [f"CMORPH_VOLUME_{label}_{zone}" for zone in ALL_ZONE_NAMES]
    columns += [f"CMORPH_DIST_{label}"]
    return columns


def build_all_summary_columns():
    columns = COUNT_COLUMNS.copy()
    for threshold in THRESHOLDS:
        label = threshold_label(threshold)
        columns.append(f"RAIN_POINT_{label}")
        columns += [f"CMORPH_AREA_{label}_{zone}" for zone in ALL_ZONE_NAMES]
        columns += [f"CMORPH_VOLUME_{label}_{zone}" for zone in ALL_ZONE_NAMES]
        columns.append(f"CMORPH_DIST_{label}")
    return columns


ALL_SUMMARY_COLUMNS = build_all_summary_columns()


# ============================================================
# 3. General helpers
# ============================================================

def parse_grid_file_name(file_path):
    match = GRID_FILE_PATTERN.fullmatch(file_path.name)
    if match is None:
        raise ValueError(f"Unexpected grid filename: {file_path.name}")
    return int(match.group(1)), match.group(2)


def write_gzip_csv_atomic(df, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    try:
        with gzip.open(
            temp_path,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=1,
        ) as gzip_file:
            df.to_csv(gzip_file, index=False)
        if not temp_path.exists() or temp_path.stat().st_size == 0:
            raise RuntimeError(f"Temporary output is missing or empty: {temp_path}")
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def write_csv_atomic(df, output_path, date_format=None):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    try:
        df.to_csv(temp_path, index=False, date_format=date_format)
        if not temp_path.exists() or temp_path.stat().st_size == 0:
            raise RuntimeError(f"Temporary output is missing or empty: {temp_path}")
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


# ============================================================
# 4. Read the BASE table and retain the CMORPH period
# ============================================================

def read_base_table():
    print("=" * 80)
    print("Reading the BASE table and selecting the CMORPH period")
    print("=" * 80)

    if not BASE_CSV.exists():
        raise FileNotFoundError(f"BASE CSV does not exist: {BASE_CSV}")

    base_df = pd.read_csv(
        BASE_CSV,
        dtype={"SID": "string", "RAIN_TIME_ID": "string"},
        low_memory=False,
    ).reset_index(drop=True)

    required = {"SID", "ISO_TIME", "RAIN_TIME_ID"}
    missing = required.difference(base_df.columns)
    if missing:
        raise KeyError("BASE CSV is missing columns: " + ", ".join(sorted(missing)))

    # ROW_ID must be assigned before filtering so it stays identical to the
    # ROW_ID embedded in the existing CMORPH grid filenames.
    base_df.insert(0, "ROW_ID", np.arange(len(base_df), dtype=np.int64))
    base_df["ISO_TIME"] = pd.to_datetime(base_df["ISO_TIME"], errors="coerce")
    if base_df["ISO_TIME"].isna().any():
        raise ValueError(
            f"Invalid ISO_TIME values: {int(base_df['ISO_TIME'].isna().sum())}"
        )

    valid_rain_id = base_df["RAIN_TIME_ID"].str.fullmatch(
        r"\d{7}\.\d{2}", na=False
    )
    if not valid_rain_id.all():
        examples = base_df.loc[
            ~valid_rain_id, ["ROW_ID", "ISO_TIME", "RAIN_TIME_ID"]
        ].head(20).to_dict("records")
        raise ValueError(
            f"Invalid RAIN_TIME_ID values: {int((~valid_rain_id).sum())}; "
            f"examples={examples}"
        )

    base_df["YEAR"] = base_df["ISO_TIME"].dt.year.astype(np.int16)
    period_mask = base_df["YEAR"].between(CMORPH_START_YEAR, CMORPH_END_YEAR)
    selected_df = base_df.loc[period_mask].copy()
    if selected_df.empty:
        raise RuntimeError("No BASE records remain in the CMORPH period")

    filename_year = pd.to_numeric(
        selected_df["RAIN_TIME_ID"].str[:4], errors="raise"
    ).astype(np.int16)
    mismatch = filename_year != selected_df["YEAR"]
    if mismatch.any():
        examples = selected_df.loc[
            mismatch, ["ROW_ID", "ISO_TIME", "RAIN_TIME_ID"]
        ].head(20).to_dict("records")
        raise ValueError(f"ISO_TIME year and RAIN_TIME_ID year mismatch: {examples}")

    if selected_df["ROW_ID"].duplicated().any():
        raise RuntimeError("Duplicate ROW_ID values were found after period filtering")

    print(f"Full BASE rows: {len(base_df)}")
    print(f"Excluded rows outside {CMORPH_START_YEAR}-{CMORPH_END_YEAR}: {len(base_df) - len(selected_df)}")
    print(f"Selected CMORPH-period rows: {len(selected_df)}")
    print(f"Original ROW_ID range: {selected_df['ROW_ID'].min()} to {selected_df['ROW_ID'].max()}")
    print(f"Year range: {selected_df['YEAR'].min()} to {selected_df['YEAR'].max()}")
    return selected_df


# ============================================================
# 5. Annual tasks and distance masks
# ============================================================

def build_year_tasks(base_df):
    tasks = []
    for year in sorted(base_df["YEAR"].astype(int).unique()):
        year_dir = CMORPH_GRID_DIR / str(year)
        if not year_dir.is_dir():
            raise FileNotFoundError(f"CMORPH year directory is missing: {year_dir}")
        expected_ids = base_df.loc[
            base_df["YEAR"] == year, "ROW_ID"
        ].astype(np.int64).tolist()
        tasks.append((int(year), str(year_dir), expected_ids))
    print(f"Year tasks: {len(tasks)}")
    print(f"Worker processes: {MAX_WORKERS}")
    return tasks


def create_distance_zone_masks(distance):
    return {
        "0_100": (distance >= 0.0) & (distance <= 100.0),
        "100_200": (distance > 100.0) & (distance <= 200.0),
        "200_300": (distance > 200.0) & (distance <= 300.0),
        "300_400": (distance > 300.0) & (distance <= 400.0),
        "400_500": (
            (distance > 400.0)
            & (distance <= EXPECTED_RADIUS_KM + DISTANCE_TOLERANCE_KM)
        ),
    }


# ============================================================
# 6. Summarise one TC grid file
# ============================================================

def summarise_grid_file(file_path, expected_year):
    row_id, rain_time_id = parse_grid_file_name(file_path)
    if int(rain_time_id[:4]) != expected_year:
        raise ValueError(
            f"Filename year does not match directory: {file_path.name}"
        )

    grid_df = pd.read_csv(
        file_path,
        usecols=GRID_COLUMNS,
        dtype=GRID_DTYPES,
        low_memory=False,
    )
    if grid_df.empty:
        raise ValueError(f"Grid file is empty: {file_path}")

    precipitation = grid_df["PRECIP_3H"].to_numpy(dtype=np.float64, copy=False)
    distance = grid_df["DIST_KM"].to_numpy(dtype=np.float64, copy=False)
    area = grid_df["AREA_KM2"].to_numpy(dtype=np.float64, copy=False)
    volume = grid_df["RAIN_VOLUME_M3"].to_numpy(dtype=np.float64, copy=False)

    # Geometry must always be valid. CMORPH source-data NaNs are allowed only
    # when precipitation and its derived volume are both NaN at the same cell.
    if not np.isfinite(distance).all():
        raise ValueError(f"Non-finite distances were found in {file_path}")
    if not np.isfinite(area).all():
        raise ValueError(f"Non-finite areas were found in {file_path}")
    precip_finite = np.isfinite(precipitation)
    volume_finite = np.isfinite(volume)
    if not np.array_equal(precip_finite, volume_finite):
        raise ValueError(
            f"PRECIP_3H and RAIN_VOLUME_M3 missing-value masks differ in {file_path}"
        )
    valid_rain = precip_finite & volume_finite

    if np.any(precipitation[valid_rain] < 0.0):
        raise ValueError(f"Negative precipitation was found in {file_path}")
    if np.any(volume[valid_rain] < 0.0):
        raise ValueError(f"Negative rain volume was found in {file_path}")
    if np.any(area <= 0.0):
        raise ValueError(f"Non-positive grid area was found in {file_path}")
    if np.any(distance < 0.0):
        raise ValueError(f"Negative distance was found in {file_path}")
    max_distance = float(np.max(distance))
    if max_distance > EXPECTED_RADIUS_KM + DISTANCE_TOLERANCE_KM:
        raise ValueError(
            f"Distance exceeds 500 km in {file_path}: {max_distance}"
        )

    zones = create_distance_zone_masks(distance)
    record = {
        "ROW_ID": row_id,
        "RAIN_POINT": int(len(grid_df)),
        "VALID_RAIN_POINT": int(valid_rain.sum()),
        "NAN_RAIN_POINT": int((~valid_rain).sum()),
    }

    for threshold in THRESHOLDS:
        label = threshold_label(threshold)
        # A NaN grid cell is False here and is excluded from every metric.
        threshold_mask = valid_rain & (precipitation >= float(threshold))
        record[f"RAIN_POINT_{label}"] = int(threshold_mask.sum())

        area_values = {}
        volume_values = {}
        for zone in BASE_ZONE_NAMES:
            selected = threshold_mask & zones[zone]
            area_values[zone] = float(area[selected].sum(dtype=np.float64))
            volume_values[zone] = float(volume[selected].sum(dtype=np.float64))

        area_values["0_200"] = area_values["0_100"] + area_values["100_200"]
        area_values["200_500"] = (
            area_values["200_300"]
            + area_values["300_400"]
            + area_values["400_500"]
        )
        area_values["0_500"] = area_values["0_200"] + area_values["200_500"]
        volume_values["0_200"] = (
            volume_values["0_100"] + volume_values["100_200"]
        )
        volume_values["200_500"] = (
            volume_values["200_300"]
            + volume_values["300_400"]
            + volume_values["400_500"]
        )
        volume_values["0_500"] = (
            volume_values["0_200"] + volume_values["200_500"]
        )

        for zone in ALL_ZONE_NAMES:
            record[f"CMORPH_AREA_{label}_{zone}"] = area_values[zone]
            record[f"CMORPH_VOLUME_{label}_{zone}"] = volume_values[zone]

        total_volume = volume_values["0_500"]
        record[f"CMORPH_DIST_{label}"] = (
            float(
                np.sum(
                    volume[threshold_mask] * distance[threshold_mask],
                    dtype=np.float64,
                )
                / total_volume
            )
            if total_volume > 0.0
            else np.nan
        )
    return record


# ============================================================
# 7. Annual cache validation and processing
# ============================================================

def validate_year_cache(cache_path, expected_row_ids):
    if not cache_path.exists() or cache_path.stat().st_size == 0:
        return False
    try:
        cache_df = pd.read_csv(cache_path, low_memory=False)
        if list(cache_df.columns) != ALL_SUMMARY_COLUMNS:
            return False
        if cache_df["ROW_ID"].duplicated().any():
            return False
        actual = set(cache_df["ROW_ID"].astype(np.int64))
        expected = {int(value) for value in expected_row_ids}
        return actual == expected
    except Exception:
        return False


def make_error(year, row_id, file_path, error_type, message):
    return {
        "YEAR": year,
        "ROW_ID": row_id,
        "FILE_PATH": str(file_path) if file_path else "",
        "ERROR_TYPE": error_type,
        "ERROR_MESSAGE": message,
    }


def process_year_task(task):
    year, year_dir_text, expected_row_ids = task
    year_dir = Path(year_dir_text)
    cache_path = YEAR_CACHE_DIR / f"summary_{year}.csv.gz"
    error_path = LOG_DIR / f"errors_{year}.csv"
    result = {
        "YEAR": year,
        "EXPECTED_FILES": len(expected_row_ids),
        "FOUND_FILES": 0,
        "PROCESSED_FILES": 0,
        "CACHE_REUSED": 0,
        "NAN_GRID_POINTS": 0,
        "ERROR_COUNT": 0,
        "STATUS": "UNKNOWN",
        "CACHE_PATH": str(cache_path),
        "ERROR_PATH": str(error_path),
    }

    if REUSE_YEAR_CACHE and validate_year_cache(cache_path, expected_row_ids):
        cached = pd.read_csv(cache_path, usecols=["NAN_RAIN_POINT"])
        result.update(
            FOUND_FILES=len(expected_row_ids),
            PROCESSED_FILES=len(expected_row_ids),
            CACHE_REUSED=1,
            NAN_GRID_POINTS=int(cached["NAN_RAIN_POINT"].sum()),
            STATUS="CACHE_REUSED",
        )
        return result

    grid_files = sorted(year_dir.glob("row_*.csv.gz"))
    result["FOUND_FILES"] = len(grid_files)
    expected_set = {int(value) for value in expected_row_ids}
    file_map = {}
    errors = []

    for file_path in grid_files:
        try:
            row_id, _ = parse_grid_file_name(file_path)
            if row_id in file_map:
                errors.append(
                    make_error(
                        year,
                        row_id,
                        file_path,
                        "DUPLICATE_ROW_ID",
                        "More than one grid file uses this ROW_ID",
                    )
                )
            else:
                file_map[row_id] = file_path
        except Exception as error:
            errors.append(
                make_error(year, np.nan, file_path, type(error).__name__, str(error))
            )

    found_set = set(file_map)
    for row_id in sorted(expected_set - found_set):
        errors.append(
            make_error(
                year,
                row_id,
                "",
                "MISSING_GRID_FILE",
                "No CMORPH grid file was found for this BASE ROW_ID",
            )
        )
    for row_id in sorted(found_set - expected_set):
        errors.append(
            make_error(
                year,
                row_id,
                file_map[row_id],
                "UNEXPECTED_ROW_ID",
                "Grid-file ROW_ID is not expected for this year",
            )
        )

    records = []
    for row_id in sorted(expected_set & found_set):
        file_path = file_map[row_id]
        try:
            records.append(summarise_grid_file(file_path, year))
        except Exception as error:
            errors.append(
                make_error(year, row_id, file_path, type(error).__name__, str(error))
            )

    result["PROCESSED_FILES"] = len(records)
    result["NAN_GRID_POINTS"] = int(
        sum(record["NAN_RAIN_POINT"] for record in records)
    )
    result["ERROR_COUNT"] = len(errors)
    if errors:
        write_csv_atomic(pd.DataFrame(errors), error_path)
        result["STATUS"] = "FAILED"
        return result
    if not records:
        result["ERROR_COUNT"] = 1
        result["STATUS"] = "FAILED"
        write_csv_atomic(
            pd.DataFrame(
                [
                    make_error(
                        year,
                        np.nan,
                        year_dir,
                        "EMPTY_YEAR_RESULT",
                        "No annual summary records were generated",
                    )
                ]
            ),
            error_path,
        )
        return result

    summary_df = pd.DataFrame(records)[ALL_SUMMARY_COLUMNS]
    summary_df = summary_df.sort_values("ROW_ID").reset_index(drop=True)
    actual_set = set(summary_df["ROW_ID"].astype(np.int64))
    if summary_df["ROW_ID"].duplicated().any() or actual_set != expected_set:
        result["ERROR_COUNT"] = 1
        result["STATUS"] = "FAILED"
        write_csv_atomic(
            pd.DataFrame(
                [
                    make_error(
                        year,
                        np.nan,
                        year_dir,
                        "ANNUAL_ID_VALIDATION_ERROR",
                        "Annual result ROW_ID values do not match expected values",
                    )
                ]
            ),
            error_path,
        )
        return result

    write_gzip_csv_atomic(summary_df, cache_path)
    result["STATUS"] = "SUCCESS"
    return result


# ============================================================
# 8. Combine annual caches and write threshold tables
# ============================================================

def combine_year_caches(year_tasks, expected_row_ids):
    frames = []
    for year, _, year_row_ids in tqdm(
        year_tasks, desc="Reading annual caches", unit="year"
    ):
        cache_path = YEAR_CACHE_DIR / f"summary_{year}.csv.gz"
        if not validate_year_cache(cache_path, year_row_ids):
            raise RuntimeError(f"Annual cache validation failed: {cache_path}")
        frames.append(pd.read_csv(cache_path, low_memory=False))

    summary_df = pd.concat(frames, ignore_index=True)
    summary_df["ROW_ID"] = pd.to_numeric(
        summary_df["ROW_ID"], errors="raise"
    ).astype(np.int64)
    summary_df = summary_df.sort_values("ROW_ID").reset_index(drop=True)

    expected = np.sort(np.asarray(expected_row_ids, dtype=np.int64))
    actual = summary_df["ROW_ID"].to_numpy(dtype=np.int64)
    if len(summary_df) != len(expected):
        raise RuntimeError(
            f"Combined summary row count mismatch: {len(summary_df)} versus {len(expected)}"
        )
    if summary_df["ROW_ID"].duplicated().any():
        raise RuntimeError("Duplicate ROW_ID values in the combined summary")
    if not np.array_equal(actual, expected):
        raise RuntimeError("Combined summary ROW_ID values do not match CMORPH-period BASE")
    return summary_df


def create_final_threshold_tables(base_df, summary_df):
    outputs = []
    base_output = base_df.drop(columns=["YEAR"], errors="ignore").copy()
    for threshold in THRESHOLDS:
        label = threshold_label(threshold)
        metric_columns = build_threshold_columns(threshold)
        threshold_summary = summary_df[metric_columns].copy()
        final_df = base_output.merge(
            threshold_summary,
            on="ROW_ID",
            how="left",
            validate="one_to_one",
            sort=False,
        )
        if len(final_df) != len(base_output):
            raise RuntimeError(f"Merged row count changed for threshold {label}")
        metric_only = [column for column in metric_columns if column != "ROW_ID"]
        completely_missing = final_df[metric_only].isna().all(axis=1)
        if completely_missing.any():
            ids = final_df.loc[completely_missing, "ROW_ID"].head(20).tolist()
            raise RuntimeError(f"Rows without summary metrics for threshold {label}: {ids}")

        output_path = FINAL_OUTPUT_DIR / (
            f"PRE_DATA_IBT_{CMORPH_START_YEAR}_{CMORPH_END_YEAR}_"
            f"CMORPH_THRESHOLD_{label}.csv"
        )
        print(f"Writing threshold {label}: {output_path}")
        write_csv_atomic(
            final_df,
            output_path,
            date_format="%Y-%m-%d %H:%M:%S",
        )
        outputs.append(output_path)
        del final_df, threshold_summary
    return outputs


def save_overall_log(results):
    log_df = pd.DataFrame(results).sort_values("YEAR").reset_index(drop=True)
    log_path = LOG_DIR / "year_processing_log.csv"
    write_csv_atomic(log_df, log_path)
    return log_df, log_path


# ============================================================
# 9. Main
# ============================================================

def main():
    for directory in [SUMMARY_ROOT, YEAR_CACHE_DIR, LOG_DIR, FINAL_OUTPUT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    base_df = read_base_table()
    year_tasks = build_year_tasks(base_df)

    print("\n" + "=" * 80)
    print("Starting CMORPH threshold summary calculation")
    print("=" * 80)
    print("Thresholds (mm/3h): " + ", ".join(map(threshold_label, THRESHOLDS)))
    print(f"Worker processes: {MAX_WORKERS}")
    print(f"Grid input directory: {CMORPH_GRID_DIR}")
    print(f"Annual cache directory: {YEAR_CACHE_DIR}")
    print("NaN policy: exclude NaN grid cells; retain the TC record")

    results = []
    with Pool(processes=MAX_WORKERS, maxtasksperchild=2) as pool:
        iterator = pool.imap_unordered(
            process_year_task,
            year_tasks,
            chunksize=POOL_CHUNKSIZE,
        )
        for result in tqdm(
            iterator,
            total=len(year_tasks),
            desc="Processing years",
            unit="year",
        ):
            results.append(result)

    log_df, log_path = save_overall_log(results)
    failed_years = log_df.loc[log_df["STATUS"] == "FAILED", "YEAR"].astype(int).tolist()
    total_errors = int(log_df["ERROR_COUNT"].sum())

    print("\n" + "=" * 80)
    print("Year processing summary")
    print("=" * 80)
    print(f"Years processed: {len(log_df)}")
    print(f"Expected grid files: {int(log_df['EXPECTED_FILES'].sum())}")
    print(f"Found grid files: {int(log_df['FOUND_FILES'].sum())}")
    print(f"Successfully summarised files: {int(log_df['PROCESSED_FILES'].sum())}")
    print(f"Reused annual caches: {int(log_df['CACHE_REUSED'].sum())}")
    print(f"Excluded NaN grid cells: {int(log_df['NAN_GRID_POINTS'].sum())}")
    print(f"Errors: {total_errors}")
    print(f"Year processing log: {log_path}")
    if failed_years:
        print("Failed years: " + ", ".join(map(str, failed_years)))
    if total_errors > 0 and FAIL_ON_FILE_ERROR:
        raise RuntimeError(
            f"Grid-file errors were detected. Review logs in {LOG_DIR}"
        )

    print("\n" + "=" * 80)
    print("Combining annual summary caches")
    print("=" * 80)
    summary_df = combine_year_caches(
        year_tasks,
        base_df["ROW_ID"].to_numpy(dtype=np.int64),
    )
    print(f"Combined summary rows: {len(summary_df)}")
    print(f"Combined summary columns: {len(summary_df.columns)}")

    print("\n" + "=" * 80)
    print("Creating threshold-specific CMORPH-period BASE tables")
    print("=" * 80)
    output_paths = create_final_threshold_tables(base_df, summary_df)

    print("\n" + "=" * 80)
    print("Processing completed successfully")
    print("=" * 80)
    print(f"Final output files: {len(output_paths)}")
    for path in output_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
