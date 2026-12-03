import gzip
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. Paths and parameters
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_CSV = (
    PROJECT_ROOT
    / "Data"
    / "Processed"
    / "IBTrACS"
    / "PRE_DATA_IBT_1982_2024_BASE.csv"
)
CMORPH_BASE_DIR = PROJECT_ROOT / "Data" / "Raw" / "CMORPH" / "CMORPH_3h"
OUTPUT_BASE_DIR = (
    PROJECT_ROOT / "Data" / "Processed" / "CMORPH" / "Grids_500KM"
)
LOG_DIR = OUTPUT_BASE_DIR / "_logs"

EARTH_RADIUS_KM = 6371.0
RADIUS_KM = 500.0
CMORPH_START_YEAR = 1998
CMORPH_END_YEAR = 2024

MAX_WORKERS = 24
POOL_CHUNKSIZE = 1
GZIP_COMPRESS_LEVEL = 1
SKIP_EXISTING = True

# Validate a small sample first; set to False for the full run.
TEST_MODE = False
TEST_MAX_ROWS = 500

OUTPUT_COLUMNS = [
    "LAT",
    "LON",
    "PRECIP_3H",
    "DIST_KM",
    "AREA_KM2",
    "RAIN_VOLUME_M3",
]


# ============================================================
# 2. General helpers
# ============================================================

def normalize_longitude(lon):
    return ((float(lon) + 180.0) % 360.0) - 180.0


def angular_lon_difference(lon_array, center_lon):
    return ((lon_array - center_lon + 180.0) % 360.0) - 180.0


def rain_time_id_to_timestamp(rain_time_id):
    date_value = pd.to_datetime(rain_time_id[:7], format="%Y%j", errors="raise")
    return date_value + pd.Timedelta(hours=int(rain_time_id[8:10]))


def calculate_grid_area_km2(lat_centers, d_lat_deg, d_lon_deg):
    half_dlat = d_lat_deg / 2.0
    lat_north = np.minimum(90.0, lat_centers + half_dlat)
    lat_south = np.maximum(-90.0, lat_centers - half_dlat)
    return (
        EARTH_RADIUS_KM**2
        * np.radians(d_lon_deg)
        * np.abs(
            np.sin(np.radians(lat_north))
            - np.sin(np.radians(lat_south))
        )
    )


def calculate_distance_grid_km(lat_values, lon_values, center_lat, center_lon):
    grid_lat_rad = np.radians(lat_values[:, None])
    grid_lon_rad = np.radians(lon_values[None, :])
    center_lat_rad = np.radians(center_lat)
    center_lon_rad = np.radians(center_lon)
    dlat = grid_lat_rad - center_lat_rad
    dlon = (grid_lon_rad - center_lon_rad + np.pi) % (2.0 * np.pi) - np.pi
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(center_lat_rad)
        * np.cos(grid_lat_rad)
        * np.sin(dlon / 2.0) ** 2
    )
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_output_path(row_id, rain_time_id):
    return (
        OUTPUT_BASE_DIR
        / rain_time_id[:4]
        / f"row_{row_id:09d}_{rain_time_id}.csv.gz"
    )


def output_is_complete(output_path):
    if not output_path.exists():
        return False
    try:
        if output_path.stat().st_size == 0:
            return False
        with gzip.open(output_path, "rt", encoding="utf-8") as file_obj:
            header = file_obj.readline().strip().split(",")
        return header == OUTPUT_COLUMNS
    except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError):
        return False


def write_csv_gzip_atomic(df, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    try:
        with gzip.open(
            temp_path,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=GZIP_COMPRESS_LEVEL,
        ) as gzip_file:
            df.to_csv(
                gzip_file,
                index=False,
                columns=OUTPUT_COLUMNS,
                float_format="%.10g",
            )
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
# 3. Read and validate the IBTrACS base table
# ============================================================

def read_and_validate_base_csv():
    print("=" * 80)
    print("Reading and validating the BASE CSV for CMORPH")
    print("=" * 80)

    if not BASE_CSV.exists():
        raise FileNotFoundError(f"BASE CSV does not exist: {BASE_CSV}")

    df = pd.read_csv(
        BASE_CSV,
        dtype={"SID": "string", "RAIN_TIME_ID": "string"},
        low_memory=False,
    )
    required = {"SID", "ISO_TIME", "RAIN_TIME_ID", "USA_LAT", "USA_LON"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError("Missing BASE columns: " + ", ".join(sorted(missing)))

    df = df.reset_index(drop=True)
    df.insert(0, "ROW_ID", np.arange(len(df), dtype=np.int64))
    df["USA_LAT"] = pd.to_numeric(df["USA_LAT"], errors="coerce")
    df["USA_LON"] = pd.to_numeric(df["USA_LON"], errors="coerce")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")

    invalid_required = (
        df["ISO_TIME"].isna()
        | df["RAIN_TIME_ID"].isna()
        | df["USA_LAT"].isna()
        | df["USA_LON"].isna()
    )
    if invalid_required.any():
        examples = df.loc[
            invalid_required,
            ["ROW_ID", "SID", "ISO_TIME", "RAIN_TIME_ID", "USA_LAT", "USA_LON"],
        ].head(20).to_dict("records")
        raise ValueError(
            f"Invalid required fields: {int(invalid_required.sum())}; examples={examples}"
        )

    invalid_lat = ~df["USA_LAT"].between(-90.0, 90.0)
    if invalid_lat.any():
        raise ValueError(
            f"Out-of-range latitudes: {int(invalid_lat.sum())}; "
            f"examples={df.loc[invalid_lat, ['ROW_ID', 'USA_LAT']].head(20).to_dict('records')}"
        )

    df["USA_LON"] = ((df["USA_LON"] + 180.0) % 360.0) - 180.0
    valid_format = df["RAIN_TIME_ID"].str.fullmatch(r"\d{7}\.\d{2}", na=False)
    if not valid_format.all():
        raise ValueError(
            "Invalid RAIN_TIME_ID format; examples="
            + str(df.loc[~valid_format, ["ROW_ID", "RAIN_TIME_ID"]].head(20).to_dict("records"))
        )

    invalid_ids = []
    for rain_id in df["RAIN_TIME_ID"].drop_duplicates():
        try:
            parsed = rain_time_id_to_timestamp(rain_id)
            if parsed.strftime("%Y%j.%H") != rain_id or parsed.hour % 3 != 0:
                invalid_ids.append(rain_id)
        except Exception:
            invalid_ids.append(rain_id)
    if invalid_ids:
        raise ValueError(
            "RAIN_TIME_ID contains invalid calendar values or non-3-hour times: "
            f"{invalid_ids[:20]}"
        )

    expected_ids = df["ISO_TIME"].dt.strftime("%Y%j.%H")
    mismatch = expected_ids != df["RAIN_TIME_ID"]
    if mismatch.any():
        examples = df.loc[mismatch, ["ROW_ID", "ISO_TIME", "RAIN_TIME_ID"]].copy()
        examples["EXPECTED_RAIN_TIME_ID"] = expected_ids[mismatch]
        raise ValueError(
            f"ISO_TIME and RAIN_TIME_ID mismatch: {int(mismatch.sum())}; "
            f"examples={examples.head(20).to_dict('records')}"
        )

    duplicate = df.duplicated(["SID", "ISO_TIME"], keep=False)
    if duplicate.any():
        raise ValueError(
            f"Duplicate SID + ISO_TIME records: {int(duplicate.sum())}; "
            f"examples={df.loc[duplicate, ['ROW_ID', 'SID', 'ISO_TIME']].head(20).to_dict('records')}"
        )

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    outside_period = ~df["ISO_TIME"].dt.year.between(
        CMORPH_START_YEAR, CMORPH_END_YEAR, inclusive="both"
    )
    if outside_period.any():
        excluded_path = LOG_DIR / "records_outside_cmorph_1998_2024.csv"
        df.loc[outside_period].to_csv(excluded_path, index=False)
        print(f"Excluded records outside 1998-2024: {int(outside_period.sum())}")
        print(f"Audit file: {excluded_path}")
        df = df.loc[~outside_period].copy()

    print(f"CMORPH-period TC records: {len(df)}")
    print(f"Unique RAIN_TIME_ID values: {df['RAIN_TIME_ID'].nunique()}")

    if TEST_MODE:
        df = df.iloc[: min(TEST_MAX_ROWS, len(df))].copy()
        print(f"TEST_MODE enabled: processing the first {len(df)} records")
    else:
        print("TEST_MODE disabled: processing the full CMORPH-period dataset")
    return df


def generate_tasks(df):
    for rain_time_id, group in df.groupby("RAIN_TIME_ID", sort=True):
        records = [
            (int(row.ROW_ID), float(row.USA_LAT), float(row.USA_LON))
            for row in group.itertuples(index=False)
        ]
        yield str(rain_time_id), records


# ============================================================
# 4. Extract one TC-centred 500-km grid
# ============================================================

def extract_tc_grid(
    precipitation,
    all_lat,
    all_lon,
    d_lat_deg,
    d_lon_deg,
    center_lat,
    center_lon,
):
    center_lon = normalize_longitude(center_lon)
    radius_lat_deg = np.degrees(RADIUS_KM / EARTH_RADIUS_KM)

    # CMORPH covers about 60 S to 60 N. A circle crossing this edge is
    # retained using its available portion and flagged in the task log.
    coverage_truncated = bool(
        center_lat - radius_lat_deg < float(np.min(all_lat)) - d_lat_deg / 2.0
        or center_lat + radius_lat_deg > float(np.max(all_lat)) + d_lat_deg / 2.0
    )

    lat_margin_deg = radius_lat_deg + d_lat_deg / 2.0 + 0.05
    lat_indices = np.flatnonzero(np.abs(all_lat - center_lat) <= lat_margin_deg)
    if lat_indices.size == 0:
        return None, coverage_truncated

    candidate_lat = all_lat[lat_indices]
    max_abs_lat = min(89.999, float(np.max(np.abs(candidate_lat))))
    cos_lat = np.cos(np.radians(max_abs_lat))
    if cos_lat <= 1e-6:
        lon_mask = np.ones(all_lon.shape, dtype=bool)
    else:
        lon_margin_deg = radius_lat_deg / cos_lat + d_lon_deg / 2.0 + 0.05
        lon_mask = (
            np.ones(all_lon.shape, dtype=bool)
            if lon_margin_deg >= 180.0
            else np.abs(angular_lon_difference(all_lon, center_lon)) <= lon_margin_deg
        )
    lon_indices = np.flatnonzero(lon_mask)
    if lon_indices.size == 0:
        return None, coverage_truncated

    candidate_lon = all_lon[lon_indices]
    distance_grid = calculate_distance_grid_km(
        candidate_lat, candidate_lon, center_lat, center_lon
    )
    radius_mask = distance_grid <= RADIUS_KM
    if not radius_mask.any():
        return None, coverage_truncated

    precip_subset = np.asarray(
        precipitation.isel(lat=lat_indices, lon=lon_indices).load().values,
        dtype=np.float32,
    )
    expected_shape = (len(candidate_lat), len(candidate_lon))
    if precip_subset.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected precipitation shape {precip_subset.shape}; expected {expected_shape}"
        )

    lat_grid = np.broadcast_to(candidate_lat[:, None], distance_grid.shape)
    lon_grid = np.broadcast_to(candidate_lon[None, :], distance_grid.shape)
    area_by_lat = calculate_grid_area_km2(candidate_lat, d_lat_deg, d_lon_deg)
    area_grid = np.broadcast_to(area_by_lat[:, None], distance_grid.shape)

    selected_precip = precip_subset[radius_mask]
    selected_area = area_grid[radius_mask]
    # CMORPH precipitation is already a 3-hour accumulation in mm.
    rain_volume_m3 = (
        selected_precip.astype(np.float64)
        * selected_area.astype(np.float64)
        * 1000.0
    )

    result = pd.DataFrame(
        {
            "LAT": lat_grid[radius_mask].astype(np.float32),
            "LON": lon_grid[radius_mask].astype(np.float32),
            "PRECIP_3H": selected_precip.astype(np.float32),
            "DIST_KM": distance_grid[radius_mask].astype(np.float32),
            "AREA_KM2": selected_area.astype(np.float32),
            "RAIN_VOLUME_M3": rain_volume_m3,
        }
    )
    return (
        result.sort_values("DIST_KM", kind="mergesort").reset_index(drop=True),
        coverage_truncated,
    )


# ============================================================
# 5. Process one CMORPH time file
# ============================================================

def process_single_rain_time(task):
    rain_time_id, records = task
    nc_path = CMORPH_BASE_DIR / rain_time_id[:4] / f"{rain_time_id}.nc"
    result_info = {
        "RAIN_TIME_ID": rain_time_id,
        "NC_PATH": str(nc_path),
        "TOTAL_RECORDS": len(records),
        "SUCCESS": 0,
        "SKIPPED_EXISTING": 0,
        "MISSING_FILE": 0,
        "OUTSIDE_DATA_COVERAGE": 0,
        "PARTIAL_COVERAGE": 0,
        "FAILED": 0,
        "NAN_PRECIP_GRIDS": 0,
        "OUTPUT_GRIDS": 0,
        "STATUS": "UNKNOWN",
        "ERROR": "",
    }

    if not nc_path.exists():
        result_info["MISSING_FILE"] = len(records)
        result_info["STATUS"] = "MISSING_FILE"
        return result_info

    pending = []
    for record in records:
        output_path = build_output_path(record[0], rain_time_id)
        if SKIP_EXISTING and output_is_complete(output_path):
            result_info["SKIPPED_EXISTING"] += 1
        else:
            pending.append(record)
    if not pending:
        result_info["STATUS"] = "ALL_EXISTING"
        return result_info

    try:
        with xr.open_dataset(
            nc_path,
            decode_times=False,
            mask_and_scale=True,
            cache=False,
        ) as ds:
            missing_coords = {"lat", "lon"}.difference(ds.coords)
            if missing_coords:
                raise KeyError("Missing coordinates: " + ", ".join(sorted(missing_coords)))
            if "precipitation" not in ds:
                raise KeyError("NetCDF does not contain precipitation")

            all_lat = np.asarray(ds["lat"].values, dtype=np.float64)
            all_lon = np.asarray(ds["lon"].values, dtype=np.float64)
            if all_lat.ndim != 1 or all_lon.ndim != 1:
                raise ValueError("lat and lon must be one-dimensional")
            if len(all_lat) < 2 or len(all_lon) < 2:
                raise ValueError("Latitude or longitude coordinate is too short")
            if not np.isfinite(all_lat).all() or not np.isfinite(all_lon).all():
                raise ValueError("Latitude or longitude contains non-finite values")

            lat_steps = np.abs(np.diff(all_lat))
            lon_steps = np.abs(np.diff(all_lon))
            d_lat_deg = float(np.median(lat_steps))
            d_lon_deg = float(np.median(lon_steps))
            if d_lat_deg <= 0 or d_lon_deg <= 0:
                raise ValueError(f"Invalid resolution: {d_lat_deg}, {d_lon_deg}")
            if not np.allclose(lat_steps, d_lat_deg, rtol=1e-4, atol=1e-7):
                raise ValueError("Latitude coordinate is not regularly spaced")
            if not np.allclose(lon_steps, d_lon_deg, rtol=1e-4, atol=1e-7):
                raise ValueError("Longitude coordinate is not regularly spaced")

            precipitation = ds["precipitation"]
            if set(precipitation.dims) != {"lat", "lon"}:
                raise ValueError(
                    f"Unexpected precipitation dimensions: {precipitation.dims}"
                )
            precipitation = precipitation.transpose("lat", "lon")

            for row_id, center_lat, center_lon in pending:
                try:
                    grid, truncated = extract_tc_grid(
                        precipitation,
                        all_lat,
                        all_lon,
                        d_lat_deg,
                        d_lon_deg,
                        center_lat,
                        center_lon,
                    )
                    if grid is None or grid.empty:
                        result_info["OUTSIDE_DATA_COVERAGE"] += 1
                        continue
                    if truncated:
                        result_info["PARTIAL_COVERAGE"] += 1

                    result_info["NAN_PRECIP_GRIDS"] += int(
                        grid["PRECIP_3H"].isna().sum()
                    )
                    result_info["OUTPUT_GRIDS"] += len(grid)
                    write_csv_gzip_atomic(grid, build_output_path(row_id, rain_time_id))
                    result_info["SUCCESS"] += 1
                except Exception as row_error:
                    result_info["FAILED"] += 1
                    message = (
                        f"ROW_ID={row_id}: {type(row_error).__name__}: {row_error}"
                    )
                    result_info["ERROR"] += (" | " if result_info["ERROR"] else "") + message

        if result_info["FAILED"]:
            result_info["STATUS"] = "PARTIAL_FAILURE"
        elif result_info["OUTSIDE_DATA_COVERAGE"]:
            result_info["STATUS"] = "PARTIAL_OR_OUTSIDE_COVERAGE"
        elif result_info["SUCCESS"]:
            result_info["STATUS"] = "SUCCESS"
        else:
            result_info["STATUS"] = "NO_NEW_OUTPUT"
    except Exception as file_error:
        result_info["FAILED"] += len(pending)
        result_info["STATUS"] = "FILE_ERROR"
        result_info["ERROR"] = f"{type(file_error).__name__}: {file_error}"
    return result_info


# ============================================================
# 6. Logs and main program
# ============================================================

def save_processing_logs(results):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results).sort_values("RAIN_TIME_ID").reset_index(drop=True)
    task_log = LOG_DIR / "cmorph_processing_task_log.csv"
    error_log = LOG_DIR / "cmorph_processing_error_log.csv"
    summary_path = LOG_DIR / "cmorph_processing_summary.csv"
    results_df.to_csv(task_log, index=False)
    error_mask = results_df["STATUS"].isin(
        ["MISSING_FILE", "FILE_ERROR", "PARTIAL_FAILURE"]
    ) | (results_df["FAILED"] > 0)
    results_df.loc[error_mask].to_csv(error_log, index=False)

    sum_columns = [
        "TOTAL_RECORDS",
        "SUCCESS",
        "SKIPPED_EXISTING",
        "MISSING_FILE",
        "OUTSIDE_DATA_COVERAGE",
        "PARTIAL_COVERAGE",
        "FAILED",
        "OUTPUT_GRIDS",
        "NAN_PRECIP_GRIDS",
    ]
    summary = {"TASK_COUNT": int(len(results_df))}
    summary.update({name: int(results_df[name].sum()) for name in sum_columns})
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    return summary, task_log, error_log, summary_path


def main():
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    df = read_and_validate_base_csv()
    if df.empty:
        raise RuntimeError("No CMORPH-period records remain after filtering")

    total_tasks = int(df["RAIN_TIME_ID"].nunique())
    print("\n" + "=" * 80)
    print("Starting CMORPH 500-km grid extraction")
    print("=" * 80)
    print(f"TC records: {len(df)}")
    print(f"Time tasks: {total_tasks}")
    print(f"Worker processes: {MAX_WORKERS}")
    print(f"Extraction radius: {RADIUS_KM:.1f} km")
    print(f"CMORPH directory: {CMORPH_BASE_DIR}")
    print(f"Output directory: {OUTPUT_BASE_DIR}")
    print("CMORPH unit: mm/3h (no multiplication by 3)")

    results = []
    with Pool(processes=MAX_WORKERS, maxtasksperchild=500) as pool:
        iterator = pool.imap_unordered(
            process_single_rain_time,
            generate_tasks(df),
            chunksize=POOL_CHUNKSIZE,
        )
        for result in tqdm(iterator, total=total_tasks, desc="CMORPH time tasks", unit="time"):
            results.append(result)
    if not results:
        raise RuntimeError("No processing results were produced")

    summary, task_log, error_log, summary_path = save_processing_logs(results)
    print("\n" + "=" * 80)
    print("Processing completed")
    print("=" * 80)
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"Task log: {task_log}")
    print(f"Error log: {error_log}")
    print(f"Summary log: {summary_path}")
    if TEST_MODE:
        print("\nTEST_MODE is enabled. Validate outputs, then set TEST_MODE = False.")


if __name__ == "__main__":
    main()
