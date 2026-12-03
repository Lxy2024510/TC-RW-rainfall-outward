"""Rebuild the first-RW composite tables from the archived event-level records."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
RECORDS = PROJECT / "Data/Processed/Revision/First_RW_384"
OUTPUT = PROJECT / "Data/Figure_data/Revision/First_RW_384"
HOURS = np.arange(0, 25, 3)
N_TC, DRAWS, SEED = 384, 5000, 20261111
F200, F500, NET = "F200_500_PB_KG_S", "F500_500_PB_KG_S", "F500_MINUS_F200_500_PB_KG_S"
RAIN = "MSWEP_AREA_30_200_500"
CONVERGENCE = "CONV_AW_500_PB_R200_500"
UPWARD = "UPWARD_MINUS_OMEGA500_200_500"
CP = "CP_AWMEAN_200_500_MM_3H"
KEYS = ["SID", "EVENT_ID", "ROW_ID", "ISO_TIME", "RELATIVE_HOUR"]


def load_records(directory):
    names = {
        "rain": "Cohort/SELECTED_384_TC_0_24H_RECORDS.csv",
        "flux": "Mass_flux_500PB/FLUX_384_MATCHED.csv",
        "convergence": "Convergence_500PB/CONVERGENCE_384_JOIN.csv",
        "w500": "W500/SELECTED_384_TC_W500_0_24H_RECORDS.csv",
        "cp": "ERA5_CP/MATCHED_384_TC_OUTER_CP_RECORDS.csv",
    }
    frames = {key: pd.read_csv(directory / name, parse_dates=["ISO_TIME"])
              for key, name in names.items()}
    cohort = frames["rain"][KEYS].sort_values(KEYS).reset_index(drop=True)
    for frame in frames.values():
        actual = frame[KEYS].sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, cohort, check_dtype=False)
    if cohort.SID.nunique() != N_TC or cohort.duplicated(["SID", "RELATIVE_HOUR"]).any():
        raise ValueError("Expected one record per TC and relative hour for 384 TCs")
    flux = frames["flux"]
    net = flux[F500] - flux[F200]
    tolerance = 6e-10 * flux[[F200, F500, NET]].abs().sum(axis=1) + 1e-5
    if not (net - flux[NET]).abs().le(tolerance).all():
        raise ValueError("Radial mass flux does not match the archived net flux")
    flux[NET] = net
    return frames


def matrix(records, field):
    values = records.pivot(index="SID", columns="RELATIVE_HOUR", values=field)
    values = values.sort_index().reindex(columns=HOURS).to_numpy()
    if values.shape != (N_TC, len(HOURS)) or not np.isfinite(values).all():
        raise ValueError(f"Incomplete {field} time series")
    return values


def estimate(values, counts):
    draws = counts @ values / N_TC
    low, high = np.quantile(draws, [.025, .975], axis=0)
    return values.mean(axis=0), low, high, draws.std(axis=0, ddof=1)


def build_tables(frames):
    counts = np.random.default_rng(SEED).multinomial(N_TC, np.full(N_TC, 1/N_TC), size=DRAWS)
    coords = dict(RELATIVE_HOUR=HOURS, N_TC=N_TC)
    wind = estimate(matrix(frames["rain"], "USA_WIND"), counts)
    rain = estimate(matrix(frames["rain"], RAIN), counts)
    rain_table = pd.DataFrame(coords)
    for name, values in (("INTENSITY_KT", wind), ("RAIN_AREA_30_200_500_KM2", rain)):
        for suffix, series in zip(("MEAN", "CI95_LOWER", "CI95_UPPER", "BOOTSTRAP_SE"), values):
            rain_table[f"{name}_{suffix}"] = series
    flux = pd.DataFrame(coords)
    for field in (F200, F500, NET):
        for suffix, series in zip(("MEAN", "CI95_LOWER", "CI95_UPPER"), estimate(matrix(frames["flux"], field), counts)):
            flux[f"{field}_{suffix}"] = series
    conv = estimate(matrix(frames["convergence"], CONVERGENCE), counts)
    convergence = pd.DataFrame(coords)
    for label, unit, values in (("CONVERGENCE_500_PB_200_500", "S_INV", conv), ("HEAVY_RAIN_AREA_200_500", "KM2", rain)):
        for suffix, series in zip(("MEAN", "CI95_LOWER", "CI95_UPPER"), values):
            convergence[f"{label}_{suffix}_{unit}"] = series
    upward = matrix(frames["w500"], UPWARD)
    mean, low, high, se = estimate(upward, counts)
    omega = pd.DataFrame(dict(
        **coords, UPWARD_MINUS_OMEGA500_MEAN_PA_S=mean, UPWARD_MINUS_OMEGA500_CI95_LOWER_PA_S=low,
        UPWARD_MINUS_OMEGA500_CI95_UPPER_PA_S=high, UPWARD_MINUS_OMEGA500_SD_PA_S=upward.std(axis=0, ddof=1),
        BOOTSTRAP_SE_PA_S=se, ORIGINAL_OMEGA500_MEAN_PA_S=-mean,
        ORIGINAL_OMEGA500_CI95_LOWER_PA_S=-high, ORIGINAL_OMEGA500_CI95_UPPER_PA_S=-low,
    ))
    cp = matrix(frames["cp"], CP)
    mean, low, high, _ = estimate(cp, counts)
    change = cp - cp[:, [0]]
    change_mean, change_low, change_high, _ = estimate(change, counts)
    precipitation = pd.DataFrame(dict(
        RELATIVE_START_H=HOURS, RELATIVE_END_H=HOURS + 3, FULLY_WITHIN_RW_0_24H=HOURS < 24, N_TC=N_TC,
        CP_MEAN_MM_3H=mean, CP_CI95_LOWER_MM_3H=low, CP_CI95_UPPER_MM_3H=high,
        PAIRED_CHANGE_FROM_0_3H_MM_3H=change_mean, PAIRED_CHANGE_CI95_LOWER_MM_3H=change_low,
        PAIRED_CHANGE_CI95_UPPER_MM_3H=change_high, N_TC_LOWER_THAN_0_3H=(change < 0).sum(axis=0),
        N_TC_ZERO_CP=(cp == 0).sum(axis=0),
    ))
    return {
        "Rain_intensity/MEAN_AND_BOOTSTRAP_95CI_BY_RELATIVE_HOUR.csv": rain_table,
        "Mass_flux_500PB/MEAN_MASS_FLUX_AND_BOOTSTRAP_95CI.csv": flux,
        "Convergence_500PB/MEAN_RAIN_CONVERGENCE_AND_BOOTSTRAP_95CI.csv": convergence,
        "W500/MEAN_W500_AND_BOOTSTRAP_95CI_BY_RELATIVE_HOUR.csv": omega,
        "ERA5_CP/CP_OUTER_200_500_384_TIMESERIES_AND_95CI.csv": precipitation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    tables = build_tables(load_records(args.records))
    for name, table in tables.items():
        path = args.output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
    print(f"Rebuilt {len(tables)} tables for {N_TC} TCs.")


if __name__ == "__main__":
    main()
