"""Rebuild the sample tables for Extended Data Figs. 1 and 2."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import EX_FIG1A as short_window
import EX_FIG1B as long_window
import EX_FIG1C as overlap
import EX_FIG2A as products
import EX_FIG2B as thresholds


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "Data/Figure_data/Revision/Extended_data"
VORTICITY = PROJECT / "Data/Processed/Revision/MSWEP_Vorticity/Global_R30/R30_PAIRED_WINDOWS.csv"


def extended_1():
    samples = []
    for letter, module in (("a", short_window), ("b", long_window), ("c", overlap)):
        full = module.read_and_validate_data()
        if letter == "c":
            stats = module.calculate_statistics(full)
        else:
            full = module.assign_intensity_groups(full)
            stats = module.calculate_group_statistics(full)
        trimmed = module.build_trimmed_violin_data(full, stats)
        for order, label in enumerate(module.GROUP_LABELS):
            values = full.loc[full[module.GROUP_COLUMN].eq(label), module.TARGET_COLUMN].to_numpy()
            central = trimmed.loc[trimmed[module.GROUP_COLUMN].eq(label), module.TARGET_COLUMN].to_numpy()
            include = np.isin(values, central)
            np.testing.assert_array_equal(values[include], central)
            samples.append(pd.DataFrame(dict(PANEL=letter, GROUP_ORDER=order, GROUP_LABEL=label,
                                             DELTA_R30_KM=values, IN_VIOLIN=include)))
    return pd.concat(samples, ignore_index=True)


def extended_2(paired_r30):
    windows = pd.read_csv(paired_r30)
    paired = windows.loc[windows.PHYSICS_COMMON_VALID]
    product_data = products.build_all_samples()
    threshold_data = thresholds.build_all_samples()
    reference = threshold_data.loc[threshold_data[thresholds.GROUP_COLUMN].eq("30"), thresholds.TARGET_COLUMN]
    np.testing.assert_allclose(reference, windows.DIFF_MSWEP_DIST_30, rtol=0, atol=1e-7)
    rainfall_thresholds = [threshold_data.loc[threshold_data[thresholds.GROUP_COLUMN].eq(label), thresholds.TARGET_COLUMN]
                           for label in thresholds.GROUP_LABELS]
    rainfall_thresholds.append(paired.physics_delta_R30_km)
    panel_groups = (
        ("a", products.GROUP_LABELS, [product_data.loc[product_data[products.GROUP_COLUMN].eq(label),
                                                       products.TARGET_COLUMN] for label in products.GROUP_LABELS]),
        ("b", [*thresholds.GROUP_LABELS, "Physics-based"], rainfall_thresholds),
    )
    samples = []
    for panel, labels, groups in panel_groups:
        for order, (label, values) in enumerate(zip(labels, groups)):
            samples.append(pd.DataFrame(dict(PANEL=panel, GROUP_ORDER=order, GROUP_LABEL=label,
                                             DELTA_R30_KM=values.to_numpy())))
    return pd.concat(samples, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--windows-root", type=Path, help="Root containing the recalculated 12H, 24H and 36H directories")
    parser.add_argument("--overlap", type=Path, default=overlap.INPUT_CSV)
    parser.add_argument("--imerg", type=Path, default=products.IMERG_SOURCE)
    parser.add_argument("--cmorph", type=Path, default=products.CMORPH_SOURCE)
    parser.add_argument("--paired-r30", type=Path, default=VORTICITY)
    args = parser.parse_args()
    if args.windows_root:
        short_window.INPUT_CSV = args.windows_root / "12H" / short_window.INPUT_CSV.name
        long_window.INPUT_CSV = args.windows_root / "36H" / long_window.INPUT_CSV.name
        products.MSWEP_24H_CLEANED = args.windows_root / "24H" / products.MSWEP_24H_CLEANED.name
        thresholds.INPUT_FILES = {key: args.windows_root / "24H" / path.name
                                  for key, path in thresholds.INPUT_FILES.items()}
    overlap.INPUT_CSV = args.overlap
    products.IMERG_SOURCE = args.imerg
    products.CMORPH_SOURCE = args.cmorph
    tables = {"EX_FIG1_SAMPLES.csv": extended_1(), "EX_FIG2_SAMPLES.csv": extended_2(args.paired_r30)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output_dir / name, index=False)
    print("Rebuilt the two Extended Data sensitivity sample tables.")


if __name__ == "__main__":
    main()
