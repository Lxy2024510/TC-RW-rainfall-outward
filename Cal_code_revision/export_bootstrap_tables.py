"""Place the recomputed MSWEP and ERA5 bootstrap tables in the plotting layout."""

import argparse
from pathlib import Path
from shutil import copyfile


PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = Path("Processed")
FIGURE2 = Path("Figure_data/Revision/Main_fig2")
RAIN_DIR = "MSWEP/Bootstrap/Area/TH30"
RAIN_OUT = "MSWEP_BOOTSTRAP_RESULTS/TH30"
W500 = "W500_REVERSED_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv"
W700 = "W700_REVERSED_1982_2024_BOOTSTRAP_LONG.csv"
CONV = "CONVERGENCE_LAYERS_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv"
MASS = "RADIAL_MASS_FLUX_RW_STEADY_RI_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv"


def tables():
    for coast in ("OPEN_OCEAN", "NEARSHORE"):
        name = f"PRE_DATA_IBT_1982_2024_MSWEP_TH30_{coast}_AREA_BOOTSTRAP_TABLE.csv"
        yield PROCESSED / RAIN_DIR / name, PROCESSED / RAIN_OUT / name
        if coast == "OPEN_OCEAN":
            yield PROCESSED / RAIN_DIR / name, FIGURE2 / name
    for folder, result, name in (
        ("W500", "MSWEP_W500_BOOTSTRAP_RESULTS", W500),
        ("W700", "MSWEP_W700_BOOTSTRAP_RESULTS", W700),
        ("Convergence", "MSWEP_CONVERGENCE_LAYERS_BOOTSTRAP_RESULTS", CONV),
        ("Mass_flux", "ERA5/MASS_FLUX_BOOTSTRAP_RESULTS_CLOSED_RINGS", MASS),
    ):
        source = PROCESSED / "ERA5" / folder / "Bootstrap" / name
        yield source, PROCESSED / result / name
        if folder in ("W500", "Convergence"):
            yield source, FIGURE2 / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT / "Data")
    parser.add_argument("--output-root", type=Path, required=True, help="A separate directory for the reconstructed data")
    args = parser.parse_args()
    paths = [(args.data_root / source, args.output_root / target) for source, target in tables()]
    missing = sorted({source for source, target in paths if not source.is_file()})
    if missing:
        parser.error("Run the numbered bootstrap stages first. Missing inputs:\n" + "\n".join(map(str, missing)))
    existing = [target for source, target in paths if target.exists()]
    if existing:
        parser.error("The export directory already contains: " + ", ".join(map(str, existing)))
    for source, target in paths:
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)
    print(f"Exported {len(paths)} tables.")


if __name__ == "__main__":
    main()
