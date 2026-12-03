"""Plot the revised main Fig. 2d from the WRF mass-transport diagnostics."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "WRF_revision"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Main" / "Fig2_panels"
SOURCE_SCRIPT = PROJECT_ROOT / "Plot_code_revision" / "Support" / "WRF" / "FIG2d_EFIG7efg.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--source-script", type=Path, default=SOURCE_SCRIPT)
    args = parser.parse_args()

    figure = build_panel(args.data_dir, args.source_script)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(args.output_dir / f"FIG2D.{extension}", dpi=300, facecolor="white")
    plt.close(figure)


def build_panel(data_dir=DATA_DIR, source_script=SOURCE_SCRIPT):
    source = run_path(str(source_script))
    source["setup_strict_arial"]()
    samples = source["load_radial"](data_dir)
    # Compensate for panel scaling in MAIN_FIG2.py.
    figure, _ = source["build_panel"](
        samples, "radial", source["RADIAL_REGIONS"], "FIG2D",
        colors={"CTRL": "#56A1B8", "EXP": "#DEAEC3", "EXP-CTRL": "#7F7F7F"},
        legend_y=1.012, font_size=15.826,
    )
    return figure


if __name__ == "__main__":
    main()
