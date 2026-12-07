"""Draw the offshore-distance exposure comparison directly from the window data."""

import argparse
import sys
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Data"))
from Support.pdf_export import export_png


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
EXPOSURE_SCRIPT = PROJECT_ROOT / "Plot_code_revision" / "Extended Data" / "EXTENDED_DATA_FIG9.py"
DATA_DIR = PROJECT_ROOT / "Data" / "Processed" / "Revision" / "Exposure"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    style = run_path(str(EXPOSURE_SCRIPT))
    coast = style["load_coast_windows"](args.data_dir)
    summary = style["summarize_coast_windows"](coast)
    style["apply_plot_style"]()
    width, height = 898, 420
    left, bottom, frame_width, frame_height = 69.04, 33.987, 814.968, 333.756
    figure = plt.figure(figsize=(width / 72, height / 72))
    axis = figure.add_axes((left / width, bottom / height,
                            frame_width / width, frame_height / height))
    style["draw_coast_panel"](axis, summary)
    style["add_coast_legend"](figure, (left + frame_width / 2) / width,
                              (bottom + frame_height + 12) / height)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf_file = args.output_dir / "FIG_R9.pdf"
    figure.savefig(pdf_file, dpi=300, facecolor="white")
    plt.close(figure)
    export_png(pdf_file)


if __name__ == "__main__":
    main()
