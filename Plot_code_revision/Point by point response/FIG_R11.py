"""Draw the non-overlapping exposure comparison as Figure R11."""

import argparse
import sys
from os.path import relpath
from pathlib import Path
from runpy import run_path

from matplotlib.figure import Figure
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Data"))
from Support.pdf_export import export_png


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "Processed" / "Revision" / "Exposure"
PLOT_SOURCE = PROJECT_ROOT / "Plot_code_revision" / "Extended Data" / "EXTENDED_DATA_FIG9.py"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"


def write_figure(data_dir, output_dir):
    plot = run_path(str(PLOT_SOURCE))
    plot["apply_plot_style"]()
    groups = pd.Index(plot["GROUPS"], name="GROUP")
    windows = plot["load_non_overlap_windows"](data_dir)
    summary = plot["summarize_exposure"](windows, groups)

    # Widen the frame from 178.2 to 256 pt and retain its original height.
    # draw_non_overlap_panel sets each bar to 46.26 pt at any frame width.
    page_width, page_height = 356, 389
    figure = Figure(figsize=(page_width / 72, page_height / 72), facecolor="white")
    left, bottom, width, height = 78.04, 39, 256, 333.756
    axis = figure.add_axes((left / page_width, bottom / page_height,
                            width / page_width, height / page_height))
    plot["draw_non_overlap_panel"](axis, summary)
    axis.set_xticks(range(len(groups)), [f"Near-coast {group}" for group in groups])
    axis.tick_params(axis="x", length=0, pad=7, labelrotation=0)
    axis.set_ylabel(plot["AXIS_LABEL"])
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "FIG_R11.pdf"
    figure.savefig(pdf_path, dpi=300)
    export_png(pdf_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="Exposure data directory containing the Non_overlap inputs.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    write_figure(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
