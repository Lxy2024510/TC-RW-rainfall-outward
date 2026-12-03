"""Replot Extended Data Fig. 7c–h as Fig. R15a–f."""

import argparse
from os.path import relpath
from pathlib import Path
import sys

from more_itertools import zip_equal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE_DIR = Path(relpath(HERE.parent / "Extended Data"))
OUTPUT_DIR = Path(relpath(HERE.parents[1] / "Results_revision" / "Point by point response"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR,
                        help="Directory containing EXTENDED_DATA_FIG7.py.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    sys.path.insert(0, str(args.source_dir.resolve()))
    import EXTENDED_DATA_FIG7 as source

    convergence_data = pd.read_csv(source.CONVERGENCE_CSV, low_memory=False)
    w500, middle_conv, middle_mass, w700, lower_conv = source.load_panels(convergence_data)
    panels = (w500, middle_conv, middle_mass, w700, lower_conv, None)
    lower_mass = source.read_lower_mass_flux()

    width, height = source.FIGURE_WIDTH, source.TWO_ROW_HEIGHT + .40
    height_scale = height / source.TWO_ROW_HEIGHT
    plot_style = {
        "font.family": "Arial", "font.size": source.TEXT_SIZE, "axes.linewidth": 1.2,
        "axes.labelsize": source.TEXT_SIZE, "xtick.labelsize": source.TEXT_SIZE,
        "ytick.labelsize": source.TEXT_SIZE, "legend.fontsize": source.TEXT_SIZE,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fallback": None,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
    }
    with plt.rc_context(plot_style):
        figure = plt.figure(figsize=(width, height), facecolor="white")
        for index, (letter, panel) in enumerate(zip_equal("abcdef", panels)):
            row, column = divmod(index, len(source.COLUMN_LEFT_EDGES))
            left = source.COLUMN_LEFT_EDGES[column]
            bottom = source.ROW_BOTTOMS[row] / height_scale
            axis = figure.add_axes((left, bottom, source.PANEL_WIDTH, source.PANEL_HEIGHT / height_scale))
            if panel is None:
                source.draw_lower_mass_flux(axis, lower_mass)
            else:
                source.draw_panel(axis, *panel)
            figure.text(left - source.PANEL_LABEL_LEFT, bottom + source.PANEL_LABEL_TOP / height_scale,
                        letter, fontsize=source.PANEL_LABEL_SIZE, fontweight="bold", va="top")

        handles, labels = figure.axes[0].get_legend_handles_labels()
        legend_y = (source.ROW_BOTTOMS[0] + source.PANEL_LABEL_TOP) / height_scale + 6 / (72 * height)
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, legend_y),
                      ncols=2, frameon=False, handlelength=1.6, handletextpad=.55, borderaxespad=0)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"FIG_R15.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path)
        plt.close(figure)


if __name__ == "__main__":
    main()
