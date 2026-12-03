"""Replot Extended Data Fig. 5e, c and a as Fig. R5a–c."""

import argparse
from os.path import relpath
from pathlib import Path
import sys

from more_itertools import zip_equal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = Path(relpath(HERE.parents[1] / "Results_revision" / "Point by point response"))
SOURCE_DIR = Path(relpath(HERE.parent / "Extended Data"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR,
                        help="Directory containing EXTENDED_DATA_FIG5.py and its plotting helpers.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    sys.path.insert(0, str(args.source_dir.resolve()))
    from EXTENDED_DATA_FIG5 import (
        FIGURE_WIDTH, MAP_SIZE, PANEL_LABEL_OFFSET, PANEL_LABEL_SIZE, PLOT_STYLE, RADIAL_WIDTH,
        draw_panel, load_panels,
    )

    vertical_velocity, convergence, mass_flux = load_panels()
    panel_width = FIGURE_WIDTH * RADIAL_WIDTH
    panel_height = MAP_SIZE
    left_margin, gap, right_margin = 1.19, 1.22, .31
    bottom, top_margin = 1.50, 1.00
    width = left_margin + 3 * panel_width + 2 * gap + right_margin
    height = bottom + panel_height + top_margin

    with plt.rc_context(PLOT_STYLE):
        figure = plt.figure(figsize=(width, height), facecolor="white")
        for index, (letter, panel) in enumerate(zip_equal("abc", (mass_flux, convergence, vertical_velocity))):
            left = left_margin + index * (panel_width + gap)
            axis = figure.add_axes((left / width, bottom / height,
                                    panel_width / width, panel_height / height))
            draw_panel(axis, *panel)
            figure.text((left - PANEL_LABEL_OFFSET * FIGURE_WIDTH) / width,
                        (bottom + panel_height + .56) / height, letter,
                        fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top")

        handles, labels = figure.axes[0].get_legend_handles_labels()
        legend_x = (left_margin + (3 * panel_width + 2 * gap) / 2) / width
        legend_y = (bottom + panel_height + .50) / height
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(legend_x, legend_y),
                      ncols=3, frameon=False, borderaxespad=0, handlelength=1.6, handletextpad=.55)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            output = args.output_dir / f"FIG_R5.{extension}"
            figure.savefig(output, dpi=300, facecolor="white")
            print(output)
        plt.close(figure)


if __name__ == "__main__":
    main()
