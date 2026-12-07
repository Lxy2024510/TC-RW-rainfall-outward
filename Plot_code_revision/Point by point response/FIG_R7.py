"""Combine the original-size WRF EXP-minus-CTRL horizontal composites."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle
import numpy as np


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
REFERENCE_SCRIPT = PROJECT_ROOT / "Data" / "Support" / "WRF" / "EFIG7HIJ.py"
INPUT = PROJECT_ROOT / "Data" / "WRF_revision" / "TC_centered_500km_CTRL_EXP_SST_four_fields.nc"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"


def draw_figure(x, y, disk_mask, fields, reference):
    panel_size = 3.62
    panel_gap = .56
    left_margin = 1.04
    panel_bottom = 1.40
    figure_width = left_margin + 3 * panel_size + 2 * panel_gap + .22
    figure_height = panel_bottom + panel_size + .39
    figure = plt.figure(figsize=(figure_width, figure_height), facecolor="white")
    cmap = reference["CMAP"]
    ticks = [-500, -250, 0, 250, 500]

    for index, (letter, spec) in enumerate(zip_equal("abc", reference["FIGURES"])):
        left = left_margin + index * (panel_size + panel_gap)
        axis = figure.add_axes((left / figure_width, panel_bottom / figure_height,
                                panel_size / figure_width, panel_size / figure_height))
        values = np.where(disk_mask, fields[spec["field"]] * spec["scale"], np.nan)
        limit = spec["difference_max"]
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit)
        contour = axis.contourf(x, y, np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                                levels=np.linspace(-limit, limit, 41), extend="both", antialiased=True)
        axis.add_patch(Circle((0, 0), 500, fill=False, edgecolor="black", linewidth=1.4))
        axis.add_patch(Circle((0, 0), 200, fill=False, edgecolor="gray",
                              linestyle="--", linewidth=1.35, zorder=12))
        axis.plot(0, 0, marker="+", color="black", markersize=6, markeredgewidth=1, zorder=10)
        axis.set(xlim=(-500, 500), ylim=(-500, 500), xticks=ticks, yticks=ticks, aspect="equal")
        axis.tick_params(length=4, labelleft=index == 0)
        if index == 0:
            axis.set_ylabel("Meridional distance from the TC center (km)", labelpad=7)
        axis.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-5, 9),
                      textcoords="offset points", fontsize=20, fontweight="bold", va="baseline")

        bar_width = .86 * panel_size
        bar_left = left + (panel_size - bar_width) / 2
        bar_axis = figure.add_axes((bar_left / figure_width, .61 / figure_height,
                                    bar_width / figure_width, .14 / figure_height))
        bar_ticks = np.linspace(-limit, limit, 5)
        colorbar = figure.colorbar(contour, cax=bar_axis, orientation="horizontal", ticks=bar_ticks)
        colorbar.set_ticklabels([f"{tick:g}" for tick in bar_ticks])
        colorbar.set_label(spec["label"], labelpad=4)

    axis_row_center = (left_margin + (3 * panel_size + 2 * panel_gap) / 2) / figure_width
    figure.text(axis_row_center, .96 / figure_height, "Zonal distance from the TC center (km)",
                ha="center", va="center")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--reference-script", type=Path, default=REFERENCE_SCRIPT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    reference = run_path(str(args.reference_script))
    x, y, disk_mask, fields = reference["read_three_fields"](args.input, "EXP-CTRL")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        reference["configure_arial"]()
        plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.linewidth": 1.05})
        figure = draw_figure(x, y, disk_mask, fields, reference)
        for extension in ("pdf", "png"):
            destination = args.output_dir / f"FIG_R7.{extension}"
            figure.savefig(destination, dpi=300)
            print(destination.resolve())
        plt.close(figure)


if __name__ == "__main__":
    main()
