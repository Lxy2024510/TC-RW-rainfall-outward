"""Draw Extended Data Fig. 3, the open-ocean rainfall panels."""

import argparse
import sys
from pathlib import Path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import Formatter
from matplotlib.transforms import offset_copy
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Data"))
from Support.radial_motion_panels import (
    FIGURE_WIDTH, MAP_PRODUCTS, OUTPUT_DIR, PANEL_LABEL_OFFSET, PANEL_LABEL_SIZE,
    PLOT_STYLE, PROCESSED, RADIAL_LABELS, RADIAL_ZONES, TEXT_SIZE, Y_LABEL_PAD,
    draw_map_panel, draw_motion_key, draw_panel, motion_colormap, radial_curves,
    read_map_composites,
)

AREA_CSV = (PROCESSED / "MSWEP_BOOTSTRAP_RESULTS" / "TH30"
            / "PRE_DATA_IBT_1982_2024_MSWEP_TH30_OPEN_OCEAN_AREA_BOOTSTRAP_TABLE.csv")


def draw_figure(curves, rainfall, composite):
    plt.rcParams.update(PLOT_STYLE)
    figure_height = 6.98
    figure = plt.figure(figsize=(FIGURE_WIDTH, figure_height))

    # Match the original radial panel and use its height for both square maps.
    radial_left, radial_width = .073, .172
    panel_height_inches = 4.752
    bottom = 1.404 / figure_height
    height = panel_height_inches / figure_height
    top = bottom + height
    map_width = panel_height_inches / FIGURE_WIDTH

    radial_axis = figure.add_axes((radial_left, bottom, radial_width, height))
    draw_panel(radial_axis, curves, RADIAL_LABELS,
               r"Change in heavy-rainfall area (km$^2$)", 2e3, 1e3, 3)
    radial_axis.legend(loc="lower right", bbox_to_anchor=(1, .015), ncols=1, frameon=False,
                       borderaxespad=.55, handlelength=1.6, handletextpad=.55, labelspacing=.45)

    x, y, windows, fields = composite
    cmap = motion_colormap()
    norm = Normalize(vmin=-rainfall.limit, vmax=rainfall.limit)
    map_left, map_gap = .321, .013
    map_columns = (map_left, map_left + map_width + map_gap)
    maps_center = (map_columns[0] + map_columns[1] + map_width) / 2
    for index, (left, hemisphere, count, field) in enumerate(
        zip_equal(map_columns, ("NH", "SH"), windows, fields)
    ):
        axis = figure.add_axes((left, bottom, map_width, height))
        mesh = draw_map_panel(axis, x, y, field, cmap, norm)
        axis.set_title(f"{hemisphere} ($N$ = {count:,})", fontsize=TEXT_SIZE, pad=7)
        axis.tick_params(labelleft=(index == 0))
        # Inset the two adjacent tick labels so they remain legible at the smaller gap.
        inner_tick = axis.get_xticklabels()[-1 if index == 0 else 0]
        inner_tick.set_transform(offset_copy(
            inner_tick.get_transform(), fig=figure, x=-13.5 if index == 0 else 13.5, units="points",
        ))
        if index == 0:
            axis.set_ylabel("Along-track distance from TC center (km)", labelpad=Y_LABEL_PAD)
            draw_motion_key(axis)

    for letter, left in zip_equal("ab", (radial_left, map_columns[0])):
        figure.text(left - PANEL_LABEL_OFFSET, top + .56 / figure_height, letter,
                    fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top")

    colorbar_height = .84 * height
    colorbar_left = map_columns[-1] + map_width + .008
    colorbar_bottom = bottom + (height - colorbar_height) / 2
    colorbar_width = 13 / (72 * FIGURE_WIDTH)
    color_axis = figure.add_axes((colorbar_left, colorbar_bottom, colorbar_width, colorbar_height))
    colorbar = figure.colorbar(
        mesh, cax=color_axis, orientation="vertical", extend="both", extendfrac=.048,
        ticks=(-rainfall.limit, 0, rainfall.limit),
        format=lambda value, _: Formatter.fix_minus(f"{value:g}"),
    )
    color_axis.tick_params(length=3, pad=2.5)
    colorbar.set_label(rainfall.colorbar_label, labelpad=5)
    figure.supxlabel("Cross-track distance from TC center (km)",
                     x=maps_center, y=.63 / figure_height)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    area = pd.read_csv(AREA_CSV, low_memory=False)
    rainfall = MAP_PRODUCTS[0]
    figure = draw_figure(radial_curves(area, RADIAL_ZONES), rainfall, read_map_composites(rainfall))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        path = args.output_dir / f"EXTENDED_DATA_FIG3.{fmt}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
