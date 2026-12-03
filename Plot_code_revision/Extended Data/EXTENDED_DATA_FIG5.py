"""Draw Extended Data Fig. 5, the open-ocean dynamical panels."""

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
    PLOT_STYLE, PROCESSED, RADIAL_LABELS, RADIAL_ZONES, SERIES, TEXT_SIZE, Y_LABEL_PAD,
    draw_map_panel, draw_motion_key, draw_panel, motion_colormap, radial_curves, read_map_composites,
)

W500_CSV = (PROCESSED / "MSWEP_W500_BOOTSTRAP_RESULTS"
            / "W500_REVERSED_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv")
CONVERGENCE_CSV = (PROCESSED / "MSWEP_CONVERGENCE_LAYERS_BOOTSTRAP_RESULTS"
                   / "CONVERGENCE_LAYERS_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv")
FLUX_CSV = (PROCESSED / "ERA5" / "MASS_FLUX_BOOTSTRAP_RESULTS_CLOSED_RINGS"
            / "RADIAL_MASS_FLUX_RW_STEADY_RI_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv")
RADIAL_WIDTH = .172
MAP_SIZE = 4.752
BOTTOM_MARGIN = .88
ROW_PITCH = 6.65
TOP_MARGIN = .824

CONVERGENCE_ZONES = [f"R{start:03d}_{start + 100}" for start in range(0, 500, 100)]
FLUX_COMPONENTS = ["INNER_BOUNDARY", "NET_INFLUX", "OUTER_BOUNDARY"]
FLUX_LABELS = ["200 km", "200–500 km\nnet flux", "500 km"]


def load_panels():
    velocity = pd.read_csv(W500_CSV, low_memory=False)
    velocity = velocity.loc[velocity["SPATIAL_TYPE"].eq("OPEN_OCEAN")]
    conv = pd.read_csv(CONVERGENCE_CSV, low_memory=False)
    conv = conv.loc[conv["SPATIAL_TYPE"].eq("OPEN_OCEAN") & conv["VERTICAL_PRODUCT"].eq("500_PB")]
    flux = pd.read_csv(FLUX_CSV, low_memory=False)
    flux = flux.loc[flux["SPATIAL_TYPE"].eq("OPEN_OCEAN") & flux["PRODUCT"].eq("500_PB")
                    & flux["COMPONENT"].isin(FLUX_COMPONENTS)]
    flux = flux.rename(columns={"OBSERVED_MEAN": "MEAN_CHANGE"})
    flux_curves = [
        flux.loc[flux["INTENSITY_GROUP"].eq(group)].set_index("COMPONENT").reindex(FLUX_COMPONENTS)
        for group, _, _ in SERIES
    ]

    return (
        (radial_curves(velocity, RADIAL_ZONES), RADIAL_LABELS,
         r"Change in vertical velocity (Pa s$^{-1}$)", .3, .2, -1),
        (radial_curves(conv, CONVERGENCE_ZONES), RADIAL_LABELS,
         r"Change in convergence (s$^{-1}$)", 4e-6, 4e-6, -6),
        (flux_curves, FLUX_LABELS, r"Change in mass flux (kg s$^{-1}$)", 2e9, 1e9, 9),
    )


def draw_radial_panel(figure, panel, letter, left, bottom, height, *, width=RADIAL_WIDTH):
    axis = figure.add_axes((left, bottom, width, height))
    draw_panel(axis, *panel)
    figure.text(left - PANEL_LABEL_OFFSET, bottom + height + .56 / figure.get_figheight(), letter,
                fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top")
    return axis


def draw_map_row(figure, product, composite, letter, bottom, height, *, show_motion_key=False):
    figure_height = figure.get_figheight()
    x, y, windows, fields = composite
    cmap = motion_colormap()
    norm = Normalize(vmin=-product.limit, vmax=product.limit)
    map_width = MAP_SIZE / FIGURE_WIDTH
    map_left, map_gap = .321, .013
    map_columns = (map_left, map_left + map_width + map_gap)
    map_right = map_columns[-1] + map_width

    for column, (left, hemisphere, count, field) in enumerate(
        zip_equal(map_columns, ("NH", "SH"), windows, fields)
    ):
        axis = figure.add_axes((left, bottom, map_width, height))
        mesh = draw_map_panel(axis, x, y, field, cmap, norm)
        axis.set_title(f"{hemisphere} ($N$ = {count:,})", fontsize=TEXT_SIZE, pad=7)
        axis.tick_params(labelleft=(column == 0))
        inner_tick = axis.get_xticklabels()[-1 if column == 0 else 0]
        inner_tick.set_transform(offset_copy(
            inner_tick.get_transform(), fig=figure, x=-13.5 if column == 0 else 13.5, units="points",
        ))
        if column == 0:
            axis.set_ylabel("Along-track distance from TC center (km)", labelpad=Y_LABEL_PAD)
            if show_motion_key:
                draw_motion_key(axis)

    figure.text(map_left - PANEL_LABEL_OFFSET, bottom + height + .56 / figure_height, letter,
                fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top")
    bar_height = .84 * height
    bar_bottom = bottom + (height - bar_height) / 2
    bar_width = 13 / (72 * FIGURE_WIDTH)
    color_axis = figure.add_axes((map_right + .008, bar_bottom, bar_width, bar_height))
    colorbar = figure.colorbar(
        mesh, cax=color_axis, orientation="vertical", extend="both", extendfrac=.048,
        ticks=(-product.limit, 0, product.limit),
        format=lambda value, _: Formatter.fix_minus(f"{value:g}"),
    )
    color_axis.tick_params(length=3, pad=2.5)
    colorbar.set_label(product.colorbar_label, labelpad=5)

    figure.text((map_left + map_right) / 2, bottom - .58 / figure_height,
                "Cross-track distance from TC center (km)", ha="center", va="top", fontsize=TEXT_SIZE)


def draw_figure(panels, products, composites):
    figure_height = BOTTOM_MARGIN + 2 * ROW_PITCH + MAP_SIZE + TOP_MARGIN
    figure = plt.figure(figsize=(FIGURE_WIDTH, figure_height))
    height = MAP_SIZE / figure_height
    # Pair each radial profile with its horizontal composites, as in Extended Data Fig. 3.
    for row, (line_label, map_label, panel, product, composite) in enumerate(
        zip_equal("ac", "bd", panels[:2], products, composites)
    ):
        bottom = (BOTTOM_MARGIN + (2 - row) * ROW_PITCH) / figure_height
        axis = draw_radial_panel(figure, panel, line_label, .073, bottom, height)
        if row == 0:
            axis.legend(loc="lower right", bbox_to_anchor=(1, .125), ncols=1, frameon=False,
                        borderaxespad=.55, handlelength=1.6, handletextpad=.55, labelspacing=.45)
        with plt.rc_context({"axes.linewidth": 1.1}):
            draw_map_row(figure, product, composite, map_label, bottom, height, show_motion_key=(row == 0))

    flux_width = .35
    flux_axis = draw_radial_panel(
        figure, panels[2], "e", (1 - flux_width) / 2, BOTTOM_MARGIN / figure_height, height, width=flux_width,
    )
    flux_axis.set_xticks(flux_axis.get_xticks(), FLUX_LABELS, rotation=0, ha="center")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    panels = load_panels()
    products = MAP_PRODUCTS[1:]
    composites = [read_map_composites(product) for product in products]
    plt.rcParams.update(PLOT_STYLE)
    figure = draw_figure(panels, products, composites)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        path = args.output_dir / f"EXTENDED_DATA_FIG5.{fmt}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
