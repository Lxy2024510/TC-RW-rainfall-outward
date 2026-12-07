"""Draw the regional and midpoint-group lower-layer mass-flux panels of Fig. R15."""

import argparse
from os.path import relpath
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE_DIR = Path(relpath(HERE.parent / "Extended Data"))
OUTPUT_DIR = Path(relpath(HERE.parents[1] / "Results_revision" / "Point by point response"))
REGIONAL_SUMMARY = "RW_700PB_R300_R500_REGIONAL_SUMMARY.csv"
MIDPOINT_SUMMARY = "RW_700PB_R300_R500_MIDPOINT_FIG7H_OPEN_OCEAN_GROUP_SUMMARY.csv"
MAIN_FIG2_WIDTH_PT = 948
MAIN_FIG2_TEXT_SIZE_PT = 15.5
MAIN_FIG2_PANEL_SIZE_PT = 23
MIDPOINT_SERIES = (
    ("OPEN_OCEAN", "Open ocean", "#4F9DB8"),
    ("NEAR_200_500", "Nearshore (200–500 km)", "#EDBED1"),
    ("NEAR_0_200", "Nearshore (0–200 km)", "#A94D79"),
)


def draw_midpoint_mass_flux(axis, source, reference_axis, original_ocean):
    path = source.LOWER_FLUX_DATA_DIR / MIDPOINT_SUMMARY
    summary = pd.read_csv(path).set_index(["GROUP", "COMPONENT"], verify_integrity=True)
    columns = ["MEAN_CHANGE_KG_S", "CI95_LOWER_KG_S", "CI95_UPPER_KG_S"]
    x = np.arange(len(source.FLUX_COMPONENTS))
    y_limits = reference_axis.get_ylim()
    for group, label, color in MIDPOINT_SERIES:
        rows = summary.loc[group].loc[source.FLUX_COMPONENTS]
        points = rows[columns].to_numpy(dtype=float)
        mean, lower, upper = points.T
        if not np.isfinite(points).all() or np.any((lower > mean) | (mean > upper)):
            raise ValueError(f"Invalid mass-flux statistics for {group} in {path.name}.")
        if lower.min() < y_limits[0] or upper.max() > y_limits[1]:
            raise ValueError(f"The shared y-axis limits would clip the confidence interval for {group}.")
        if group == "OPEN_OCEAN":
            # The 300-km boundary, 300–500-km net flux and 500-km boundary in panel a.
            np.testing.assert_allclose(points, original_ocean[[1, 3, 4]], rtol=1e-10, atol=1e-4)
        window_count = int(rows.loc["NET_INFLUX", "N_WINDOWS"])
        axis.fill_between(x, lower, upper, color=color, alpha=.18, linewidth=0, zorder=2)
        axis.plot(x, mean, color=color, marker="o", linewidth=2.2, markersize=5.7,
                  label=f"{label}, $N$={window_count:,}", zorder=4)
    axis.set_xlim(-.1, x[-1] + .1)
    source.style_panel(axis, x, source.MIDDLE_FLUX_LABELS, "", y_limits, reference_axis.get_yticks(), 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR,
                        help="Directory containing EXTENDED_DATA_FIG7.py.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    sys.path.insert(0, str(args.source_dir.resolve()))
    import EXTENDED_DATA_FIG7 as source

    lower_mass = source.read_lower_mass_flux()
    regional = pd.read_csv(source.LOWER_FLUX_DATA_DIR / REGIONAL_SUMMARY,
                           usecols=["SPATIAL_TYPE", "COMPONENT", "N_WINDOWS"])
    regional_counts = regional.loc[regional.COMPONENT.eq("NET_INFLUX")].set_index("SPATIAL_TYPE").N_WINDOWS

    panel_width, panel_height = 6.3, 5.0
    left, bottom, gap = 1.01, .92, .85
    width = left + 2 * panel_width + gap + .32
    height = bottom + panel_height + .66
    # Match the typography of Fig. 2 when the figures are displayed at the same width.
    font_scale = width * 72 / MAIN_FIG2_WIDTH_PT
    text_size = MAIN_FIG2_TEXT_SIZE_PT * font_scale
    panel_label_size = MAIN_FIG2_PANEL_SIZE_PT * font_scale
    plot_style = {
        "font.family": "Arial", "font.size": text_size, "axes.linewidth": 1.2,
        "axes.labelsize": text_size, "xtick.labelsize": text_size,
        "ytick.labelsize": text_size, "legend.fontsize": text_size,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fallback": None,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
    }
    with plt.rc_context(plot_style):
        figure = plt.figure(figsize=(width, height), facecolor="white")
        axes = []
        for label, axis_left in (("a", left), ("b", left + panel_width + gap)):
            axis = figure.add_axes((axis_left / width, bottom / height,
                                    panel_width / width, panel_height / height))
            figure.text((axis_left - .45) / width, (bottom + panel_height + .42) / height, label,
                        fontsize=panel_label_size, fontweight="bold", va="top")
            axes.append(axis)
        regional_axis, midpoint_axis = axes
        source.draw_lower_mass_flux(regional_axis, lower_mass)
        draw_midpoint_mass_flux(midpoint_axis, source, regional_axis, lower_mass["OPEN_OCEAN"])
        for axis in axes:
            plt.setp(axis.get_xticklabels(), rotation=0, ha="center")

        handles = [Line2D([], [], color=color, marker="o", linewidth=2.2, markersize=5.7,
                          label=f"{label}, $N$={regional_counts.loc[group]:,}")
                   for group, label, color in source.SERIES]
        legend_style = dict(loc="upper right", bbox_to_anchor=(.985, .98), frameon=False,
                            handlelength=1.6, handletextpad=.55, labelspacing=.28, borderaxespad=0)
        regional_axis.legend(handles=handles, **legend_style)
        midpoint_axis.legend(**legend_style)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"FIG_R15.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path)
        plt.close(figure)


if __name__ == "__main__":
    main()
