"""Draw the regional and midpoint-group lower-layer mass-flux panels of Fig. R15."""

import argparse
from os.path import relpath
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
R200_R500_INDICES = [0, 2, 4]
R300_R500_INDICES = [1, 3, 4]
R200_R500_LABELS = ["200 km", "200–500 km\nnet flux", "500 km"]
MIDPOINT_SERIES = (
    ("OPEN_OCEAN", "Open ocean", "#4F9DB8"),
    ("NEAR_200_500", "Near coast (200–500 km)", "#E99585"),
    ("NEAR_0_200", "Near coast (0–200 km)", "#AD3E67"),
)


def read_midpoint_mass_flux(source, original_ocean):
    path = source.LOWER_FLUX_DATA_DIR / MIDPOINT_SUMMARY
    summary = pd.read_csv(path).set_index(["GROUP", "COMPONENT"], verify_integrity=True)
    columns = ["MEAN_CHANGE_KG_S", "CI95_LOWER_KG_S", "CI95_UPPER_KG_S"]
    points = {group: summary.loc[group].loc[source.FLUX_COMPONENTS, columns].to_numpy(dtype=float)
              for group, _, _ in MIDPOINT_SERIES}
    np.testing.assert_allclose(points["OPEN_OCEAN"], original_ocean[R300_R500_INDICES], rtol=1e-10, atol=1e-4)
    counts = summary.xs("NET_INFLUX", level="COMPONENT").N_WINDOWS
    return points, counts


def draw_flux_panel(axis, source, points, counts, series, labels, *, ylabel="", shade_alpha=.14):
    positions = np.arange(len(labels))
    y_limits = (-3.15e9, 2e9)
    for group, label, color in series:
        values = points[group]
        mean, lower, upper = values.T
        if not np.isfinite(values).all() or np.any((lower > mean) | (mean > upper)):
            raise ValueError(f"Invalid mass-flux statistics for {group}.")
        if lower.min() < y_limits[0] or upper.max() > y_limits[1]:
            raise ValueError(f"The shared y-axis limits would clip the confidence interval for {group}.")
        axis.fill_between(positions, lower, upper, color=color, alpha=shade_alpha, linewidth=0, zorder=2)
        axis.plot(positions, mean, color=color, marker="o", linewidth=2.2, markersize=5.7,
                  label=f"{label}, $N$={int(counts.loc[group]):,}", zorder=4)
    axis.set_xlim(-.1, positions[-1] + .1)
    source.style_panel(axis, positions, labels, ylabel, y_limits, np.arange(-3, 3) * 1e9, 9, rotation=0)
    plt.setp(axis.get_xticklabels(), ha="center")
    axis.legend(loc="upper right", bbox_to_anchor=(.985, .98), frameon=False,
                handlelength=1.1, handletextpad=.35, labelspacing=.25, borderpad=.06, borderaxespad=0)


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
    regional_series = tuple(reversed(source.SERIES))
    r200_r500 = {group: points[R200_R500_INDICES] for group, points in lower_mass.items()}
    r300_r500 = {group: points[R300_R500_INDICES] for group, points in lower_mass.items()}
    midpoint, midpoint_counts = read_midpoint_mass_flux(source, lower_mass["OPEN_OCEAN"])

    panel_width, panel_height = 5.05, 5.0
    left, bottom, gap = 1.01, 1.02, .85
    width = left + 3 * panel_width + 2 * gap + .32
    height = bottom + panel_height + .86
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
        for index, label in enumerate("abc"):
            axis_left = left + index * (panel_width + gap)
            axis = figure.add_axes((axis_left / width, bottom / height,
                                    panel_width / width, panel_height / height))
            figure.text((axis_left - .45) / width, (bottom + panel_height + .24) / height, label,
                        fontsize=panel_label_size, fontweight="bold", va="bottom")
            axes.append(axis)
        draw_flux_panel(axes[0], source, r200_r500, regional_counts, regional_series, R200_R500_LABELS,
                        ylabel=source.FLUX_LABEL)
        draw_flux_panel(axes[1], source, r300_r500, regional_counts, regional_series, source.MIDDLE_FLUX_LABELS)
        draw_flux_panel(axes[2], source, midpoint, midpoint_counts, MIDPOINT_SERIES, source.MIDDLE_FLUX_LABELS,
                        shade_alpha=.18)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"FIG_R15.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path)
        plt.close(figure)


if __name__ == "__main__":
    main()
