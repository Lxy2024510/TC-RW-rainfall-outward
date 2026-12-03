"""Draw the eight open-ocean and near-coast RW panels of Extended Data Fig. 7."""

import argparse
from os.path import relpath
from pathlib import Path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import Formatter
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
PROCESSED = PROJECT_ROOT / "Data" / "Processed"
AREA_DIR = PROCESSED / "MSWEP_BOOTSTRAP_RESULTS" / "TH30"
W500_CSV = (PROCESSED / "MSWEP_W500_BOOTSTRAP_RESULTS"
            / "W500_REVERSED_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv")
W700_CSV = (PROCESSED / "MSWEP_W700_BOOTSTRAP_RESULTS"
            / "W700_REVERSED_1982_2024_BOOTSTRAP_LONG.csv")
CONVERGENCE_CSV = (PROCESSED / "MSWEP_CONVERGENCE_LAYERS_BOOTSTRAP_RESULTS"
                   / "CONVERGENCE_LAYERS_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv")
FLUX_CSV = (PROCESSED / "ERA5" / "MASS_FLUX_BOOTSTRAP_RESULTS_CLOSED_RINGS"
            / "RADIAL_MASS_FLUX_RW_STEADY_RI_1982_2024_MSWEP30_BOOTSTRAP_LONG.csv")
RADIAL_ZONES = [f"{start}_{start + 100}" for start in range(0, 500, 100)]
CONVERGENCE_ZONES = [f"R{start:03d}_{start + 100}" for start in range(0, 500, 100)]
RADIAL_LABELS = [f"{start}–{start + 100} km" for start in range(0, 500, 100)]
FLUX_COMPONENTS = ["INNER_BOUNDARY", "NET_INFLUX", "OUTER_BOUNDARY"]
MIDDLE_FLUX_LABELS = ["300 km", "300–500 km\nnet flux", "500 km"]
SERIES = (("NEAR_COAST", "Near coast", "#D5A0B6"), ("OPEN_OCEAN", "Open ocean", "#4F9DB8"))

OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Extended Data"
TEXT_SIZE = 18
PANEL_LABEL_SIZE = 26
SPATIAL_TYPES = ("NEARSHORE", "OPEN_OCEAN")
CI_COLUMNS = ["BOOTSTRAP_CI_LOWER", "BOOTSTRAP_CI_UPPER"]
CONVERGENCE_LABEL = r"Change in convergence (s$^{-1}$)"
FLUX_LABEL = r"Change in mass flux (kg s$^{-1}$)"
LOWER_FLUX_DATA_DIR = PROJECT_ROOT / "Data" / "Figure_data" / "Revision" / "Mass_flux" / "700PB"
FIGURE_WIDTH = 13.35
TWO_ROW_HEIGHT = 14.75
COLUMN_LEFT_EDGES = (.078, .409, .740)
ROW_BOTTOMS = (.595, .112)
PANEL_WIDTH = .232
PANEL_HEIGHT = .342
PANEL_LABEL_LEFT = .057
PANEL_LABEL_TOP = .387


def rw_radial_curve(frame, zones):
    return (
        frame.loc[frame["INTENSITY_GROUP_CODE"].eq("LE_5TH") & frame["DISTANCE_ZONE"].isin(zones)]
        .set_index("DISTANCE_ZONE").reindex(zones)
    )


def convergence_curves(frame, layer):
    return tuple(
        rw_radial_curve(frame.loc[frame["SPATIAL_TYPE"].eq(region) & frame["VERTICAL_PRODUCT"].eq(layer)],
                        CONVERGENCE_ZONES)
        for region in SPATIAL_TYPES
    )


def load_panels(convergence):
    w500 = pd.read_csv(W500_CSV, low_memory=False)
    nearshore = "NEARSHORE" if w500["SPATIAL_TYPE"].eq("NEARSHORE").any() else "NEAR_COASTAL"
    w500_curves = tuple(rw_radial_curve(w500.loc[w500["SPATIAL_TYPE"].eq(region)], RADIAL_ZONES)
                        for region in (nearshore, "OPEN_OCEAN"))
    w700 = pd.read_csv(W700_CSV, low_memory=False)
    w700_curves = tuple(rw_radial_curve(w700.loc[w700["SPATIAL_TYPE"].eq(region)], RADIAL_ZONES)
                        for region in SPATIAL_TYPES)
    middle_conv = convergence_curves(convergence, "500_700")
    lower_conv = convergence_curves(convergence, "700_PB")
    flux = pd.read_csv(FLUX_CSV, low_memory=False)
    flux = flux.loc[flux["INTENSITY_GROUP"].eq("RW") & flux["PRODUCT"].eq("500_700")
                    & flux["COMPONENT"].isin(FLUX_COMPONENTS)]
    middle_mass = tuple(
        flux.loc[flux["SPATIAL_TYPE"].eq(region)].set_index("COMPONENT").reindex(FLUX_COMPONENTS)
        for region, _, _ in SERIES
    )

    middle_y_max = 2e-6
    middle_ci_min = min(0, *(frame[CI_COLUMNS[0]].min() for frame in middle_conv))
    middle_y_min = middle_ci_min - .12 * (middle_y_max - middle_ci_min)
    step = 2e-6
    middle_ticks = np.arange(np.ceil(middle_y_min / step), round(middle_y_max / step) + 1) * step

    return (
        (w500_curves, RADIAL_LABELS, r"Change in 500-hPa vertical velocity (Pa s$^{-1}$)",
         (-.49, .1), np.arange(-4, 2) * .1, -1),
        (middle_conv, RADIAL_LABELS, CONVERGENCE_LABEL,
         (middle_y_min, middle_y_max), middle_ticks, -6),
        (middle_mass, MIDDLE_FLUX_LABELS, FLUX_LABEL, (-1.9e9, 1.5e9), np.arange(-1, 2) * 1e9, 9),
        (w700_curves, RADIAL_LABELS, r"Change in 700-hPa vertical velocity (Pa s$^{-1}$)",
         (-.405, .1), np.arange(-3, 2) * .1, -1),
        (lower_conv, RADIAL_LABELS, CONVERGENCE_LABEL,
         (-11.5e-6, 4e-6), np.array([-8, -4, 0, 4]) * 1e-6, -6),
    )


def read_lower_mass_flux():
    values = ["MEAN_CHANGE_KG_S", "CI95_LOWER_KG_S", "CI95_UPPER_KG_S"]
    keys = ["SPATIAL_TYPE", "COMPONENT"]
    radius_200 = pd.read_csv(LOWER_FLUX_DATA_DIR / "RW_COMPARISON_SUMMARY.csv").rename(columns={
        "OBSERVED_MEAN": values[0], "BOOTSTRAP_CI_LOWER": values[1], "BOOTSTRAP_CI_UPPER": values[2],
        "WINDOW_COUNT": "N_WINDOWS", "UNIQUE_SID_COUNT": "N_TC",
    }).set_index(keys)
    radius_300 = pd.read_csv(LOWER_FLUX_DATA_DIR / "RW_700PB_R300_R500_REGIONAL_SUMMARY.csv").set_index(keys)
    if not (radius_200.index.is_unique and radius_300.index.is_unique):
        raise ValueError("Duplicate region/component pairs in the lower-layer mass flux summaries.")
    radius_300 = radius_300.reindex(radius_200.index)
    np.testing.assert_array_equal(radius_200[["N_WINDOWS", "N_TC"]], radius_300[["N_WINDOWS", "N_TC"]])
    np.testing.assert_allclose(radius_200.xs("OUTER_BOUNDARY", level="COMPONENT")[values],
                               radius_300.xs("OUTER_BOUNDARY", level="COMPONENT")[values], rtol=1e-10)

    points_by_region = {}
    for region, expected in (("OPEN_OCEAN", 1787), ("NEAR_COAST", 3668)):
        first, second = radius_200.loc[region], radius_300.loc[region]
        if not first["N_WINDOWS"].eq(expected).all():
            raise ValueError(f"Unexpected sample size for 700 hPa to surface mass flux in {region}.")
        points = np.array([
            first.loc["INNER_BOUNDARY", values], second.loc["INNER_BOUNDARY", values],
            first.loc["NET_INFLUX", values], second.loc["NET_INFLUX", values],
            first.loc["OUTER_BOUNDARY", values],
        ], dtype=float)
        np.testing.assert_allclose(points[2:4, 0], points[4, 0] - points[:2, 0], rtol=1e-10)
        points_by_region[region] = points
    return points_by_region


def load_rainfall_and_convergence(convergence):
    rain_frames = []
    for region in SPATIAL_TYPES:
        path = AREA_DIR / f"PRE_DATA_IBT_1982_2024_MSWEP_TH30_{region}_AREA_BOOTSTRAP_TABLE.csv"
        rain_frames.append(rw_radial_curve(pd.read_csv(path, low_memory=False), RADIAL_ZONES))
    convergence_frames = convergence_curves(convergence, "500_PB")

    upper = 2e3
    lowest_ci = min(frame[CI_COLUMNS[0]].min() for frame in rain_frames)
    lower = lowest_ci - .12 * (upper - lowest_ci)
    rain_ticks = np.arange(np.ceil(lower / 2e3), upper / 2e3 + 1) * 2e3
    return (
        (rain_frames, RADIAL_LABELS, r"Change in heavy-rainfall area (km$^2$)",
         (lower, upper), rain_ticks, 3),
        (convergence_frames, RADIAL_LABELS, CONVERGENCE_LABEL,
         (-9e-6, 1e-6), np.arange(-8.0, 1, 2) * 1e-6, -6),
    )


def draw_panel(axis, frames, labels, ylabel, y_limits, y_ticks, exponent):
    x = np.arange(len(labels))
    mean_column = "OBSERVED_MEAN" if exponent == 9 else "MEAN_CHANGE"
    for frame, (_, label, color) in zip_equal(frames, SERIES):
        mean, lower, upper = frame[[mean_column, *CI_COLUMNS]].to_numpy(dtype=float).T
        if not np.isfinite([mean, lower, upper]).all() or np.any((lower > mean) | (mean > upper)):
            raise ValueError(f"Incomplete or inconsistent plotting values for {ylabel}, {label}.")
        if lower.min() < y_limits[0] or upper.max() > y_limits[1]:
            raise ValueError(f"The axis limits would clip the confidence interval for {ylabel}, {label}.")
        axis.fill_between(x, lower, upper, color=color, alpha=.18, linewidth=0, zorder=2)
        axis.plot(x, mean, color=color, marker="o", linewidth=2.2, markersize=5.7, label=label, zorder=4)

    margin = .1 if exponent == 9 else .2
    axis.set_xlim(-margin, x[-1] + margin)
    style_panel(axis, x, labels, ylabel, y_limits, y_ticks, exponent)


def style_panel(axis, x, labels, ylabel, y_limits, y_ticks, exponent, *, rotation=45):
    scale = 10.0 ** exponent
    axis.set_xticks(x, labels, rotation=rotation, ha="right", rotation_mode="anchor", multialignment="center")
    axis.set_yticks(y_ticks)
    axis.set_ylim(*y_limits)
    axis.yaxis.set_major_formatter(lambda value, _: Formatter.fix_minus(f"{value / scale:g}"))
    axis.set_ylabel(ylabel, labelpad=5)
    axis.text(0, 1.008, Formatter.fix_minus(f"1e{exponent}"), transform=axis.transAxes, va="bottom")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#C4C4C4", linestyle="--", linewidth=.75)
    axis.axhline(0, color="#333333", linestyle="--", linewidth=.95, zorder=3)
    axis.tick_params(direction="out", length=4.4, width=1.05)


def draw_lower_mass_flux(axis, points_by_region):
    positions = np.array([-.17, .23, .76, 1.29, 2.0])
    labels = ["200 km", "300 km", "200–500 km\nnet flux", "300–500 km\nnet flux", "500 km"]
    y_limits = (-3.15e9, 2e9)
    for region, _, color in reversed(SERIES):
        points = points_by_region[region]
        mean, low, high = points.T
        if not np.isfinite(points).all() or np.any((low > mean) | (mean > high)):
            raise ValueError(f"Invalid lower-layer mass flux statistics for {region}.")
        if low.min() < y_limits[0] or high.max() > y_limits[1]:
            raise ValueError(f"The axis limits would clip the lower-layer mass flux interval for {region}.")
        for profile in ([0, 2, 4], [1, 3, 4]):
            x = positions[profile]
            axis.fill_between(x, low[profile], high[profile], color=color, alpha=.14, linewidth=0, zorder=2)
            axis.plot(x, mean[profile], color=color, marker="o", markevery=[0, 1],
                      linewidth=2.2, markersize=5.7, zorder=4)
        axis.plot(positions[4], mean[4], color=color, marker="o", markersize=5.7, zorder=5)

    axis.set_xlim(-.31, 2.12)
    style_panel(axis, positions, labels, FLUX_LABEL, y_limits, np.arange(-3, 3) * 1e9, 9, rotation=50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    convergence = pd.read_csv(CONVERGENCE_CSV, low_memory=False)
    panels = (*load_rainfall_and_convergence(convergence), *load_panels(convergence), None)
    lower_mass = read_lower_mass_flux()
    plt.rcParams.update({
        "font.family": "Arial", "font.size": TEXT_SIZE, "axes.linewidth": 1.2,
        "axes.labelsize": TEXT_SIZE, "xtick.labelsize": TEXT_SIZE, "ytick.labelsize": TEXT_SIZE,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fallback": None,
        "legend.fontsize": TEXT_SIZE, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
    })
    row_pitch = ROW_BOTTOMS[0] - ROW_BOTTOMS[1]
    figure_height = TWO_ROW_HEIGHT * (1 + row_pitch) + .4
    height_scale = figure_height / TWO_ROW_HEIGHT
    figure = plt.figure(figsize=(FIGURE_WIDTH, figure_height))
    half_column_pitch = (COLUMN_LEFT_EDGES[1] - COLUMN_LEFT_EDGES[0]) / 2
    first_row = tuple(left + half_column_pitch for left in COLUMN_LEFT_EDGES[:2])
    rows = (first_row, COLUMN_LEFT_EDGES, COLUMN_LEFT_EDGES)
    positions = [
        (left, (ROW_BOTTOMS[1] + (len(rows) - 1 - row) * row_pitch) / height_scale)
        for row, columns in enumerate(rows) for left in columns
    ]
    for letter, (left, bottom), panel in zip_equal("abcdefgh", positions, panels):
        axis = figure.add_axes((left, bottom, PANEL_WIDTH, PANEL_HEIGHT / height_scale))
        if panel is None:
            draw_lower_mass_flux(axis, lower_mass)
        else:
            draw_panel(axis, *panel)
        figure.text(left - PANEL_LABEL_LEFT, bottom + PANEL_LABEL_TOP / height_scale, letter,
                    fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top")

    handles, labels = figure.axes[0].get_legend_handles_labels()
    top_label = positions[0][1] + PANEL_LABEL_TOP / height_scale
    legend_gap = 6 / (72 * figure_height)
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, top_label + legend_gap),
                  ncols=2, frameon=False, handlelength=1.6, handletextpad=.55, borderaxespad=0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        path = args.output_dir / f"EXTENDED_DATA_FIG7.{fmt}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
