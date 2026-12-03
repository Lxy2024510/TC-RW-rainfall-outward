"""Draw Extended Data Fig. 4 from project-local rainfall and environment CSVs."""

import argparse
from os.path import relpath
from pathlib import Path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch, Wedge
from matplotlib.ticker import Formatter, MultipleLocator
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
PIE_DATA = PROJECT_ROOT / "Data" / "Processed" / "Revision" / "Rainfall_area_pies"
PIE_COUNTS = PROJECT_ROOT / "Data" / "Figure_data" / "Revision" / "Rainfall_area_pies"
ENVIRONMENT_CSV = PIE_COUNTS.parent / "Extended_data" / "EX_FIG4_ENVIRONMENT.csv"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Extended Data"
TEXT_SIZE = 18
PANEL_LABEL_SIZE = 26
COLUMN_CENTERS = (.152, .398, .644, .890)
PANEL_LABEL_OFFSET = .135
DISTANCE_GROUPS = ("DISTANCE_INCREASE", "DISTANCE_DECREASE")
DISTANCE_COLUMN = "MSWEP_DISTANCE_CHANGE_GROUP"
AREA_ORDER = ["AREA_INCREASE", "AREA_DECREASE", "AREA_NO_CHANGE"]
AREA_COLORS = dict(zip_equal(AREA_ORDER, ("#D8A1B9", "#56A1BB", "#D9D9D9")))
PIE_VERTICAL_SCALE = .62
PIE_RADIUS = 1.0
PIE_DEPTH = .20
SIDE_LAYERS = 28
START_ANGLE = 90.0
EDGE_COLOR = "white"
EDGE_WIDTH = 1.3
BAR_COLORS = (
    ("#56A1BB", "#6FBFD7", "#A3DCEC"),
    ("#DEAEC3", "#ECAFC6", "#FBC8DB"),
)
AREA_REGIONS = (
    ("INNER_AREA_CHANGE_GROUP", "INNER_AREA_CHANGE_COUNTS.csv"),
    ("OUTER_AREA_CHANGE_GROUP", "EX_FIG4AD_VERIFIED_COUNTS.csv"),
)


def rainfall_compositions():
    windows = pd.read_csv(PIE_DATA / "NON_ET_RW_5992_WITH_INNER_AREA_CHANGE.csv", low_memory=False)
    if len(windows) != 5992 or not windows["COUNT_ET_24H"].eq(0).all():
        raise ValueError("Expected 5,992 non-ET RW windows in the rainfall-area table.")
    if windows.duplicated(["SID", "ROW_ID_S", "ROW_ID_E"]).any():
        raise ValueError("Duplicate windows in the rainfall-area table.")
    if not windows[DISTANCE_COLUMN].isin(DISTANCE_GROUPS).all():
        raise ValueError("Unexpected distance-change group in the rainfall-area table.")

    counts_by_region = []
    for column, reference_name in AREA_REGIONS:
        if not windows[column].isin(AREA_ORDER).all():
            raise ValueError(f"Unexpected area-change group in {column}.")
        counts = pd.crosstab(windows[DISTANCE_COLUMN], windows[column]).reindex(
            index=DISTANCE_GROUPS, columns=AREA_ORDER, fill_value=0,
        )
        reference = pd.read_csv(PIE_COUNTS / reference_name, index_col=0).loc[
            list(DISTANCE_GROUPS), AREA_ORDER
        ]
        pd.testing.assert_frame_equal(counts, reference, check_names=False)
        np.testing.assert_array_equal(counts.sum(axis=1), [4348, 1644])
        counts_by_region.append(counts.to_numpy(dtype=int))
    return counts_by_region


def darken_color(color: str, factor: float):
    rgb = np.asarray(to_rgb(color), dtype=float)
    return tuple(np.clip(rgb * factor, 0.0, 1.0))


def calculate_angles(values, start_angle=90.0):
    values = np.asarray(values, dtype=float)
    boundaries = start_angle - np.r_[0.0, np.cumsum(values / values.sum()) * 360.0]
    return [
        (boundaries[index + 1], boundaries[index])
        for index in range(values.size)
    ]


def add_elliptical_wedge(
    axis,
    theta1,
    theta2,
    center_y,
    facecolor,
    edgecolor,
    linewidth,
    zorder,
):
    wedge = Wedge(
        (0.0, center_y),
        PIE_RADIUS,
        theta1,
        theta2,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    wedge.set_transform(Affine2D().scale(1.0, PIE_VERTICAL_SCALE) + axis.transData)
    wedge.set_zorder(zorder)
    axis.add_patch(wedge)


def draw_3d_pie(axis, counts, percentages, total):
    values = np.asarray(counts, dtype=float)
    percent_values = np.asarray(percentages, dtype=float)
    colors = [AREA_COLORS[group] for group in AREA_ORDER]
    angles = calculate_angles(values, START_ANGLE)

    for layer_index, center_y in enumerate(
        np.linspace(-PIE_DEPTH, 0.0, SIDE_LAYERS, endpoint=False)
    ):
        progress = layer_index / max(SIDE_LAYERS - 1, 1)
        shade_factor = 0.58 + 0.20 * progress
        for (theta1, theta2), color in zip(angles, colors):
            add_elliptical_wedge(
                axis,
                theta1,
                theta2,
                center_y,
                darken_color(color, shade_factor),
                "none",
                0.0,
                1.0 + layer_index * 0.001,
            )

    for (theta1, theta2), color in zip(angles, colors):
        add_elliptical_wedge(
            axis,
            theta1,
            theta2,
            0.0,
            color,
            EDGE_COLOR,
            EDGE_WIDTH,
            3.0,
        )

    for (theta1, theta2), percent in zip(angles, percent_values):
        middle_angle = np.deg2rad((theta1 + theta2) / 2.0)
        label_radius = 0.52
        label_x = label_radius * np.cos(middle_angle)
        label_y = label_radius * np.sin(middle_angle) * PIE_VERTICAL_SCALE

        if percent < 7.0:
            outside_radius = 1.13
            text_x = outside_radius * np.cos(middle_angle)
            text_y = outside_radius * np.sin(middle_angle) * PIE_VERTICAL_SCALE
            axis.annotate(
                f"{percent:.1f}%",
                xy=(label_x, label_y),
                xytext=(text_x, text_y),
                ha="left" if text_x >= 0 else "right",
                va="center",
                fontsize=TEXT_SIZE,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#000000",
                    "linewidth": 1.1,
                },
                zorder=5.0,
            )
        else:
            axis.text(
                label_x,
                label_y,
                f"{percent:.1f}%",
                ha="center",
                va="center",
                fontsize=TEXT_SIZE,
                color="#000000",
                zorder=5.0,
            )

    axis.text(
        0.0,
        -0.82,
        f"$N$ = {int(total):,}",
        ha="center",
        va="top",
        fontsize=TEXT_SIZE,
        color="#000000",
        zorder=6.0,
    )
    axis.set_xlim(-1.25, 1.25)
    axis.set_ylim(-1.02, 0.78)
    axis.set_aspect("equal")
    axis.axis("off")


def draw_rainfall_pies(figure, compositions):
    figure_height = figure.get_figheight()
    centers = (np.mean(COLUMN_CENTERS[:2]), np.mean(COLUMN_CENTERS[2:]))
    width = .38
    height = 3.9 / figure_height
    # Each row shows the inner and outer regions for one distance-change group.
    for group, (letters, bottom) in enumerate(zip_equal(("ab", "cd"), (10.0, 6.0))):
        for letter, center, counts in zip_equal(letters, centers, compositions):
            figure.text(center - width / 2, (bottom + 3.72) / figure_height,
                        letter, fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top")
            values = counts[group]
            total = values.sum()
            axis = figure.add_axes((center - width / 2, bottom / figure_height, width, height))
            draw_3d_pie(axis, values, 100 * values / total, total)

    handles = [
        Patch(facecolor=AREA_COLORS[key], edgecolor="none", label=label)
        for key, label in zip_equal(AREA_ORDER, ("Increase", "Decrease", "Invalid"))
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(np.mean(COLUMN_CENTERS), .987),
                  ncol=3, frameon=False, handlelength=1.2, columnspacing=1.2)


def add_bar_gradient(axis, bar, colors, size):
    height = bar.get_height()
    bottom, top = min(0.0, height), max(0.0, height)
    if np.isclose(bottom, top):
        return
    deep, middle, light = colors
    stops = [(0, "#FFFFFF"), (.56, light), (.79, middle), (1, deep)]
    if height < 0:
        stops = [(1 - position, color) for position, color in reversed(stops)]
    image = axis.imshow(
        np.linspace(0, 1, size).reshape(-1, 1),
        extent=(bar.get_x(), bar.get_x() + bar.get_width(), bottom, top),
        origin="lower", aspect="auto", interpolation="bicubic",
        cmap=LinearSegmentedColormap.from_list("bar_gradient", stops, N=size), zorder=1.8, clip_on=True,
    )
    image.set_clip_path(bar)


def draw_environment_panel(axis, letter, stats, ylabel, tick_spacing, stars):
    counts = stats["SAMPLE_COUNT"].to_numpy(dtype=int)
    np.testing.assert_array_equal(counts, [5992, 890])
    mean, low, high = stats[["MEAN", "CI_LOWER", "CI_UPPER"]].to_numpy(dtype=float).T
    if not np.isfinite([mean, low, high]).all() or np.any((low > mean) | (mean > high)):
        raise ValueError(f"Invalid environment statistics for panel {letter}.")
    data_min = min(0.0, float(low.min()))
    data_max = max(0.0, float(high.max()))
    span = max(data_max - data_min, .1 if letter == "g" else 1.0)
    if np.all(mean < 0):
        near = float(low.min()) - .06 * span
        far = near - .04 * span
        star_y = far - .025 * span
        y_min = star_y - .12 * span
    else:
        near = data_max + (.06 if letter == "f" else .08) * span
        far = near + .04 * span
        star_y = far + .025 * span
        y_min = 0.0 if np.all(mean > 0) else data_min - .16 * span
    y_max = 2.7 if letter in "ef" else 0.0
    x = np.arange(len(counts))
    bars = axis.bar(x, mean, width=.46, color="none", edgecolor="black",
                    linewidth=1.25, zorder=3)
    for bar, colors in zip_equal(bars, BAR_COLORS):
        add_bar_gradient(axis, bar, colors, 2048 if letter == "f" else 1024)
    axis.errorbar(x, mean, yerr=np.vstack([mean - low, high - mean]), fmt="none", color="black",
                  linewidth=1.25, capsize=5, capthick=1.25, zorder=4)
    axis.set_xlim(-.55, 1.55)
    axis.set_ylim(y_min, y_max)
    axis.set_ylabel(ylabel, labelpad=6)
    axis.set_xticks(x, (
        f"All RW\n$N$ = {counts[0]:,}",
        r"$\Delta R_{30} < 0$" + "\n" + r"$\Delta$Outer area $< 0$" + f"\n$N$ = {counts[1]:,}",
    ), rotation=10)
    axis.yaxis.set_major_locator(MultipleLocator(tick_spacing))
    axis.yaxis.set_major_formatter(lambda value, _: Formatter.fix_minus(f"{round(value, 8):g}"))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#C4C4C4", linestyle="--", linewidth=.9)
    axis.tick_params(length=4, width=1)

    axis.plot([0, 0, 1, 1], [near, far, far, near], color="black", linewidth=1.15)
    if stars:
        axis.text(.5, star_y, stars, ha="center", va="bottom", fontweight="bold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    compositions = rainfall_compositions()
    statistics = pd.read_csv(ENVIRONMENT_CSV, keep_default_na=False, float_precision="round_trip")

    plt.rcParams.update({
        "font.family": "Arial", "font.size": TEXT_SIZE, "axes.linewidth": 1.2,
        "axes.labelsize": TEXT_SIZE, "xtick.labelsize": TEXT_SIZE, "ytick.labelsize": TEXT_SIZE,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fallback": None,
        "legend.fontsize": TEXT_SIZE, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
    })
    figure = plt.figure(figsize=(16.5, 14.7))
    draw_rainfall_pies(figure, compositions)
    environment_scale = 9.0 / figure.get_figheight()
    panels = (
        (r"Change in VWS (m s$^{-1}$)", .5),
        ("Change in translation speed (kt)", .5),
        ("Change in SST (K)", .2),
        ("Change in RH (%)", 1),
    )
    for letter, center, (ylabel, step) in zip_equal("efgh", COLUMN_CENTERS, panels):
        stats = statistics.loc[statistics["PANEL"].eq(letter)].sort_values("GROUP_ORDER")
        significance = stats.iloc[0]
        axis = figure.add_axes((center - .087, .159 * environment_scale, .174,
                                .430 * environment_scale))
        draw_environment_panel(axis, letter, stats, ylabel, step, significance["SIGNIFICANCE_STARS"])
        figure.text(center - PANEL_LABEL_OFFSET, .620 * environment_scale,
                    letter, fontsize=PANEL_LABEL_SIZE,
                    fontweight="bold", va="top")
        print(f"{letter}: p = {float(significance['ONE_SIDED_P_VALUE']):.5g}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        path = args.output_dir / f"EXTENDED_DATA_FIG4.{fmt}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
