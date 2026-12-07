"""Plot the WRF EXP responses for doubled initial TC size."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "WRF_revision"
REFERENCE_SCRIPT = PROJECT_ROOT / "Data" / "Support" / "WRF" / "plot_2times_EXP_results.py"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"
MEMBERS = tuple(range(42, 52))
REGIONS = ("0_200km", "200_500km")
DOUBLED_SIZE = 2
COLOR = "#DEAEC3"
METRICS = (
    ("convergence", "conv", "s^-1"),
    ("vertical_velocity", "omega", "Pa s^-1"),
    ("heavy_rainfall_area", "rain", "km^2"),
)


def sample_table(values, metric, unit):
    samples = values[["initial_strength", "region", "value"]].copy()
    samples = samples.rename(columns={"initial_strength": "initial_wind_speed_m_s"})
    samples.insert(0, "calculation", "EXP change from 0 h")
    samples.insert(0, "unit", unit)
    samples.insert(0, "metric", metric)
    samples.insert(0, "tc_size_multiplier", DOUBLED_SIZE)
    return samples


def read_data(data_dir, reference):
    samples = [
        sample_table(reference["read_samples"](key, "2", data_dir), metric, unit)
        for metric, key, unit in METRICS
    ]
    return pd.concat(samples, ignore_index=True)


def read_intensity(data_dir, reference):
    path = data_dir / reference["INTENSITY_CSV"]
    intensity = reference["read_exp"](path)
    keys = ["initial_strength", "forecast_hour"]
    expected = pd.MultiIndex.from_product([MEMBERS, reference["HOURS"]], names=keys)
    if not pd.MultiIndex.from_frame(intensity[keys]).equals(expected):
        raise ValueError(f"{path.name} must contain all ten EXP members at each hour.")
    if not np.isfinite(intensity[["vmax10_ms", "pmin_hpa"]].to_numpy()).all():
        raise ValueError(f"{path.name} contains nonfinite EXP wind speed or central pressure.")
    means = reference["compute_means"](intensity)
    return intensity.assign(tc_size_multiplier=DOUBLED_SIZE), means.assign(tc_size_multiplier=DOUBLED_SIZE)


def label_panel(axis, letter, exponent=None):
    axis.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-8, 14),
                  textcoords="offset points", ha="left", va="baseline", fontsize=26, fontweight="bold")
    if exponent is not None:
        axis.annotate(exponent, (0, 1), xycoords="axes fraction", xytext=(20, 14),
                      textcoords="offset points", ha="left", va="baseline")


def draw_intensity_row(figure, members, means, reference, plot_bottom, plot_width, plot_height, gap):
    figure_width, figure_height = figure.get_size_inches()
    left_margin = reference["AXES_LEFT"] * reference["FIGSIZE_2"][0]
    mean_linewidth = reference["MEAN_LINEWIDTH"]
    hours = reference["HOURS"]
    for index, (letter, metric, limit_key) in enumerate(
        (("a", "vmax", "VMAX"), ("b", "pmin", "PMIN"))
    ):
        left = left_margin + index * (plot_width + gap)
        axis = figure.add_axes((left / figure_width, plot_bottom / figure_height,
                                plot_width / figure_width, plot_height / figure_height))
        spec = reference["METRICS"][metric]
        column = spec["column"]
        for _, member in members.groupby("initial_strength"):
            axis.plot(member["forecast_hour"], member[column], color=COLOR,
                      linewidth=reference["MEMBER_LINEWIDTH"], alpha=reference["MEMBER_ALPHA"], zorder=2)
        axis.plot(means["forecast_hour"], means[f"mean_{column}"], color=COLOR,
                  linewidth=mean_linewidth, zorder=5)
        default_min, default_max = reference[f"{limit_key}_YLIM"]
        step = reference[f"{limit_key}_TICK_STEP"]
        observed = members[column]
        limits = (min(default_min, step * np.floor(observed.min() / step)),
                  max(default_max, step * np.ceil(observed.max() / step)))
        axis.set(xlim=(hours[0], hours[-1]), xticks=hours[::5], xlabel="Time (h)",
                 ylim=limits, yticks=reference["metric_ticks"](limits, step),
                 ylabel=spec["ylabel"])
        axis.set_axisbelow(True)
        axis.grid(True, color=reference["GRID_COLOR"], linewidth=reference["GRID_LINEWIDTH"],
                  alpha=reference["GRID_ALPHA"], linestyle="--")
        label_panel(axis, letter)


def draw_figure(data, intensity, means, reference):
    panel_width, panel_height = reference["FIGSIZE_2"]
    axes_left, axes_right = reference["AXES_LEFT"], reference["AXES_RIGHT"]
    axes_bottom, axes_top = reference["AXES_BOTTOM"], reference["AXES_TOP"]
    intensity_gap = 1.66
    end_tick_clearance = .14
    intensity_width = ((2 + axes_right - axes_left) * panel_width - intensity_gap - end_tick_clearance) / 2
    source_width, source_height = reference["FIGSIZE"]
    source_axes_width = source_width * (reference["INT_AXES_RIGHT"] - reference["INT_AXES_LEFT"])
    source_axes_height = source_height * (reference["INT_AXES_TOP"] - reference["INT_AXES_BOTTOM"])
    intensity_height = intensity_width * source_axes_height / source_axes_width
    intensity_bottom = panel_height + 1.22
    figure_height = intensity_bottom + intensity_height + .70
    figure = plt.figure(figsize=(3 * panel_width, figure_height))
    centers = np.asarray(reference["POSITIONS_2"])
    box_width = reference["BOX_WIDTH_2"]
    # Keep the last boxplot aligned with the upper-right time series.
    boxplot_height = (axes_top - axes_bottom) * panel_height
    boxplot_width = boxplot_height / reference["BASE_BOX_ASPECT"]
    boxplot_step = (2 * intensity_width + intensity_gap - boxplot_width) / (len(METRICS) - 1)

    draw_intensity_row(figure, intensity, means, reference, intensity_bottom, intensity_width,
                       intensity_height, intensity_gap)

    for index, (letter, metric_spec) in enumerate(zip_equal("cde", METRICS)):
        metric, reference_key, _ = metric_spec
        config = reference["Y_AXIS"][reference_key, "2"]
        style = reference["METRIC"][reference_key]
        left = axes_left * panel_width + index * boxplot_step
        axis = figure.add_axes((left / figure.get_figwidth(),
                                axes_bottom * panel_height / figure_height,
                                boxplot_width / figure.get_figwidth(), boxplot_height / figure_height))
        axis.set_box_aspect(reference["BASE_BOX_ASPECT"])
        panel = data.loc[data["metric"].eq(metric)]
        stats = [
            reference["box_stats"](panel.loc[panel["region"].eq(region), "value"],
                                   f"{metric} {region}")
            for region in REGIONS
        ]
        axis.bxp(stats, positions=centers, widths=box_width,
                 capwidths=box_width * reference["CAP_WIDTH_RATIO"], patch_artist=True,
                 showfliers=False, manage_ticks=False,
                 boxprops={"facecolor": COLOR, "edgecolor": "black",
                           "linewidth": reference["BOX_LINEWIDTH"]},
                 medianprops={"color": "black", "linewidth": reference["MEDIAN_LINEWIDTH"]},
                 whiskerprops={"color": "black", "linewidth": reference["WHISKER_LINEWIDTH"]},
                 capprops={"color": "black", "linewidth": reference["CAP_LINEWIDTH"]})
        axis.axhline(0, color="black", linewidth=reference["ZERO_LINEWIDTH"], linestyle="--", zorder=1)
        axis.set(xlim=(reference["X2_MIN"], reference["X2_MAX"]), xticks=centers,
                 xticklabels=[label for _, label in reference["REGION_NAMES"]["2"]],
                 ylim=(config["ymin"], config["ymax"]), ylabel=style["ylabel"].replace("500-hPa ", ""))
        ticks = reference["axis_ticks"](config["ymin"], config["ymax"], config["step"])
        axis.set_yticks(ticks, [reference["format_tick"](tick, style["scale"]) for tick in ticks])
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=reference["GRID_COLOR"], linewidth=reference["GRID_LINEWIDTH"],
                  alpha=reference["GRID_ALPHA"], linestyle="--")
        label_panel(axis, letter, style["exponent"])

    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--reference-script", type=Path, default=REFERENCE_SCRIPT)
    args = parser.parse_args()
    reference = run_path(str(args.reference_script))
    data = read_data(args.data_dir, reference)
    intensity, means = read_intensity(args.data_dir, reference)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context():
        reference["setup_strict_arial"]()
        figure = draw_figure(data, intensity, means, reference)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"FIG_R6.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path.resolve())
        plt.close(figure)


if __name__ == "__main__":
    main()
