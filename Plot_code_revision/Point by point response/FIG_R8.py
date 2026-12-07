"""Plot the intensity and circulation responses to two WRF weakening forcings."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont, get_font
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "WRF_revision"
SUPPORT_DIR = PROJECT_ROOT / "Data" / "Support" / "WRF"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"
CASES = ("EXP", "SST")
SST_PINK = "#DEAEC3"
METRICS = ("radial", "convergence", "omega", "rain")


def read_intensity(data_dir, reference):
    source = data_dir / reference["DEFAULT_INPUT"].name
    samples = reference["load_aligned_csv"](source, "SST")
    data = samples.loc[samples["experiment"].eq("SST")]
    expected = pd.MultiIndex.from_product([("SST",), reference["STRENGTHS"], reference["HOURS"]],
                                          names=["experiment", "initial_strength", "forecast_hour"])
    actual = pd.MultiIndex.from_frame(data[expected.names])
    if not actual.is_unique or not expected.symmetric_difference(actual).empty:
        raise ValueError("Expected ten SST members with one value at each hour from 0 to 30.")
    if not np.isfinite(data[["vmax10_ms", "pmin_hpa"]].to_numpy()).all():
        raise ValueError("Wind speed and pressure must be finite for all members and times.")
    return data, reference["calculate_means"](data)


def read_changes(data_dir, reference):
    loaders = {"radial": "radial_samples", "convergence": "convergence_samples",
               "omega": "omega_samples", "rain": "rain_samples"}
    return {metric: reference[loader](data_dir / reference["FILES"][metric])
            for metric, loader in loaders.items()}


def draw_intensity(axis, data, means, spec, reference):
    column = spec["column"]
    for _, member in data.groupby("initial_strength"):
        member = member.sort_values("forecast_hour")
        axis.plot(member["forecast_hour"], member[column], color=SST_PINK,
                  linewidth=.8, alpha=.36, zorder=2)
    axis.plot(means["forecast_hour"], means[f"mean_{column}"],
              color=SST_PINK, linewidth=2.65, zorder=4)
    hours = reference["HOURS"]
    lo, hi = spec["ylim"]
    values = data[column]
    lo = min(lo, 5 * np.floor(values.min() / 5))
    hi = max(hi, 5 * np.ceil(values.max() / 5))
    axis.set(xlim=(hours[0], hours[-1]), xticks=hours[::5], xlabel="Time (h)",
             ylim=(lo, hi), yticks=spec["yticks"], ylabel=spec["ylabel"])


def draw_changes(axis, metric, frame, colors, reference):
    spec = reference["AXIS_SETTINGS"][metric]
    regions = spec["xlabel_names"] if metric == "radial" else reference["REGIONS"]
    positions = np.arange(len(regions))
    side_margin = .34 if metric == "radial" else .36
    xlim = (-side_margin, positions[-1] + side_margin)
    axis_width_pt = axis.get_position().width * axis.figure.get_figwidth() * 72
    # Convert the same physical box width to each panel's data coordinates.
    width = 25 * (xlim[1] - xlim[0]) / axis_width_pt
    for case, pair, offset in zip_equal(CASES, reference["PAIRS"], (-.55, .55)):
        subset = frame.loc[frame["comparison"].eq(pair)]
        boxes = []
        for region in regions:
            members = subset.loc[subset["region"].eq(region)].sort_values("initial_strength")
            if tuple(members["initial_strength"]) != reference["STRENGTHS"]:
                raise ValueError(f"{metric} / {region} / {pair} does not contain all ten members.")
            stats, _ = reference["stats_of_ten"](members["value"], f"{region}: {pair}")
            boxes.append(stats)
        axis.bxp(boxes, positions=positions + offset * width, widths=width, capwidths=.21 * width,
                 showfliers=False, manage_ticks=False, patch_artist=True,
                 boxprops={"facecolor": colors[case], "edgecolor": "black", "linewidth": 1.5},
                 medianprops={"color": "black", "linewidth": 1.7},
                 whiskerprops={"color": "black", "linewidth": 1.5},
                 capprops={"color": "black", "linewidth": 1.5})
    ylabel = spec["ylabel"].replace("500-hPa ", "") if metric == "omega" else spec["ylabel"]
    axis.set(xlim=xlim,
             xticks=positions, xticklabels=spec["xlabel_names"],
             ylim=(spec["YMIN"], spec["YMAX"]), yticks=spec["YTICKS"], ylabel=ylabel)
    axis.set_yticklabels([reference["pretty_tick"](tick, spec["tick_scale"]) for tick in spec["YTICKS"]])
    axis.annotate(spec["multiplier"], (0, 1), xycoords="axes fraction", xytext=(0, 6),
                  textcoords="offset points", va="bottom")
    axis.axhline(0, color="black", linestyle="--", linewidth=1.1, zorder=2)


def draw_figure(intensity, means, changes, intensity_reference, contrast_reference):
    colors = {"EXP": contrast_reference["BLUE"], "SST": SST_PINK}
    figure = plt.figure(figsize=(16.5, 11.5))
    grid = figure.add_gridspec(2, 1, left=.076, right=.981, bottom=.10, top=.921,
                              hspace=.602, height_ratios=(.94, 1.09))
    top_axes = grid[0].subgridspec(1, 2, wspace=.23).subplots().ravel()
    bottom_axes = grid[1].subgridspec(1, 4, wspace=.43,
                                     width_ratios=(1.32, 1, 1, 1)).subplots().ravel()
    for axis, key in zip_equal(top_axes, ("vmax", "pmin")):
        draw_intensity(axis, intensity, means, intensity_reference["PLOT_SPECS"][key],
                       intensity_reference)
    for axis, metric in zip_equal(bottom_axes, METRICS):
        draw_changes(axis, metric, changes[metric], colors, contrast_reference)
    bottom_axes[-1].yaxis.labelpad = 1
    for letter, axis in zip_equal("abcdef", (*top_axes, *bottom_axes)):
        axis.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-28, 6),
                      textcoords="offset points", fontsize=26, fontweight="bold", va="bottom")
        axis.set_axisbelow(True)
        axis.grid(axis="both" if letter in "ab" else "y", linestyle="--",
                  linewidth=.75, color="#9E9E9E", alpha=.56)

    labels = ("Enthalpy flux shutdown", "SST reduction")
    box_handles = [Patch(facecolor=colors[case], edgecolor="black", linewidth=1.5, label=label)
                   for case, label in zip_equal(CASES, labels)]
    figure.legend(handles=box_handles, loc="center", bbox_to_anchor=(.529, .514), ncols=2,
                  frameon=False, handlelength=1.7, borderaxespad=0, borderpad=0, columnspacing=2.6)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--support-dir", type=Path, default=SUPPORT_DIR)
    args = parser.parse_args()
    code_dir = args.support_dir
    intensity_reference = run_path(str(code_dir / "plot_SST_vs_CTRL_intensity.py"))
    contrast_reference = run_path(str(code_dir / "plot_SST_vs_EF_boxplots.py"))
    intensity, means = read_intensity(args.data_dir, intensity_reference)
    changes = read_changes(args.data_dir, contrast_reference)
    for properties in ({}, {"weight": "bold"}):
        font = findfont(FontProperties(family="Arial", **properties), fallback_to_default=False)
        if get_font(font).family_name != "Arial":
            raise RuntimeError(f"Expected Arial, but Matplotlib resolved {font}.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Arial", "font.size": 20, "axes.linewidth": 1.25,
                         "mathtext.cal": "Arial", "mathtext.sf": "Arial",
                         "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
                         "mathtext.fallback": None,
                         "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"}):
        figure = draw_figure(intensity, means, changes, intensity_reference, contrast_reference)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"FIG_R8.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path.resolve())
        plt.close(figure)


if __name__ == "__main__":
    main()
