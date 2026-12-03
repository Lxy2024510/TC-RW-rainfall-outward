"""Draw the 0–24 h composites for the 384 first open-ocean RW windows."""

import argparse
from os.path import relpath
from pathlib import Path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import Formatter, MultipleLocator
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "Figure_data" / "Revision" / "First_RW_384"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Extended Data"
HOURS = np.arange(0, 25, 3)
N_TC = 384
ORANGE = "#D97825"
BLUE = "#56A1B8"
PINK = "#D5A0B6"
STATISTICS = ("MEAN", "CI95_LOWER", "CI95_UPPER")


def read_summary(filename, time_column="RELATIVE_HOUR"):
    frame = pd.read_csv(DATA_DIR / filename).sort_values(time_column)
    if not frame["N_TC"].eq(N_TC).all() or not np.array_equal(frame[time_column], HOURS):
        raise ValueError(f"Expected one result per 3-h time point for {N_TC} TCs in {filename}.")
    return frame


def series(frame, prefix, unit_suffix=""):
    columns = [f"{prefix}_{stat}{unit_suffix}" for stat in STATISTICS]
    values = frame[columns].to_numpy(dtype=float)
    mean, low, high = values.T
    if not np.isfinite(values).all() or np.any((low > mean) | (mean > high)):
        raise ValueError(f"Invalid means or 95% confidence intervals for {prefix}.")
    return values


def load_series():
    rain_intensity = read_summary("Rain_intensity/MEAN_AND_BOOTSTRAP_95CI_BY_RELATIVE_HOUR.csv")
    w500 = read_summary("W500/MEAN_W500_AND_BOOTSTRAP_95CI_BY_RELATIVE_HOUR.csv")
    conv = read_summary("Convergence_500PB/MEAN_RAIN_CONVERGENCE_AND_BOOTSTRAP_95CI.csv")
    mass = read_summary("Mass_flux_500PB/MEAN_MASS_FLUX_AND_BOOTSTRAP_95CI.csv")
    cp = read_summary("ERA5_CP/CP_OUTER_200_500_384_TIMESERIES_AND_95CI.csv", "RELATIVE_START_H")

    rain = series(rain_intensity, "RAIN_AREA_30_200_500_KM2")
    np.testing.assert_allclose(rain, series(conv, "HEAVY_RAIN_AREA_200_500", "_KM2"), rtol=1e-12)
    np.testing.assert_array_equal(cp["RELATIVE_END_H"], HOURS + 3)

    inner = series(mass, "F200_500_PB_KG_S")
    outer = series(mass, "F500_500_PB_KG_S")
    net = series(mass, "F500_MINUS_F200_500_PB_KG_S")
    np.testing.assert_allclose(net[:, 0], outer[:, 0] - inner[:, 0], rtol=1e-12)
    return {
        "rain": rain,
        "intensity": series(rain_intensity, "INTENSITY_KT"),
        "inner_flux": inner,
        "outer_flux": outer,
        "net_flux": net,
        "convergence": series(conv, "CONVERGENCE_500_PB_200_500", "_S_INV"),
        "w500": series(w500, "UPWARD_MINUS_OMEGA500", "_PA_S"),
        "cp": series(cp, "CP", "_MM_3H"),
    }


def draw_series(axis, values, color, label=None):
    mean, low, high = values.T
    lower_limit, upper_limit = axis.get_ylim()
    if low.min() < lower_limit or high.max() > upper_limit:
        raise ValueError(f"The axis would clip an interval in {axis.get_ylabel()}.")
    axis.fill_between(HOURS, low, high, color=color, alpha=.16, linewidth=0, zorder=2)
    axis.plot(HOURS, mean, color=color, marker="o", linestyle="-", markersize=5.5,
              linewidth=2.2, label=label, zorder=4)


def set_y_axis(axis, label, limits, step, exponent):
    scale = 10.0 ** exponent
    axis.set_ylim(*limits)
    axis.set_ylabel(label, labelpad=7)
    axis.yaxis.set_major_locator(MultipleLocator(step, offset=limits[0]))
    axis.yaxis.set_major_formatter(lambda value, _: Formatter.fix_minus(f"{value / scale:g}"))
    axis.tick_params(axis="y", length=4.5, width=1.1)
    if exponent:
        axis.text(0, 1.012, Formatter.fix_minus(f"1e{exponent}"), transform=axis.transAxes,
                  va="bottom", ha="left")


def draw_boundary_fluxes(axis, data):
    set_y_axis(axis, r"Mass flux (kg s$^{-1}$)", (3e9, 18e9), 3e9, 9)
    for metric, color, label in (
        ("inner_flux", PINK, "200 km"),
        ("outer_flux", BLUE, "500 km"),
        ("net_flux", ORANGE, "200–500 km net flux"),
    ):
        draw_series(axis, data[metric], color, label=label)
    axis.legend(loc="upper right", frameon=False, handlelength=1.5,
                handletextpad=.45, labelspacing=.20, borderaxespad=.42, borderpad=0)


def draw_figure(data):
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 18, "axes.linewidth": 1.2,
        "axes.labelsize": 18, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fallback": None,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
    })
    figure = plt.figure(figsize=(13.35, 12.6))
    # Match the physical panel size used by Extended Data Fig. 7.
    panel_width = .232
    panel_height = (14.75 * .342) / figure.get_figheight()
    panels = (
        ("intensity", "TC intensity (kt)", (70, 120), 10, 0),
        None,
        ("convergence", r"Convergence in outer region (s$^{-1}$)", (1.2e-6, 2.2e-6), .2e-6, -6),
        ("w500", r"Vertical velocity in outer region (Pa s$^{-1}$)", (.08, .13), .01, -1),
        ("rain", r"Heavy-rainfall area in outer region (km$^2$)", (1000, 6000), 1000, 3),
        ("cp", "Convective rainfall rate\n" r"in outer region (mm $3\,\mathrm{h}^{-1}$)", (.7, 1.2), .1, 0),
    )
    left_edges = (.078, .409, .740)
    row_bottoms = (.555, .083)
    for index, (letter, panel) in enumerate(zip_equal("abcdef", panels)):
        row, col = divmod(index, len(left_edges))
        left, bottom = left_edges[col], row_bottoms[row]
        axis = figure.add_axes((left, bottom, panel_width, panel_height))
        axis.set_xlim(-.6, 24.6)
        axis.set_xticks(HOURS[::2])
        axis.tick_params(axis="x", length=4.5, width=1.1)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#C4C4C4", linestyle="--", linewidth=.85)
        figure.text(left - .057, bottom + panel_height + .026, letter,
                    fontsize=26, fontweight="bold", va="top")
        if panel is None:
            draw_boundary_fluxes(axis, data)
        else:
            metric, label, limits, step, exponent = panel
            set_y_axis(axis, label, limits, step, exponent)
            draw_series(axis, data[metric], BLUE)

    figure.supxlabel("Time (h)", x=.525, y=.023, fontsize=18)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    figure = draw_figure(load_series())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        path = args.output_dir / f"EXTENDED_DATA_FIG6.{fmt}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
