"""Plot the three boxplots of convergence, upward motion and heavy rainfall in Fig. R13."""

import argparse
from os.path import relpath
from pathlib import Path

from more_itertools import zip_equal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "WRF_revision"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"
FILES = {
    "rain": "rain_area_CTRL_EXP_SST_F00_F30_5rings.csv",
    "omega": "omega500_CTRL_EXP_SST_F0baseline_F15_F30_Ft_minus_F0_5rings_hourly.csv",
    "convergence": "convergence500_bottom_CTRL_EXP_SST_F0_F15_F30_Ft_minus_F0_5rings_hourly.csv",
}
CASES = ("CTRL", "EXP")
STRENGTHS = tuple(range(42, 52))
LATE_HOURS = tuple(range(15, 31))
RAIN_HOURS = (0, 18, 21, 24, 27, 30)
RADIUS_EDGES = tuple(range(0, 501, 100))
RADIUS_ZONES = tuple(f"{r}_{r + 100}km" for r in RADIUS_EDGES[:-1])

COLORS = ("#56A1B8", "#DEAEC3", "#7F7F7F")

def read_csv_grid(path, coordinates, columns):
    """Read an ordered, complete grid of CTRL and EXP samples."""
    names = list(coordinates)
    frame = pd.read_csv(path, usecols=names + list(columns))
    selection = frame[names[0]].astype(str).str.strip().str.upper().replace({"CE": "EXP"})
    frame[names[0]] = selection
    for name, values in coordinates.items():
        frame = frame.loc[frame[name].isin(values)]
    index = pd.MultiIndex.from_product(coordinates.values(), names=names)
    indexed = frame.set_index(names)
    if not indexed.index.is_unique:
        raise ValueError(f"Duplicate CTRL/EXP samples in {path.name}")
    values = indexed.reindex(index)[list(columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid CTRL/EXP samples in {path.name}")
    return values.reshape(*(len(coordinate) for coordinate in coordinates.values()), len(columns))


def load_changes(data_dir):
    rain = read_csv_grid(data_dir / FILES["rain"], {
        "case": CASES, "initial_strength": STRENGTHS, "region": RADIUS_ZONES, "forecast_hour": RAIN_HOURS,
    }, ("heavy_area_km2",))[..., 0]
    diagnostic_grid = {
        "experiment": CASES, "initial_strength": STRENGTHS,
        "region": RADIUS_ZONES, "forecast_hour": LATE_HOURS,
    }
    omega = read_csv_grid(data_dir / FILES["omega"], diagnostic_grid,
                          ("change_omega_500_area_mean_Pa_s",))[..., 0]
    convergence = read_csv_grid(data_dir / FILES["convergence"], diagnostic_grid,
                                ("change_convergence_area_mean_s1",))[..., 0]
    rain_change = (rain[..., 1:] - rain[..., :1]).mean(axis=-1)
    # Preserve the source figure's positive-upward convention.
    return convergence.mean(axis=-1), -omega.mean(axis=-1), rain_change


def draw_boxes(ax, change, ylabel, unit_scale, exponent, limits, ticks):
    data = (*change, change[1] - change[0])
    boxes = []
    positions = []
    for offset, values in zip_equal((-.247, 0, .247), data):
        for index, samples in enumerate(values.T):
            p5, p25, median, p75, p95 = np.percentile(samples / unit_scale, (5, 25, 50, 75, 95))
            boxes.append(dict(whislo=p5, q1=p25, med=median, q3=p75, whishi=p95, fliers=[]))
            positions.append(index + offset)
    if min(box["whislo"] for box in boxes) < limits[0] or max(box["whishi"] for box in boxes) > limits[1]:
        raise ValueError(f"The axis limits would clip a whisker in {ylabel}.")
    artists = ax.bxp(boxes, positions=positions, widths=.155, capwidths=.035, patch_artist=True,
                     showfliers=False, manage_ticks=False, boxprops={"lw": 1.5},
                     whiskerprops={"lw": 1.5}, capprops={"lw": 1.5},
                     medianprops={"lw": 1.8, "color": "black"})
    for box, color in zip_equal(artists["boxes"], np.repeat(COLORS, len(RADIUS_ZONES))):
        box.set_facecolor(color)
    ax.set(xlim=(-.49, 4.49), xticks=np.arange(len(RADIUS_ZONES)), ylabel=ylabel,
           ylim=limits, yticks=ticks)
    ax.set_xticklabels([f"{r}–{r + 100} km" for r in RADIUS_EDGES[:-1]])
    ax.text(0, 1.018, exponent, transform=ax.transAxes, va="bottom")
    ax.axhline(0, color="black", linestyle="--", lw=1.1, zorder=1)
    ax.grid(axis="y", color="#9E9E9E", linestyle="--", alpha=.55, lw=.85)


def draw_figure(changes):
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 18, "axes.linewidth": 1.2,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.fallback": None, "pdf.fonttype": 42,
        "axes.axisbelow": True, "xtick.major.size": 5, "ytick.major.size": 5,
        "xtick.major.width": 1.1, "ytick.major.width": 1.1,
    })

    box_height = 2.95
    box_pitch = 3.60
    bottom = .65
    top_box_bottom = bottom + 2 * box_pitch
    left, right = .108, .965
    figure_width = 16.5
    height = top_box_bottom + box_height + .85
    figure = plt.figure(figsize=(figure_width, height), facecolor="white")

    specs = (
        (r"Change in convergence (s$^{-1}$)", 1e-6, "1e−6", (-30, 20), (-30, -20, -10, 0, 10, 20)),
        ("Change in vertical\n" r"velocity (Pa s$^{-1}$)", .1, "1e−1", (-15, 10), (-15, -10, -5, 0, 5, 10)),
        ("Change in heavy-rainfall\n" r"area (km$^2$)", 1e3, "1e3", (-12, 6), range(-12, 7, 3)),
    )
    axes = []
    for index, (letter, values, spec) in enumerate(zip_equal("abc", changes, specs)):
        panel_bottom = bottom + (2 - index) * box_pitch
        axis = figure.add_axes((left, panel_bottom / height, right - left, box_height / height))
        figure.text(left - .071, (panel_bottom + box_height + .37) / height, letter,
                    fontsize=26, fontweight="bold", ha="left", va="top")
        draw_boxes(axis, values, *spec)
        axes.append(axis)

    handles = [Patch(facecolor=color, edgecolor="#444444", linewidth=.9, label=label)
               for label, color in zip_equal((*CASES, "EXP minus CTRL"), COLORS)]
    axes[0].legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1 + .14 / box_height),
                   frameon=False, ncol=3, handlelength=2, handleheight=.65,
                   handletextpad=.65, columnspacing=2.2, borderaxespad=0)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    figure = draw_figure(load_changes(args.data_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = args.output_dir / f"FIG_R13.{extension}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
