"""Draw the four panels of revised main Fig. 1 from project-local CSV files."""

import argparse
from os.path import relpath
from pathlib import Path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as PlotPath
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "Figure_data" / "Revision" / "Main_fig1"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Main manuscript"
RW_BLUE = "#56A1BB"
MAP_COLORS = (RW_BLUE, "#FBC8DB", "#DEAEC3")
INTENSITY_LABELS = ("[0,5th]", "(5th,25th]", "(25th,50th)", "50th",
                    "(50th,75th)", "[75th,95th)", "[95th,100th]")
BASINS = ("WP", "EP", "NA", "SI", "SP", "NI")
SPATIAL_LABELS = ("NH", "SH", *BASINS)
RADIAL_CHANGE = "DELTA_R30_KM"
GRID_SIZE = 5
MIN_WINDOWS = 10
Y_LIMITS = (-394.09199753761925, 300)
ANNOTATION_Y = -351.3405571239532


def read_violin_samples():
    windows = pd.read_csv(DATA_DIR / "VIOLIN_WINDOWS.csv",
                          keep_default_na=False, na_values=[""], float_precision="round_trip")
    wind = windows["DELTA_WIND_KT"]
    delta = windows[RADIAL_CHANGE]
    if not np.isfinite(windows[["DELTA_WIND_KT", RADIAL_CHANGE]]).all(axis=None):
        raise ValueError("Invalid wind or rainfall-distance change in the violin input.")
    intensity_masks = (
        wind.le(-30), wind.gt(-30) & wind.le(-8), wind.gt(-8) & wind.lt(0), wind.eq(0),
        wind.gt(0) & wind.lt(12), wind.ge(12) & wind.lt(30), wind.ge(30),
    )
    intensity = [delta.loc[mask].to_numpy() for mask in intensity_masks]
    if sum(map(len, intensity)) != len(windows):
        raise ValueError("The wind-change groups do not cover all windows.")

    rw = windows.loc[intensity_masks[0]]
    latitude = pd.to_numeric(rw["START_LAT"], errors="coerce")
    # The source PLOT restores the North Atlantic code in empty basin fields.
    basin = rw["START_BASIN"].fillna("NA")
    regions = (latitude.gt(0), latitude.lt(0), *(basin.eq(code) for code in BASINS))
    spatial = [rw.loc[mask, RADIAL_CHANGE].to_numpy() for mask in regions]
    if sum(map(len, spatial[:2])) != len(rw) or sum(map(len, spatial[2:])) != len(rw):
        raise ValueError("Some RW windows are missing a hemisphere or basin.")
    return intensity, spatial


def draw_violin_panel(axis, groups, labels, letter, rotation):
    full_samples = []
    central_samples = []
    for position, (label, values) in enumerate(zip_equal(labels, groups)):
        if not len(values):
            raise ValueError(f"No observations for {letter}, {label}.")
        sample = pd.DataFrame({"group": label, "change": values})
        full_samples.append(sample)
        low, high = np.percentile(values, [5, 95])
        central_samples.append(sample.loc[sample["change"].between(low, high)])
        count = f"{len(values):,}".replace(",", "{,}")
        positive = np.mean(values > 0) * 100
        axis.text(position, ANNOTATION_Y, rf"$N = {count}$" + "\n" + rf"$P = {positive:.1f}\%$",
                  ha="center", va="center", fontsize=13.2, linespacing=1.35)
        print(f"{letter} {label}: N={len(values):,}, P={positive:.1f}%")

    sns.violinplot(data=pd.concat(central_samples, ignore_index=True), x="group", y="change",
                   order=labels, color=RW_BLUE, cut=0, inner=None, width=.42,
                   linewidth=1.35, density_norm="width", ax=axis)
    sns.boxplot(data=pd.concat(full_samples, ignore_index=True), x="group", y="change",
                order=labels, showfliers=False, showcaps=False, whis=0, width=.07,
                boxprops={"facecolor": "white", "edgecolor": "black", "alpha": .90,
                          "linewidth": 1.25, "zorder": 4},
                whiskerprops={"linewidth": 0},
                medianprops={"color": "black", "linewidth": 1.45, "zorder": 5}, ax=axis)

    axis.set(xlabel="", ylabel="", ylim=Y_LIMITS, yticks=range(-300, 301, 100))
    axis.tick_params(direction="out", length=4.5, width=1.05, top=False, right=False)
    axis.tick_params(axis="x", pad=6, labelrotation=rotation)
    axis.tick_params(axis="y", labelleft=letter == "a")
    if letter == "a":
        axis.set_ylabel("Change in radial distance of\nTC heavy rainfall (km)", labelpad=8)
    axis.set_axisbelow(True)
    axis.grid(axis="y", linestyle="--", color="#AAAAAA", alpha=.62, linewidth=.65)
    axis.get_ygridlines()[0].set_visible(False)
    axis.axhline(0, color="black", linestyle="--", linewidth=1.1, zorder=2)


def read_map_inputs():
    grid = pd.read_csv(DATA_DIR / "RW_PROBABILITY_GRID.csv")
    if grid.duplicated(["GRID_LON_MIN", "GRID_LAT_MIN"]).any():
        raise ValueError("Duplicate 5-degree grid cells.")
    if not ((0 <= grid.GT50_COUNT) & (grid.GT50_COUNT <= grid.GT0_COUNT)
            & (grid.GT0_COUNT <= grid.RW_COUNT)).all():
        raise ValueError("Inconsistent RW totals and exceedance counts.")
    visible = grid.loc[grid.RW_COUNT.ge(MIN_WINDOWS) & grid.GRID_LAT_MIN.between(-50, 45)]
    vertices = pd.read_csv(DATA_DIR / "NATURAL_EARTH_110M_MAP_PATHS.csv")
    # These vector vertices use the original Plate Carrée map frame centered at 180°.
    path_codes = {"M": PlotPath.MOVETO, "L": PlotPath.LINETO, "Z": PlotPath.CLOSEPOLY}
    paths = {"LAND": [], "COASTLINE": []}
    for (layer, _), part in vertices.groupby(["LAYER", "PATH_ID"], sort=False):
        path = PlotPath(part[["X_DEG_FROM_180", "LAT_DEG"]].to_numpy(),
                        part["COMMAND"].map(path_codes).to_numpy(dtype=np.uint8))
        paths[layer].append(path)
    return visible, paths


def draw_map_panel(axis, grid, basemap, count_column, event):
    axis.set(xlim=(-180, 180), ylim=(-50, 50),
             xticks=[-120, -60, 0, 60, 120],
             xticklabels=["60°E", "120°E", "180°", "120°W", "60°W"],
             yticks=[-30, 0, 30], yticklabels=["30°S", "0°", "30°N"])
    axis.set_aspect("equal", adjustable="box")
    axis.tick_params(direction="out", length=4.5, width=1.05, labelsize=17)
    for path in basemap["LAND"]:
        axis.add_patch(PathPatch(path, facecolor="#D9D9D9", edgecolor="none", zorder=1))

    probabilities = grid[count_column] / grid["RW_COUNT"]
    classes = np.searchsorted((.50, .70), probabilities, side="right")
    cells = grid[["GRID_LON_MIN", "GRID_LAT_MIN"]].itertuples(index=False, name=None)
    for (lon, lat), index in zip_equal(cells, classes):
        axis.add_patch(Rectangle((lon - 180, lat), GRID_SIZE, GRID_SIZE,
                                 facecolor=MAP_COLORS[index], edgecolor="none", zorder=2))
    for path in basemap["COASTLINE"]:
        axis.add_patch(PathPatch(path, facecolor="none", edgecolor="#6E716F",
                                 linewidth=.9, zorder=3))

    probability = rf"P(\Delta R_{{30}} > {event})"
    labels = (
        rf"${probability} < 0.50$",
        rf"$0.50 \leq {probability} < 0.70$",
        rf"${probability} \geq 0.70$",
    )
    handles = [Patch(facecolor=color, edgecolor="#444444", linewidth=.9, label=label)
               for color, label in zip_equal(MAP_COLORS, labels)]
    axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.092),
                ncols=3, fontsize=17, frameon=False, borderaxespad=0,
                handlelength=2, handleheight=.65, handletextpad=.65, columnspacing=2.2)
    print(f"{count_column}: {len(grid)} cells, {np.bincount(classes, minlength=3).tolist()} by class")


def apply_plot_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.sans-serif": ["Arial"], "font.size": 17,
        "mathtext.sf": "Arial", "mathtext.tt": "Arial",
        "mathtext.bfit": "Arial:italic:bold", "mathtext.fallback": None,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.cal": "Arial",
        "axes.linewidth": 1.35, "pdf.fonttype": 42,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    intensity, spatial = read_violin_samples()
    grid, basemap = read_map_inputs()

    apply_plot_style()
    width, height = 16.5, 16.25
    figure = plt.figure(figsize=(width, height))
    left, right = 1.48, 16.27
    map_width = right - left
    map_height = map_width * 100 / 360
    split = 8.65
    panels = (
        (left, 11.55, 8.23 - left, 4.26),
        (split, 11.55, right - split, 4.26),
        (left, 6.05, map_width, map_height),
        (left, .78, map_width, map_height),
    )
    axes = [figure.add_axes((x / width, y / height, w / width, h / height)) for x, y, w, h in panels]
    draw_violin_panel(axes[0], intensity, INTENSITY_LABELS, "a", 30)
    draw_violin_panel(axes[1], spatial, SPATIAL_LABELS, "b", 0)
    draw_map_panel(axes[2], grid, basemap, "GT0_COUNT", "0")
    draw_map_panel(axes[3], grid, basemap, "GT50_COUNT", r"50\,\mathrm{km}")
    for letter, (x, y, _, h) in zip_equal("abcd", panels):
        label_x = x - (.29 if letter == "b" else 1.16)
        figure.text(label_x / width, (y + h + .08) / height, letter,
                    fontsize=24, fontweight="bold", va="bottom")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = args.output_dir / f"MAIN_FIG1.{extension}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path.resolve())
    plt.close(figure)


if __name__ == "__main__":
    main()
