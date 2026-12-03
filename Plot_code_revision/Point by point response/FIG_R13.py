"""Plot CTRL, EXP and EXP-minus-CTRL profiles above the Fig. R13 boxplots."""

import argparse
from os.path import relpath
from pathlib import Path

from more_itertools import zip_equal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from matplotlib.textpath import TextPath
from netCDF4 import Dataset, chartostring
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "WRF_revision"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"
FILES = {
    "profile": "radius_pressure_convergence_radial_vertical_CTRL_EXP_SST_F0_F15_F30.nc",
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

CONVERGENCE_CMAP = LinearSegmentedColormap.from_list(
    "convergence", ("#56A1B8", "#6FBFD7", "#A3DCEC", "#FFFFFF", "#FBC8DB", "#ECAFC6", "#DEAEC3")
)
TRANSPARENT_WHITE = ListedColormap(((1, 1, 1, 0), (1, 1, 1, 1)))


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


def read_profiles(path):
    """Read the precomputed F15–F30 minus F0 composites."""
    # Open the bytes so Windows NetCDF builds can read projects under Unicode paths.
    with Dataset(path.name, memory=path.read_bytes()) as dataset:
        names = dataset.variables["experiment_name"][:]
        if names.ndim == 2:
            names = chartostring(names)
        names = [name.decode().strip() if isinstance(name, bytes) else str(name).strip() for name in names]
        if len(set(names)) != len(names) or not set(CASES).issubset(names):
            raise ValueError(f"Unexpected experiment names in {path.name}: {names}")
        pressure = np.asarray(dataset.variables["pressure_level_hPa"][:], dtype=float)
        radius = np.asarray(dataset.variables["ring_mid_km"][:], dtype=float)
        fields = []
        for name in ("convergence", "radial_velocity", "vertical_velocity"):
            variable = dataset.variables[f"composite_mean_change_{name}"]
            if variable.shape != (len(names), len(pressure), len(radius)):
                raise ValueError(f"Unexpected dimensions for {name} in {path.name}")
            fields.append(tuple(np.ma.asarray(variable[names.index(case)], dtype=float).filled(np.nan)
                                for case in CASES))
    return pressure, radius, tuple(zip_equal(*fields))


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


def draw_profile(ax, pressure, radius, fields):
    convergence, radial_wind, vertical_wind = fields
    dr, dp = np.median(np.diff(radius)), np.median(np.diff(pressure))
    extent = (radius[0] - dr / 2, radius[-1] + dr / 2,
              pressure[-1] + dp / 2, pressure[0] - dp / 2)
    invalid = ~np.isfinite(convergence)
    if invalid.all():
        raise ValueError("A pressure section contains no valid convergence values.")
    if invalid.any():
        nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
        background = convergence[tuple(nearest)]
    else:
        background = convergence
    image = ax.imshow(background, origin="upper", extent=extent, aspect="auto",
                      cmap=CONVERGENCE_CMAP, vmin=-1e-6, vmax=1e-6, interpolation="bilinear")
    ax.imshow(invalid, origin="upper", extent=extent, aspect="auto", cmap=TRANSPARENT_WHITE,
              vmin=0, vmax=1, interpolation="nearest")

    columns = np.flatnonzero(radius >= 5)[::2]
    ring = radius[columns]
    # Keep the original region-dependent rescaling of the vertical arrow component.
    factors = np.select((ring < 100, ring < 200), (10, 100), default=1000)
    radial = radial_wind[::2, columns]
    vertical = -vertical_wind[::2, columns] * factors
    masked = (~np.isfinite(radial) | ~np.isfinite(vertical)
              | np.isclose(ring, 100) | np.isclose(ring, 200))
    arrows = ax.quiver(ring, pressure[::2], np.ma.masked_where(masked, radial),
                       np.ma.masked_where(masked, vertical), angles="xy", scale_units="xy",
                       scale=.28, units="width", width=.004, pivot="mid", color="black",
                       headwidth=4.5, headlength=5.5, headaxislength=5, zorder=10)
    for boundary in (100, 200):
        ax.axvline(boundary, color="white", lw=1.5, linestyle="--", zorder=20)
    ax.set(xlim=(0, 500), xticks=np.arange(0, 501, 100), xlabel="Radial distance from TC center (km)",
           ylim=(1000, 200), yticks=np.arange(200, 1000, 200), ylabel="Vertical pressure (hPa)")
    return image, arrows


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


def draw_figure(profiles, changes):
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
    profile_bottom = top_box_bottom + box_height + 1.42
    left, right = .108, .965
    figure_width = 16.5
    column_gap = .035
    profile_width = (right - left - 2 * column_gap) / 3
    profile_height = profile_width * figure_width / 1.2
    profile_top = profile_bottom + profile_height
    colorbar_offset, colorbar_height = .76, .24
    height = profile_top + 1.55
    figure = plt.figure(figsize=(figure_width, height), facecolor="white")

    pressure, radius, (ctrl_fields, exp_fields) = profiles
    difference_fields = tuple(exp - ctrl for ctrl, exp in zip_equal(ctrl_fields, exp_fields))
    profile_fields = (ctrl_fields, exp_fields, difference_fields)
    for index, (letter, fields) in enumerate(zip_equal("abc", profile_fields)):
        x = left + index * (profile_width + column_gap)
        profile_axis = figure.add_axes((x, profile_bottom / height, profile_width, profile_height / height))
        image, arrows = draw_profile(profile_axis, pressure, radius, fields)
        profile_axis.set_xlabel("")
        if index:
            profile_axis.set_ylabel("")
            profile_axis.tick_params(axis="y", labelleft=False)
        glyph_height = TextPath((0, 0), letter, size=26, prop={"family": "Arial", "weight": "bold"}).get_extents().ymax / 72
        figure.text(x - (.071 if index == 0 else .013),
                    (profile_top + .34 - glyph_height) / height,
                    letter, fontsize=26, fontweight="bold")
    figure.text((left + right) / 2, (profile_bottom - .46) / height,
                "Radial distance from TC center (km)", ha="center", va="top")

    speed_label = r"10 m s$^{-1}$"
    speed_label_sep = .08
    speed_key_x = 1 - (TextPath((0, 0), speed_label, size=plt.rcParams["font.size"]).get_extents().xmax / 72
                       + speed_label_sep) / (profile_width * figure_width)
    speed_key_y = 1 + .22 / profile_height
    profile_axis.quiverkey(arrows, speed_key_x, speed_key_y, 10, speed_label,
                           labelpos="E", labelsep=speed_label_sep)

    colorbar_width = (right - left) / 2
    colorbar_left = (left + right - colorbar_width) / 2
    cax = figure.add_axes((colorbar_left, (profile_top + colorbar_offset) / height,
                           colorbar_width, colorbar_height / height))
    colorbar = figure.colorbar(image, cax=cax, orientation="horizontal", extend="both",
                              ticks=(-1e-6, 0, 1e-6))
    colorbar.set_ticklabels(("−1", "0", "1"))
    colorbar.set_label(r"Change in convergence ($10^{-6}$ s$^{-1}$)", labelpad=11)
    cax.xaxis.set_label_position("top")

    specs = (
        (r"Change in convergence (s$^{-1}$)", 1e-6, "1e−6", (-30, 20), (-30, -20, -10, 0, 10, 20)),
        ("Change in vertical\n" r"velocity (Pa s$^{-1}$)", .1, "1e−1", (-15, 10), (-15, -10, -5, 0, 5, 10)),
        ("Change in heavy-rainfall\n" r"area (km$^2$)", 1e3, "1e3", (-12, 6), range(-12, 7, 3)),
    )
    axes = []
    for index, (letter, values, spec) in enumerate(zip_equal("def", changes, specs)):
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
    figure = draw_figure(read_profiles(args.data_dir / FILES["profile"]), load_changes(args.data_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = args.output_dir / f"FIG_R13.{extension}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
