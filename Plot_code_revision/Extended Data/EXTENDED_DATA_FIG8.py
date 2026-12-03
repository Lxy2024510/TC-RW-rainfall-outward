"""Draw revised Extended Data Fig. 8a–g from the WRF analysis files."""

import argparse
from os.path import relpath
from pathlib import Path

from more_itertools import zip_equal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.font_manager import FontProperties, findfont, get_font
from matplotlib.patches import Patch
from matplotlib.textpath import TextPath
from netCDF4 import Dataset, chartostring
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "WRF_revision"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Extended Data"
FILES = {
    "intensity": "intensity_CTRL_EXP_SST_F00_F30_hourly.csv",
    "profile": "radius_pressure_convergence_radial_vertical_CTRL_EXP_SST_F0_F15_F30.nc",
    "rain": "rain_area_CTRL_EXP_SST_F00_F30_5rings.csv",
    "omega": "omega500_CTRL_EXP_SST_F0baseline_F15_F30_Ft_minus_F0_5rings_hourly.csv",
    "convergence": "convergence500_bottom_CTRL_EXP_SST_F0_F15_F30_Ft_minus_F0_5rings_hourly.csv",
}
CASES = ("CTRL", "EXP")
STRENGTHS = tuple(range(42, 52))
HOURS = tuple(range(31))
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


def load_data(data_dir):
    intensity = read_csv_grid(data_dir / FILES["intensity"], {
        "experiment": CASES, "initial_strength": STRENGTHS, "forecast_hour": HOURS,
    }, ("vmax10_ms", "pmin_hpa"))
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
    changes = (rain_change, -omega.mean(axis=-1), convergence.mean(axis=-1))
    return intensity, read_profiles(data_dir / FILES["profile"]), changes


def draw_intensity(ax, values, ylabel, limits, ticks):
    for case, color, members in zip_equal(CASES, COLORS[:len(CASES)], values):
        for member in members:
            ax.plot(HOURS, member, color=color, alpha=.38, lw=.9, zorder=2)
        ax.plot(HOURS, members.mean(axis=0), color=color, lw=2.8, label=case, zorder=5)
    ax.set(xlim=(0, 30), xticks=np.arange(0, 31, 5), xlabel="Time (h)",
           ylabel=ylabel, ylim=limits, yticks=ticks)
    ax.grid(color="#9E9E9E", linestyle="--", alpha=.55, lw=.85)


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


def draw_figure(data):
    for properties in ({}, {"weight": "bold"}, {"style": "italic"}):
        path = findfont(FontProperties(family="Arial", **properties), fallback_to_default=False)
        if get_font(path).family_name != "Arial":
            raise RuntimeError(f"Expected Arial, but Matplotlib resolved {path}")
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
    box_bottom = .65
    box_pitch = box_height + .65
    top_box_bottom = box_bottom + 2 * box_pitch
    profile_bottom = top_box_bottom + box_height + 1.63
    profile_height = 3.86
    intensity_bottom = profile_bottom + profile_height + 1.33
    intensity_height = 3.02
    height = intensity_bottom + intensity_height + .97
    figure = plt.figure(figsize=(16.5, height), facecolor="white")
    left, right, column_gap = .108, .965, .092
    full_width = right - left
    half_width = (full_width - column_gap) / 2
    right_column = left + half_width + column_gap
    profile_width = half_width - .027
    profile_right_column = left + profile_width + column_gap
    group_center = left + full_width / 2
    box_legend_gap = .14
    rectangles = (
        (left, intensity_bottom, half_width, intensity_height),
        (right_column, intensity_bottom, half_width, intensity_height),
        (left, profile_bottom, profile_width, profile_height),
        (profile_right_column, profile_bottom, profile_width, profile_height),
        (left, top_box_bottom, full_width, box_height),
        (left, box_bottom + box_pitch, full_width, box_height),
        (left, box_bottom, full_width, box_height),
    )
    axes = []
    label_offsets = {"b": .076, "d": .058}
    label_font = FontProperties(family="Arial", weight="bold", size=26)
    for letter, (x, y, w, h) in zip_equal("abcdefg", rectangles):
        axes.append(figure.add_axes((x, y / height, w, h / height)))
        label_y, alignment = y + h + .37, "top"
        if letter in "cd":
            # Align the visible glyph tops despite the ascender in "d".
            glyph_top = TextPath((0, 0), letter, prop=label_font).get_extents().ymax / 72
            label_y, alignment = y + h + .54 - glyph_top, "baseline"
        figure.text(x - label_offsets.get(letter, .071), label_y / height, letter,
                    fontproperties=label_font, ha="left", va=alignment)

    intensity, (pressure, radius, profiles), changes = data
    draw_intensity(axes[0], intensity[..., 0], r"Maximum 10-m wind speed (m s$^{-1}$)",
                   (15, 55), (20, 30, 40, 50))
    draw_intensity(axes[1], intensity[..., 1], "Minimum central pressure (hPa)",
                   (950, 1010), (960, 980, 1000))
    line_handles, line_labels = axes[1].get_legend_handles_labels()
    figure.legend(line_handles, line_labels, loc="lower center",
                  bbox_to_anchor=(group_center, axes[1].get_position().y1 + .42 / height),
                  frameon=False, ncol=2, handlelength=1.6, borderaxespad=0)

    draw_profile(axes[2], pressure, radius, profiles[0])
    image, arrows = draw_profile(axes[3], pressure, radius, profiles[1])
    axes[3].set_ylabel("")
    speed_label = r"10 m s$^{-1}$"
    speed_label_width = TextPath((0, 0), speed_label, size=plt.rcParams["font.size"]).get_extents().xmax / 72
    speed_label_sep = .08
    speed_key_x = 1 - (speed_label_width + speed_label_sep) / (profile_width * figure.get_figwidth())
    axes[3].quiverkey(arrows, speed_key_x, 1 + .25 / profile_height, 10, speed_label,
                      labelpos="E", labelsep=speed_label_sep)
    profile_position = axes[3].get_position()
    cax = figure.add_axes((profile_position.x1 + .012, profile_position.y0 + profile_position.height * .08,
                           .014, profile_position.height * .84))
    colorbar = figure.colorbar(image, cax=cax, orientation="vertical", extend="both",
                              ticks=(-1e-6, 0, 1e-6))
    colorbar.set_ticklabels(("−1", "0", "1"))
    colorbar.set_label(r"Change in convergence ($10^{-6}$ s$^{-1}$)", labelpad=13)

    specs = (
        (r"Change in heavy-rainfall" "\n" r"area (km$^2$)", 1e3, "1e3", (-12, 6), range(-12, 7, 3)),
        ("Change in vertical\n" r"velocity (Pa s$^{-1}$)", .1, "1e−1", (-15, 10), (-15, -10, -5, 0, 5, 10)),
        (r"Change in convergence (s$^{-1}$)", 1e-6, "1e−6", (-30, 20), (-30, -20, -10, 0, 10, 20)),
    )
    # Panels e–g run from convergence to vertical velocity to heavy-rainfall area.
    for ax, samples, spec in zip_equal(axes[4:], reversed(changes), reversed(specs)):
        draw_boxes(ax, samples, *spec)
    handles = [Patch(facecolor=color, edgecolor="#444444", linewidth=.9, label=label)
               for label, color in zip_equal((*CASES, "EXP−CTRL"), COLORS)]
    axes[4].legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1 + box_legend_gap / box_height),
                   frameon=False, ncol=3, handlelength=2, handleheight=.65,
                   handletextpad=.65, columnspacing=2.2, borderaxespad=0)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    figure = draw_figure(load_data(args.data_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = args.output_dir / f"EXTENDED_DATA_FIG8.{extension}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
