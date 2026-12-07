"""Plot paired mass-flux changes and the radial–pressure sections in Fig. R5."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

from more_itertools import zip_equal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.textpath import TextPath
from netCDF4 import Dataset, chartostring
import numpy as np
from scipy.ndimage import distance_transform_edt


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "WRF_revision"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"
PROFILE_FILE = "radius_pressure_convergence_radial_vertical_CTRL_EXP_SST_F0_F15_F30.nc"
MASS_FLUX_SOURCE = PROJECT_ROOT / "Data" / "Support" / "WRF" / "FIG2d_EFIG7efg.py"
CASES = ("CTRL", "EXP")

CONVERGENCE_CMAP = LinearSegmentedColormap.from_list(
    "convergence", ("#56A1B8", "#6FBFD7", "#A3DCEC", "#FFFFFF", "#FBC8DB", "#ECAFC6", "#DEAEC3")
)
TRANSPARENT_WHITE = ListedColormap(((1, 1, 1, 0), (1, 1, 1, 1)))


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


def draw_mass_flux(axis, paired, source):
    differences = paired.loc[paired.series.eq("EXP-CTRL")]
    stats = [source["box_stats_10"](differences.loc[differences.region.eq(region), "value"])[0]
             for region in source["RADIAL_REGIONS"]]
    color = source["COLORS"]["EXP-CTRL"]
    centers = source["RADIAL_CENTERS"]
    box_width = source["RADIAL_BOX_WIDTH"]
    axis.bxp(stats, positions=centers, widths=box_width,
             capwidths=box_width * source["CAP_WIDTH_RATIO"], patch_artist=True,
             showfliers=False, manage_ticks=False,
             boxprops={"facecolor": color, "edgecolor": "black", "linewidth": source["BOX_LINEWIDTH"]},
             whiskerprops={"linewidth": source["WHISKER_LINEWIDTH"]},
             capprops={"linewidth": source["CAP_LINEWIDTH"]},
             medianprops={"color": "black", "linewidth": source["MEDIAN_LINEWIDTH"]})

    metric = source["METRICS_CFG"]["radial"]
    limits = source["Y_AXIS"]["radial"]
    ticks = source["axis_ticks"](**limits)
    axis.set(xlim=source["RADIAL_XLIM"], ylim=(limits["ymin"], limits["ymax"]), ylabel=metric["ylabel"])
    axis.set_xticks(centers, source["RADIAL_XLABELS"])
    axis.set_yticks(ticks, [source["format_tick"](tick, metric["scale"]) for tick in ticks])
    axis.text(0, 1.015, metric["exponent"], transform=axis.transAxes, ha="left", va="bottom")
    axis.axhline(0, color="black", linestyle="--", linewidth=source["ZERO_LINEWIDTH"], zorder=1)
    axis.grid(axis="y", linestyle="--", color=source["GRID_COLOR"], alpha=source["GRID_ALPHA"],
              linewidth=source["GRID_LINEWIDTH"])


def draw_figure(profiles, mass_flux, source):
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 18, "axes.linewidth": 1.2,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.fallback": None, "pdf.fonttype": 42,
        "axes.axisbelow": True, "xtick.major.size": 5, "ytick.major.size": 5,
        "xtick.major.width": 1.1, "ytick.major.width": 1.1,
    })

    profile_bottom = 1.03
    left, right = .108, .965
    figure_width = 16.5
    column_gap = .035
    profile_width = (right - left - 2 * column_gap) / 3
    profile_height = profile_width * figure_width / 1.2
    profile_top = profile_bottom + profile_height
    colorbar_offset, colorbar_height = .76, .24
    mass_flux_bottom = profile_top + 2.32
    mass_flux_height = 3.15
    mass_flux_width = .43
    mass_flux_left = (left + right - mass_flux_width) / 2
    height = mass_flux_bottom + mass_flux_height + .78
    figure = plt.figure(figsize=(figure_width, height), facecolor="white")

    mass_flux_axis = figure.add_axes((mass_flux_left, mass_flux_bottom / height,
                                     mass_flux_width, mass_flux_height / height))
    draw_mass_flux(mass_flux_axis, mass_flux, source)
    figure.text(mass_flux_left - .071, (mass_flux_bottom + mass_flux_height + .34) / height,
                "a", fontsize=26, fontweight="bold", ha="left", va="top")

    pressure, radius, (ctrl_fields, exp_fields) = profiles
    difference_fields = tuple(exp - ctrl for ctrl, exp in zip_equal(ctrl_fields, exp_fields))
    profile_fields = (ctrl_fields, exp_fields, difference_fields)
    for index, (letter, fields) in enumerate(zip_equal("bcd", profile_fields)):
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

    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    source = run_path(str(MASS_FLUX_SOURCE))
    figure = draw_figure(read_profiles(args.data_dir / PROFILE_FILE), source["load_radial"](args.data_dir), source)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = args.output_dir / f"FIG_R5.{extension}"
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
