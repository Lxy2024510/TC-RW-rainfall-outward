"""Draw the complete revised Extended Data Fig. 2 from local project data."""

import argparse
from os.path import relpath
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
SAMPLES_CSV = PROJECT_ROOT / "Data" / "Figure_data" / "Revision" / "Extended_data" / "EX_FIG2_SAMPLES.csv"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Extended Data"
VIOLIN_WIDTH_INCHES = .42
Y_LABEL = "Change in radial distance of\nTC heavy rainfall (km)"
PLOT_STYLE = {
    "font.family": "Arial", "font.sans-serif": ["Arial"], "font.size": 15,
    "mathtext.cal": "Arial", "mathtext.sf": "Arial",
    "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
    "mathtext.fallback": None,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
}


def load_panels():
    samples = pd.read_csv(SAMPLES_CSV, float_precision="round_trip").groupby("PANEL")
    layouts = (
        ("a", (.1, .3, .5, .7, .9), ""),
        ("b", (.095, .28, .465, .65, .865), r"Rainfall rate threshold (mm $3\,\mathrm{h}^{-1}$)"),
    )
    panels = []
    for letter, positions, xlabel in layouts:
        groups = samples.get_group(letter).groupby("GROUP_ORDER", sort=True)
        labels = groups["GROUP_LABEL"].first().tolist()
        values = [group.to_numpy() for _, group in groups["DELTA_R30_KM"]]
        if len(values) != len(positions) or not all(np.isfinite(group).all() for group in values):
            raise ValueError(f"Incomplete or invalid window data for panel {letter}.")
        panels.append((letter, labels, values, positions, xlabel))
    return panels


def draw_panel(ax, letter, labels, groups, positions, xlabel, y_limits, ticks, annotation_y,
               *, standalone=False):
    density = []
    for position, values in zip(positions, groups):
        low, high = np.percentile(values, [5, 95])
        central = values[(values >= low) & (values <= high)]
        density.append(pd.DataFrame({"position": position, "change_km": central}))

    slot_width = min(np.diff(positions))
    panel_width_inches = ax.get_position().width * ax.figure.get_figwidth()
    violin_width = VIOLIN_WIDTH_INCHES / panel_width_inches
    box_width = violin_width * .04 / .24
    sns.violinplot(
        data=pd.concat(density, ignore_index=True), x="position", y="change_km",
        native_scale=True, color="#56A1BB", cut=0, inner=None, density_norm="width",
        width=violin_width / slot_width, linewidth=1.5, ax=ax,
    )
    ax.boxplot(
        groups, positions=positions, widths=box_width, patch_artist=True,
        showfliers=False, showcaps=False, whis=0, manage_ticks=False,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.4, "zorder": 4},
        medianprops={"color": "black", "linewidth": 1.5, "zorder": 5},
        whiskerprops={"linewidth": 0},
    )
    for position, values in zip(positions, groups):
        count = f"{len(values):,}".replace(",", "{,}")
        percent = 100 * (values > 0).mean()
        label = rf"$N = {count}$" + "\n" + rf"$P = {percent:.1f}\%$"
        ax.text(position, annotation_y, label, ha="center", va="center", fontsize=14, linespacing=1.20)
        print(f"{letter}  {len(values):,}  {percent:.1f}%")

    ax.set(xlim=(0, 1), ylim=y_limits, yticks=ticks, xlabel=xlabel, ylabel="")
    ax.set_xticks(positions, labels)
    ax.xaxis.labelpad = 8
    ax.tick_params(direction="out", length=5, width=1.2, top=False, right=False)
    ax.tick_params(axis="y", labelleft=standalone or letter == "a")
    ax.tick_params(axis="x", pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", color="#AAAAAA", alpha=.62, linewidth=.65)
    annotation_tick = min(ticks, key=lambda tick: abs(tick - annotation_y))
    for tick, gridline in zip(ticks, ax.get_ygridlines()):
        if np.isclose(tick, annotation_tick):
            gridline.set_visible(False)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.1, zorder=1)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    if not standalone:
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                    xytext=(-59 if letter == "a" else -21, 7), textcoords="offset points",
                    va="center", ha="center", fontsize=22, fontweight="bold")


def panel_scale(panels):
    y_lower, annotation_y = -258.63901861425154, -219.10748512547843
    highest_density = max(np.percentile(values, 95) for _, _, groups, _, _ in panels for values in groups)
    y_tick_interval = 100
    y_upper = max(300, np.ceil(highest_density / y_tick_interval) * y_tick_interval)
    ticks = np.arange(np.ceil(y_lower / y_tick_interval) * y_tick_interval,
                      y_upper + y_tick_interval / 2, y_tick_interval)
    return (y_lower, y_upper), ticks, annotation_y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    panels = load_panels()
    scale = panel_scale(panels)

    plt.rcParams.update(PLOT_STYLE)
    figure, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), sharey=True)
    figure.subplots_adjust(left=.10, right=.985, bottom=.175, top=.883, wspace=.16)
    for ax, panel in zip(axes, panels):
        draw_panel(ax, *panel, *scale)
    axes[0].set_ylabel(Y_LABEL, fontsize=17, labelpad=11)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        output = args.output_dir / f"EXTENDED_DATA_FIG2.{extension}"
        figure.savefig(output, dpi=300, facecolor="white")
        print(output.resolve())
    plt.close(figure)


if __name__ == "__main__":
    main()
