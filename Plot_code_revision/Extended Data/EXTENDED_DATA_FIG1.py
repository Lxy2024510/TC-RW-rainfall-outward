"""Draw Extended Data Fig. 1 from the project-local window sample CSV."""

import argparse
from os.path import relpath
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
SAMPLES_CSV = PROJECT_ROOT / "Data" / "Figure_data" / "Revision" / "Extended_data" / "EX_FIG1_SAMPLES.csv"
INTENSITY_Y = (-394.09199753761925, 300, range(-300, 301, 100), -351.3405571239532)
OVERLAP_Y = (-258.63901861425154, 300, range(-200, 301, 100), -219.10748512547843)


def draw_panel(ax, full, y_layout, letter, *, rotate_labels=False, show_y_labels=True):
    groups = full.groupby("GROUP_ORDER", sort=True)
    labels = groups["GROUP_LABEL"].first().tolist()
    trimmed = full.loc[full["IN_VIOLIN"]]
    lower, upper, ticks, annotation_y = y_layout
    violin_width, box_width = (.18, .18 / 6) if letter == "c" else (.42, .07)
    sns.violinplot(
        data=trimmed, x="GROUP_LABEL", y="DELTA_R30_KM",
        order=labels, color="#56A1BB", inner=None, cut=0,
        width=violin_width, density_norm="width", linewidth=1.35, ax=ax,
    )
    sns.boxplot(
        data=full, x="GROUP_LABEL", y="DELTA_R30_KM",
        order=labels, width=box_width, whis=0,
        showfliers=False, showcaps=False,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.25, "zorder": 4},
        medianprops={"color": "black", "linewidth": 1.45, "zorder": 5},
        whiskerprops={"linewidth": 0}, ax=ax,
    )
    for position, (_, values) in enumerate(groups["DELTA_R30_KM"]):
        count = len(values)
        rate = 100 * values.gt(0).mean()
        # Compact spacing keeps both lines legible in the seven-group panels.
        ax.annotate(
            f"$N$={count:,}\n$P$={rate:.1f}%", xy=(position, annotation_y),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="center", fontsize=15.5, linespacing=1.12,
        )

    ax.set(xlabel="", ylabel="", ylim=(lower, upper), yticks=ticks)
    ax.tick_params(direction="out", length=4.5, width=1.1, top=False, right=False)
    ax.tick_params(axis="x", pad=6, labelrotation=30 if rotate_labels else 0)
    ax.tick_params(axis="y", labelleft=show_y_labels)
    if show_y_labels:
        ax.set_ylabel("Change in radial distance of\nTC heavy rainfall (km)", fontsize=20, labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", color="#AAAAAA", alpha=.62, linewidth=.65)
    annotation_tick = min(ticks, key=lambda tick: abs(tick - annotation_y))
    for tick, gridline in zip(ticks, ax.get_ygridlines()):
        if tick == annotation_tick:
            gridline.set_visible(False)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.1, zorder=1)
    for spine in ax.spines.values():
        spine.set_linewidth(1.35)
    ax.annotate(
        letter, xy=(0, 1), xycoords="axes fraction",
        xytext=(-58 if show_y_labels else -21, 7), textcoords="offset points",
        ha="center", va="center", fontsize=26, fontweight="bold",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "Results_revision" / "Extended Data")
    args = parser.parse_args()

    panels = pd.read_csv(SAMPLES_CSV,
                         dtype={"IN_VIOLIN": bool}, float_precision="round_trip").groupby("PANEL")

    plt.rcParams.update({
        "font.family": "Arial", "font.sans-serif": ["Arial"], "font.size": 18,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fallback": None,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
    })
    figure = plt.figure(figsize=(16.5, 9.65))
    # Word arranges a and b on the top row and centers c below them.
    panel_width = .413
    left_edge, right_edge = .087, .570
    centered_edge = (left_edge + right_edge) / 2
    ax_a = figure.add_axes((left_edge, .578, panel_width, .370))
    ax_b = figure.add_axes((right_edge, .578, panel_width, .370), sharey=ax_a)
    ax_c = figure.add_axes((centered_edge, .078, panel_width, .370))
    draw_panel(ax_a, panels.get_group("a"), INTENSITY_Y, "a", rotate_labels=True)
    draw_panel(ax_b, panels.get_group("b"), INTENSITY_Y, "b", rotate_labels=True, show_y_labels=False)
    draw_panel(ax_c, panels.get_group("c"), OVERLAP_Y, "c")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        output = args.output_dir / f"EXTENDED_DATA_FIG1.{extension}"
        figure.savefig(output, dpi=300, facecolor="white")
        print(output.resolve())
    plt.close(figure)


if __name__ == "__main__":
    main()
