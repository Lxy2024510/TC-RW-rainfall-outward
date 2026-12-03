"""Draw the main population-exposure figure."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont, get_font
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
EXPOSURE_SCRIPT = PROJECT_ROOT / "Data" / "Support" / "exposure_panels.py"
STYLE_SCRIPT = PROJECT_ROOT / "Plot_code_revision" / "Extended Data" / "EXTENDED_DATA_FIG9.py"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Main manuscript"
REFERENCE_WIDTH = 1216
AXIS_LEFTS = (85.5, 461.5, 837.5)
REFERENCE_AXIS_WIDTH = 278
REFERENCE_AXIS_HEIGHT = 362


def regional_samples(reference):
    events = reference["LABELS"]
    records = pd.concat([reference["load_tc_level_data"](group) for group in events], ignore_index=True)
    samples = {}
    for settings in reference["PANELS"].values():
        basin = settings["basin"]
        if basin is None:
            # Combine basin segments of the same TC before computing the global values.
            frame = records.groupby(["GROUP", "SID"], as_index=False)[
                ["WINDOW_COUNT", "NEW_EXPOSURE_POP_VALUE"]
            ].sum()
            frame["NEW_EXPOSURE_MILLION"] = frame["NEW_EXPOSURE_POP_VALUE"] / 1e6
        else:
            frame = records.loc[records["BASIN"].eq(basin)]
        samples[settings["region_label"]] = frame
    return samples


def annotate_exposure_counts(axis, region, position, row):
    # Format the numbers outside math text so a thousands comma has no added space.
    label = f"$N$ = {int(row.WINDOW_COUNT):,}\n" + rf"$N_{{\mathrm{{TC}}}}$ = {int(row.TC_COUNT):,}"
    if region == "WP" and position == 0:
        axis.annotate(label, (position, row.CI_UPPER), xytext=(43, 1),
                      textcoords="offset points", ha="center", va="center", linespacing=1)
    else:
        # The two taller non-WP annotations would otherwise cross the 2-million gridline.
        anchor = 2 if position == 0 else row.CI_UPPER
        axis.annotate(label, (position, anchor), xytext=(0, 4),
                      textcoords="offset points", ha="center", va="bottom", linespacing=1)


def draw_figure(samples, reference, style):
    groups, colors = reference["LABELS"], reference["BAR_COLORS"]
    scale = 13.2 / REFERENCE_WIDTH
    figure_width = (AXIS_LEFTS[-1] + REFERENCE_AXIS_WIDTH + 20.5) * scale
    width = REFERENCE_AXIS_WIDTH * scale
    panel_height = REFERENCE_AXIS_HEIGHT * scale
    exposure_bottom = .72
    figure_height = exposure_bottom + panel_height + .46
    figure = plt.figure(figsize=(figure_width, figure_height))
    axes = []
    positions = np.arange(len(groups))
    for column, (region, sample) in enumerate(samples.items()):
        left = AXIS_LEFTS[column] * scale
        exposure_axis = figure.add_axes((left / figure_width, exposure_bottom / figure_height,
                                         width / figure_width, panel_height / figure_height),
                                        sharey=axes[0] if axes else None)
        exposure_axis.tick_params(labelleft=not axes)
        axes.append(exposure_axis)
        summary = reference["calculate_summary"](sample).set_index("GROUP").loc[groups]
        exposure = summary.rename(columns={"MEAN_MILLION": "MEAN", "CI_LOWER_MILLION": "CI_LOWER",
                                           "CI_UPPER_MILLION": "CI_UPPER"})
        for index, (_, row) in enumerate(exposure.iterrows()):
            style["draw_bars"](exposure_axis, [index], row.to_frame().T,
                               reference["BAR_WIDTH"], colors[index])
            annotate_exposure_counts(exposure_axis, region, index, row)
        exposure_axis.set_title(region, pad=9)
        style["style_axis"](exposure_axis, 4.2, 1)
        exposure_axis.set_xticks(positions, labels=[f"Near-coast {group}" for group in groups])
        exposure_axis.set(xlim=(-.5, 1.5))
        exposure_axis.annotate("abc"[column], (0, 1), xycoords="axes fraction", xytext=(-23, 10),
                               textcoords="offset points", fontsize=21, fontweight="bold", va="baseline")
    axes[0].set_ylabel("New population exposure (million)")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exposure-script", type=Path, default=EXPOSURE_SCRIPT)
    parser.add_argument("--style-script", type=Path, default=STYLE_SCRIPT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    for settings in ({}, {"style": "italic"}, {"weight": "bold"}):
        font = findfont(FontProperties(family="Arial", **settings), fallback_to_default=False)
        if get_font(font).family_name != "Arial":
            raise RuntimeError(f"Expected Arial, but Matplotlib resolved {font}.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        reference = run_path(str(args.exposure_script))
        style = run_path(str(args.style_script))
        plt.rcParams.update({"font.family": "Arial", "font.size": 15.5, "axes.linewidth": 1.15,
                             "mathtext.cal": "Arial", "mathtext.sf": "Arial",
                             "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
                             "mathtext.fallback": None,
                             "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                             "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
        figure = draw_figure(regional_samples(reference), reference, style)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"MAIN_FIG3.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path.resolve())
        plt.close(figure)


if __name__ == "__main__":
    main()
