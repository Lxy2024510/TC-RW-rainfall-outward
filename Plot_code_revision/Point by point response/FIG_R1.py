"""Reproduce revised Extended Data Fig. 2b as a standalone Fig. R1."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
FIGURE_2_SCRIPT = Path(relpath(HERE.parent / "Extended Data" / "EXTENDED_DATA_FIG2.py"))
OUTPUT_DIR = Path(relpath(HERE.parents[1] / "Results_revision" / "Point by point response"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    figure_2 = run_path(str(FIGURE_2_SCRIPT))
    panels = figure_2["load_panels"]()
    _, panel_b = panels
    scale = figure_2["panel_scale"](panels)

    with plt.rc_context(figure_2["PLOT_STYLE"]):
        figure, axis = plt.subplots(figsize=(7.2, 5.5))
        figure.subplots_adjust(left=.195, right=.981, bottom=.175, top=.883)
        figure_2["draw_panel"](axis, *panel_b, *scale, standalone=True)
        axis.set_ylabel(figure_2["Y_LABEL"], fontsize=17, labelpad=11)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"FIG_R1.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path.resolve())
        plt.close(figure)


if __name__ == "__main__":
    main()
