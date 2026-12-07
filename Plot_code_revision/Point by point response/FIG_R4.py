"""Reproduce the horizontal composites from Extended Data Figs. 3b and 5d–e as Fig. R4."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
MOTION_PANELS_SCRIPT = Path(relpath(HERE.parents[1] / "Data" / "Support" / "radial_motion_panels.py"))
OUTPUT_DIR = Path(relpath(HERE.parents[1] / "Results_revision" / "Point by point response"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    motion_panels = run_path(str(MOTION_PANELS_SCRIPT))
    read_map_composites = motion_panels["read_map_composites"]
    products = motion_panels["MAP_PRODUCTS"]
    composites = [read_map_composites(product) for product in products]

    with plt.rc_context(motion_panels["PLOT_STYLE"]):
        figure = plt.figure(figsize=(motion_panels["FIGURE_WIDTH"], motion_panels["MAP_SECTION_HEIGHT"]))
        motion_panels["draw_map_panels"](figure, products, composites, panel_labels="abc")

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"FIG_R4.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path.resolve())
        plt.close(figure)


if __name__ == "__main__":
    main()
