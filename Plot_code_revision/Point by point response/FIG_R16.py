"""Draw both outward-shift maps from the 5-degree grid and coastline data."""

import argparse
import sys
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Data"))
from Support.pdf_export import export_png


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
MAIN_FIG1 = PROJECT_ROOT / "Plot_code_revision" / "Main manuscript" / "MAIN_FIG1.py"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    maps = run_path(str(MAIN_FIG1))
    maps["apply_plot_style"]()
    grid, basemap = maps["read_map_inputs"]()
    width, height = 16.5, 760 / 72
    left, map_width = 1.48, 16.27 - 1.48
    map_height = map_width * 100 / 360
    figure = plt.figure(figsize=(width, height))
    panels = (("a", 6.05, "GT0_COUNT", "0"),
              ("b", .78, "GT50_COUNT", r"50\,\mathrm{km}"))
    for letter, bottom, column, threshold in panels:
        axis = figure.add_axes((left / width, bottom / height, map_width / width, map_height / height))
        maps["draw_map_panel"](axis, grid, basemap, column, threshold)
        figure.text((left - 1.16) / width, (bottom + map_height + .08) / height, letter,
                    fontsize=24, fontweight="bold", va="bottom")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf_file = args.output_dir / "FIG_R16.pdf"
    figure.savefig(pdf_file, dpi=300, facecolor="white")
    plt.close(figure)
    export_png(pdf_file)


if __name__ == "__main__":
    main()
