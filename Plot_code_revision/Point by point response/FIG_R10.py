"""Draw the distributions of valid-window counts per tropical cyclone for Fig. R10."""

import argparse
import sys
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Data"))
from Support.pdf_export import export_png


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
MAIN_FIG3 = PROJECT_ROOT / "Plot_code_revision" / "Main manuscript" / "MAIN_FIG3.py"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"
WIDTH, HEIGHT = 877, 354
COLORS = ("#56A1B8", "#D5A0B6")


def write_figure(output_dir):
    main = run_path(str(MAIN_FIG3))
    reference = run_path(str(main["EXPOSURE_SCRIPT"]))
    samples = main["regional_samples"](reference)
    plt.rcParams.update({"font.family": "Arial", "font.size": 15.5,
                         "axes.linewidth": 1.15, "pdf.fonttype": 42})
    figure = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    for index, ((region, sample), left) in enumerate(zip(samples.items(), (61, 355, 649))):
        axis = figure.add_axes((left / WIDTH, 35 / HEIGHT, 217 / WIDTH, 283 / HEIGHT))
        boxes = []
        for group in ("RW", "RI"):
            counts = sample.loc[sample["GROUP"].eq(group), "WINDOW_COUNT"].to_numpy()
            p5, q1, med, q3, p95 = np.percentile(counts, (5, 25, 50, 75, 95))
            boxes.append(dict(whislo=p5, q1=q1, med=med, q3=q3, whishi=p95, fliers=[]))
            print(f"{region} {group}: {len(counts)} TCs, {counts.sum()} windows, "
                  f"mean={np.mean(counts):.2f}, median={med:g}, P5={p5:g}, P95={p95:g}")
        artists = axis.bxp(boxes, positions=(0, 1), widths=.34, capwidths=.11,
                           patch_artist=True, showfliers=False, manage_ticks=False,
                           boxprops={"lw": 1.5}, whiskerprops={"lw": 1.5}, capprops={"lw": 1.5},
                           medianprops={"lw": 1.8, "color": "black"})
        for box, color in zip(artists["boxes"], COLORS):
            box.set_facecolor(color)
        axis.set(xlim=(-.5, 1.5), ylim=(0, 15))
        axis.set_xticks([0, 1], ["Near-coast RW", "Near-coast RI"])
        axis.set_yticks(range(0, 16, 3))
        axis.tick_params(direction="out", length=4.5, width=1.05, labelleft=index == 0)
        axis.set_axisbelow(True)
        axis.grid(axis="y", linestyle="--", color="#AAAAAA", alpha=.62, linewidth=.65)
        axis.set_title(region, pad=7)
        axis.annotate("abc"[index], (0, 1), xycoords="axes fraction", xytext=(-23, 10),
                      textcoords="offset points", fontsize=20, fontweight="bold", va="baseline")
        if index == 0:
            axis.set_ylabel("Number of valid windows per TC")

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_file = output_dir / "FIG_R10.pdf"
    figure.savefig(pdf_file, dpi=300, facecolor="white")
    plt.close(figure)
    export_png(pdf_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    write_figure(args.output_dir)


if __name__ == "__main__":
    main()
