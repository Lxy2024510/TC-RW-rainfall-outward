"""Reproduce panels a–d of revised Extended Data Fig. 4 as Fig. R3."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox


HERE = Path(__file__).resolve().parent
FIGURE_4_SCRIPT = Path(relpath(HERE.parent / "Extended Data" / "EXTENDED_DATA_FIG4.py"))
OUTPUT_DIR = Path(relpath(HERE.parents[1] / "Results_revision" / "Point by point response"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    figure_4 = run_path(str(FIGURE_4_SCRIPT))
    compositions = figure_4["rainfall_compositions"]()
    text_size = figure_4["TEXT_SIZE"]
    with plt.rc_context({
        "font.family": "Arial",
        "font.size": text_size,
        "legend.fontsize": text_size,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fallback": None,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
    }):
        figure = plt.figure(figsize=(16.5, 14.7))
        figure_4["draw_rainfall_pies"](figure, compositions)
        width, height = figure.get_size_inches()
        # Keep the two pie rows at their Extended Data Fig. 4 dimensions.
        bounds = Bbox.from_extents(0, 5.75, width, height)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            path = args.output_dir / f"FIG_R3.{extension}"
            figure.savefig(path, bbox_inches=bounds, dpi=300, facecolor="white")
            print(path)
        plt.close(figure)


if __name__ == "__main__":
    main()
