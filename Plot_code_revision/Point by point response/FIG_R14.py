"""Draw Fig. R14 directly from the doubled-size WRF EXP rainfall data."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
REFERENCE_SCRIPT = PROJECT_ROOT / "Data" / "Support" / "WRF" / "plot_2times_EXP_results.py"
DATA_DIR = PROJECT_ROOT / "Data" / "WRF_revision"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--reference-script", type=Path, default=REFERENCE_SCRIPT)
    args = parser.parse_args()

    reference = run_path(str(args.reference_script))
    reference["setup_strict_arial"]()
    samples = reference["read_samples"]("rain", "3", args.data_dir)
    figure = reference["build_panel"](samples, "rain", "3", reference["Y_AXIS"]["rain", "3"])
    width, height = figure.get_size_inches()
    figure.canvas.draw()
    artwork = figure.get_tightbbox(figure.canvas.get_renderer())
    left = max(0, artwork.x0 - (width - artwork.x1))
    bounds = Bbox.from_extents(left, 0, width, height)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(args.output_dir / f"FIG_R14.{extension}", dpi=300,
                       facecolor="white", bbox_inches=bounds, pad_inches=0)
    plt.close(figure)


if __name__ == "__main__":
    main()
