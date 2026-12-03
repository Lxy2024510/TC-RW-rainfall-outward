"""Draw both near-coast rapid-weakening trends for Extended Data Fig. 10."""

import argparse
import sys
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Data"))
from Support.Extended_data_fig10 import EXTENDED_DATA_FIG10A, EXTENDED_DATA_FIG10B


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Extended Data"
ASSEMBLY = PROJECT_ROOT / "Data" / "Support" / "vector_assembly.py"
WIDTH, HEIGHT = 490.56, 162.24
FRAMES = ((42.24, 20.64, 134.88), (286.08, 20.64, 134.88))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    _, sample_counts = EXTENDED_DATA_FIG10A.read_and_count()
    windows, _ = EXTENDED_DATA_FIG10B.annual_rw_window_counts()
    storms, _ = EXTENDED_DATA_FIG10B.annual_nearshore_tc_counts()
    window_ratios = EXTENDED_DATA_FIG10B.combine_annual_counts(windows, storms)
    tools = run_path(str(ASSEMBLY))

    frame = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    for letter, left in (("a", 7.2), ("b", 251.5)):
        frame.text(left / WIDTH, 1 - 5.8 / HEIGHT, letter, fontfamily="Arial",
                   fontsize=12, fontweight="bold", ha="left", va="top")
    writer = PdfWriter()
    page = writer.add_page(tools["as_pdf_page"](frame))
    plt.close(frame)

    for build, counts, bounds in ((EXTENDED_DATA_FIG10A.build_panel, sample_counts, FRAMES[0]),
                                  (EXTENDED_DATA_FIG10B.build_panel, window_ratios, FRAMES[1])):
        figure = build(counts)
        tools["place_plot"](page, figure, bounds)
        plt.close(figure)

    tools["write_figure"](writer, args.output_dir, "EXTENDED_DATA_FIG10")


if __name__ == "__main__":
    main()
