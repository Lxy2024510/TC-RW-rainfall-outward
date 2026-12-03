"""Draw Main Fig. 2 from CSV and NetCDF data, with the panel f schematic."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter, Transformation


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
SCHEMATIC = PROJECT_ROOT / "Data" / "Figure_data" / "Revision" / "Schematic_figure" / "MAIN_FIG2F.pdf"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Main"
ASSEMBLY = PROJECT_ROOT / "Plot_code_revision" / "Support" / "vector_assembly.py"
WIDTH, HEIGHT = 948, 1077

# Target axes left, top and bottom, measured in PDF points from the top left.
FRAMES = {"A": (77, 42, 324.5), "B": (401, 42, 324.5), "C": (725, 42, 324.5),
          "D": (77, 397, 676.5), "E": (527, 396, 676)}
LABEL_POSITIONS = {"a": (15, 13), "b": (326, 13), "c": (659, 13),
                   "d": (15, 370), "e": (461, 370), "f": (17, 756)}


def panel_input(source, letter):
    if letter == "A":
        return (source["SPATIAL_TYPE"],)
    if letter == "B":
        return (source["read_and_validate"](),)
    if letter == "C":
        return (source["read_and_validate_table"](),)
    return ()


def add_schematic(page, path):
    schematic = PdfReader(path).pages[0]
    if schematic.rotation:
        schematic.transfer_rotation_to_content()
    bounds = schematic.cropbox
    scale = 945 / float(bounds.width)
    bottom = HEIGHT - 747 - float(bounds.height) * scale
    transform = (Transformation().translate(-float(bounds.left), -float(bounds.bottom))
                 .scale(scale).translate(3, bottom))
    page.merge_transformed_page(schematic, transform, over=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schematic", type=Path, default=SCHEMATIC)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    tools = run_path(str(ASSEMBLY))
    frame = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    for letter, (left, top) in LABEL_POSITIONS.items():
        frame.text(left / WIDTH, 1 - top / HEIGHT, letter, fontfamily="Arial",
                   fontsize=23, fontweight="bold", ha="left", va="top")
    writer = PdfWriter()
    page = writer.add_page(tools["as_pdf_page"](frame))
    plt.close(frame)

    for letter, bounds in FRAMES.items():
        with plt.rc_context():
            script = Path(relpath(Path(__file__).resolve().with_name(f"MAIN_FIG2{letter}.py")))
            source = run_path(str(script))
            figure = source["build_panel"](*panel_input(source, letter))
            tools["place_plot"](page, figure, bounds)
            plt.close(figure)

    add_schematic(page, args.schematic)
    tools["write_figure"](writer, args.output_dir, "MAIN_FIG2")


if __name__ == "__main__":
    main()
