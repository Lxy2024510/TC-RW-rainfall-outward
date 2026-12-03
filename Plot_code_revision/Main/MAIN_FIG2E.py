"""Plot revised main Fig. 2e from the WRF CTRL and EXP change fields."""

import argparse
from os.path import relpath
from pathlib import Path
from runpy import run_path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
INPUT = (PROJECT_ROOT / "Data" / "WRF_revision"
         / "radius_pressure_convergence_radial_vertical_CTRL_EXP_SST_F0_F15_F30.nc")
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Main" / "Fig2_panels"
SOURCE_SCRIPT = PROJECT_ROOT / "Plot_code_revision" / "Support" / "WRF" / "FIG2E_EFIG7CD.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--source-script", type=Path, default=SOURCE_SCRIPT)
    args = parser.parse_args()

    figure = build_panel(args.input, args.source_script)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(args.output_dir / f"FIG2E.{extension}", dpi=300, facecolor="white")
    plt.close(figure)


def build_panel(input_path=INPUT, source_script=SOURCE_SCRIPT):
    source = run_path(str(source_script))
    pressure, radius, fields = source["load_change_fields"](input_path)
    changes = [fields[name]["EXP"] - fields[name]["CTRL"]
               for name in ("convergence", "radial_velocity", "vertical_velocity")]
    # Compensate for panel scaling in MAIN_FIG2.py.
    return source["build_panel"](
        pressure, radius, *changes, font_size=25.887, key_fontsize=23.555,
        colorbar_label=r"Change in convergence ($10^{-6}$ s$^{-1}$)",
    )


if __name__ == "__main__":
    main()
