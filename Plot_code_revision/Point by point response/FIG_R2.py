"""Draw the open-ocean RW curve from Extended Data Fig. 3a as Fig. R2."""

from os.path import relpath
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
AREA_CSV = (
    PROJECT_ROOT / "Data" / "Processed" / "MSWEP_BOOTSTRAP_RESULTS" / "TH30"
    / "PRE_DATA_IBT_1982_2024_MSWEP_TH30_OPEN_OCEAN_AREA_BOOTSTRAP_TABLE.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Point by point response"
RADIUS_EDGES = range(0, 501, 100)
ZONES = [f"{start}_{end}" for start, end in zip(RADIUS_EDGES, RADIUS_EDGES[1:])]
ZONE_LABELS = [zone.replace("_", "–") + " km" for zone in ZONES]
RW_COLOR = "#4F9DB8"
# Match the typography and plotting area in Extended Data Fig. 3a.
TEXT_SIZE = 18
PLOT_HEIGHT_TO_WIDTH = (7.2 * .66) / (16.5 * .172)


def main():
    area = pd.read_csv(AREA_CSV)
    rw = area.loc[
        area["SPATIAL_TYPE"].eq("OPEN_OCEAN") & area["INTENSITY_GROUP_CODE"].eq("LE_5TH")
    ].set_index("DISTANCE_ZONE").reindex(ZONES)
    columns = ["MEAN_CHANGE", "BOOTSTRAP_CI_LOWER", "BOOTSTRAP_CI_UPPER"]
    mean, lower, upper = rw[columns].to_numpy(dtype=float).T
    if not np.isfinite([mean, lower, upper]).all() or np.any((lower > mean) | (mean > upper)):
        raise ValueError("Incomplete or inconsistent area estimates for open-ocean RW windows.")

    plt.rcParams.update({
        "font.family": "Arial", "font.size": TEXT_SIZE, "axes.linewidth": 1.2,
        "axes.labelsize": TEXT_SIZE, "xtick.labelsize": TEXT_SIZE, "ytick.labelsize": TEXT_SIZE,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.cal": "Arial", "mathtext.fallback": None, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.6, 6.0), layout="constrained")
    ax.set_box_aspect(PLOT_HEIGHT_TO_WIDTH)
    x = np.arange(len(ZONES))
    ax.fill_between(x, lower, upper, color=RW_COLOR, alpha=.18, linewidth=0, zorder=2)
    ax.plot(x, mean, color=RW_COLOR, linewidth=2.2, marker="o", markersize=5.7, zorder=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#C4C4C4", linestyle="--", linewidth=.75)
    ax.axhline(0, color="#333333", linestyle="--", linewidth=.95, zorder=3)
    ax.set_xlim(-.12, len(ZONES) - .88)
    ax.set_xticks(x, ZONE_LABELS, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(-3000, 2001, 1000))
    ax.set_ylim(lower.min() - .12 * (2000 - lower.min()), 2000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}".replace("-", "−")))
    ax.set_ylabel(r"Change in heavy-rainfall area (km$^2$)", labelpad=5)
    ax.text(0, 1.008, "1e3", transform=ax.transAxes, va="bottom")
    ax.tick_params(direction="out", length=4.4, width=1.05)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = OUTPUT_DIR / f"FIG_R2.{extension}"
        fig.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
