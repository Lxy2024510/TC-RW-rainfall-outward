"""Combine population-exposure panels and the source PDF schematic for Extended Data Fig. 9."""

import argparse
from io import BytesIO
from os.path import relpath
from pathlib import Path

from more_itertools import zip_equal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.image import BboxImage
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import Formatter, MultipleLocator
from matplotlib.transforms import Bbox, TransformedBbox
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter, Transformation
import pypdfium2


PROJECT_ROOT = Path(relpath(Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "Data" / "Processed" / "Revision" / "Exposure"
OUTPUT_DIR = PROJECT_ROOT / "Results_revision" / "Extended Data"
SCHEMATIC_PATH = PROJECT_ROOT / "Data" / "Figure_data" / "Revision" / "Schematic_figure" / "EX_FIG9C.pdf"
GROUPS = ("RW", "RI")
COLORS = ("#56A1BB", "#D5A0B6")
COAST_BINS = ("0–100", "100–200", "200–300", "300–400", "400–500")
EXPOSURE = "NEW_EXPOSURE_POP_VALUE"
DISTANCE = "MIDPOINT_COAST_BIN"
N_RESAMPLES = 5_000
RANDOM_SEED = 42
BAR_WIDTH_PT = 46.26
AXIS_LABEL = "New population exposure (million)"
GRADIENT = np.linspace(0, 1, 256).reshape(-1, 1)


def load_coast_windows(data_dir):
    coast = pd.read_csv(data_dir / "Coast_distance" / "GLOBAL_EXPOSURE_WINDOWS_WITH_MIDPOINT.csv",
                        usecols=["SID", "GROUP", DISTANCE, EXPOSURE], dtype={"SID": str})
    return coast.loc[coast[DISTANCE].isin(COAST_BINS)]


def load_windows(data_dir):
    return load_coast_windows(data_dir), load_non_overlap_windows(data_dir)


def load_non_overlap_windows(data_dir):
    retained = []
    for group in GROUPS:
        file = data_dir / "Non_overlap" / f"GLOBAL_{group}_0H_OVERLAP_WINDOWS.csv"
        windows = pd.read_csv(file, usecols=["SID", EXPOSURE], dtype={"SID": str})
        windows["GROUP"] = group
        retained.append(windows)
    return pd.concat(retained, ignore_index=True)


def summarize_exposure(windows, groups):
    """Sum exposure within each SID and stratum, then bootstrap the per-TC mean."""
    if not np.isfinite(windows[EXPOSURE]).all() or windows[EXPOSURE].lt(0).any():
        raise ValueError("Population exposure must be finite and non-negative.")
    ids = pd.Index(sorted(windows["SID"].unique()), name="SID")
    totals = windows.groupby(["SID", *groups.names], observed=True)[EXPOSURE].agg(
        window_count="size", people="sum",
    )
    windows_by_tc = (totals["window_count"].unstack(groups.names, fill_value=0)
                     .reindex(index=ids, columns=groups, fill_value=0).to_numpy())
    exposure_by_tc = (totals["people"].unstack(groups.names, fill_value=0)
                      .reindex(index=ids, columns=groups, fill_value=0).to_numpy() / 1e6)
    present = windows_by_tc > 0
    tc_counts = present.sum(axis=0)
    if not tc_counts.all():
        raise ValueError("Each exposure group must contain at least one TC.")
    # Share SID resamples across both event types and, where applicable, across bins.
    weights = np.random.default_rng(RANDOM_SEED).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=N_RESAMPLES,
    )
    denominator = weights @ present
    if not denominator.all():
        raise ValueError("An exposure group is absent in a bootstrap replicate.")
    lower, upper = np.quantile((weights @ exposure_by_tc) / denominator, [.025, .975], axis=0)
    return pd.DataFrame({
        "N_WINDOWS": windows_by_tc.sum(axis=0),
        "N_TC": tc_counts,
        "MEAN": exposure_by_tc.sum(axis=0) / tc_counts,
        "CI_LOWER": lower,
        "CI_UPPER": upper,
    }, index=groups)


def summarize_coast_windows(coast):
    coast_groups = pd.MultiIndex.from_product([GROUPS, COAST_BINS], names=["GROUP", DISTANCE])
    return summarize_exposure(coast, coast_groups)


def summarize_panels(coast, retained):
    event_groups = pd.Index(GROUPS, name="GROUP")
    return summarize_coast_windows(coast), summarize_exposure(retained, event_groups)


class GradientLegendHandler(HandlerBase):
    def create_artists(self, legend, handle, xdescent, ydescent, width, height, fontsize, transform):
        bounds = Bbox.from_bounds(-xdescent, -ydescent, width, height)
        gradient = LinearSegmentedColormap.from_list("exposure_key", ["white", handle.get_facecolor()])
        image = BboxImage(TransformedBbox(bounds, transform), cmap=gradient, origin="lower",
                          interpolation="bicubic")
        image.set_data(GRADIENT)
        outline = Rectangle((-xdescent, -ydescent), width, height, transform=transform,
                            fill=False, edgecolor="black", linewidth=.8)
        return [image, outline]


def draw_bars(axis, x, summary, width, color):
    mean, lower, upper = summary[["MEAN", "CI_LOWER", "CI_UPPER"]].to_numpy().T
    if (lower > mean).any() or (mean > upper).any():
        raise ValueError("A plotted mean is outside its confidence interval.")
    gradient = LinearSegmentedColormap.from_list("exposure", ["white", color])
    for center, value in zip_equal(x, mean):
        if value > 0:
            axis.imshow(GRADIENT, extent=(center - width / 2, center + width / 2, 0, value),
                        aspect="auto", origin="lower", cmap=gradient, interpolation="bicubic", zorder=2)
    axis.bar(x, mean, width=width, facecolor="none", edgecolor="black", linewidth=1.2, zorder=3)
    axis.errorbar(x, mean, yerr=(mean - lower, upper - mean), fmt="none",
                  ecolor="black", elinewidth=1.25, capsize=4.5, capthick=1.25, zorder=4)


def style_axis(axis, maximum, step):
    axis.set_ylim(0, maximum)
    axis.yaxis.set_major_locator(MultipleLocator(step))
    axis.yaxis.set_major_formatter(lambda value, _: Formatter.fix_minus(f"{value:g}"))
    axis.tick_params(direction="out", length=4.5, width=1.1, pad=5)
    axis.set_axisbelow(True)
    axis.grid(axis="y", linestyle="--", color="#B6B6B6", linewidth=.75, alpha=.75)


def draw_sample_count(axis, position, row, x_offset=0):
    label = rf"$N = {int(row.N_WINDOWS):,}$" + "\n" + rf"$N_{{\mathrm{{TC}}}} = {int(row.N_TC):,}$"
    axis.annotate(label, xy=(position, row.CI_UPPER), xytext=(x_offset, 8),
                  textcoords="offset points", ha="center", va="bottom", fontsize=18)


def draw_coast_panel(axis, summary):
    centers = np.arange(len(COAST_BINS))
    axis_width_pt = axis.bbox.width * 72 / axis.figure.dpi
    width = BAR_WIDTH_PT * len(COAST_BINS) / axis_width_pt
    # Move the RI counts clear of the adjacent RW bars.
    ri_label_offset_pt = axis_width_pt / (4 * len(COAST_BINS)) - BAR_WIDTH_PT / 2
    for event, group, color in zip_equal((0, 1), GROUPS, COLORS):
        part = summary.loc[group]
        positions = centers + (event - .5) * width
        draw_bars(axis, positions, part, width, color)
        for position, row in zip_equal(positions, part.itertuples()):
            draw_sample_count(axis, position, row, event * ri_label_offset_pt)
    axis.set_xlim(-.5, len(COAST_BINS) - .5)
    axis.set_xticks(centers, [f"{interval} km" for interval in COAST_BINS])
    axis.set_ylabel(AXIS_LABEL)
    style_axis(axis, 2.5, .5)


def draw_non_overlap_panel(axis, summary):
    axis_width_pt = axis.bbox.width * 72 / axis.figure.dpi
    width = BAR_WIDTH_PT * len(GROUPS) / axis_width_pt
    for position, color in enumerate(COLORS):
        part = summary.iloc[[position]]
        draw_bars(axis, [position], part, width, color)
        draw_sample_count(axis, position, part.iloc[0])
    axis.set_xlim(-.5, 1.5)
    axis.set_xticks([])
    style_axis(axis, 1, .2)


def apply_plot_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 18, "axes.linewidth": 1.2, "pdf.fonttype": 42,
        "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "mathtext.tt": "Arial", "mathtext.bfit": "Arial:italic:bold",
        "mathtext.fallback": None,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    })


def add_coast_legend(figure, legend_x, legend_y):
    legend_handles = [Patch(facecolor=color, label=f"Near-coast {group}")
                      for group, color in zip_equal(GROUPS, COLORS)]
    figure.legend(handles=legend_handles, handler_map={Patch: GradientLegendHandler()},
                  loc="lower center", bbox_to_anchor=(legend_x, legend_y), ncols=2,
                  frameon=False, fontsize=18, handlelength=1.9, columnspacing=2, borderaxespad=0)


def draw_figure(coast, non_overlap, schematic_box):
    apply_plot_style()
    figure_width = 16.5
    frame_bottom, frame_height = .60, 4.6355
    frame_top = frame_bottom + frame_height
    coast_left, coast_right = .08, .766
    non_overlap_left, non_overlap_right = .83, .98
    # At this scale the schematic's 42-pt headings and 36-pt labels match the chart text.
    schematic_width_fraction = .61
    schematic_left = (1 - schematic_width_fraction) / 2
    schematic_width = schematic_width_fraction * figure_width
    vector_scale = schematic_width * 72 / float(schematic_box.width)
    schematic_height = float(schematic_box.height) * vector_scale / 72
    schematic_bottom = frame_top + .95
    schematic_top = schematic_bottom + schematic_height
    figure_height = schematic_top + .49
    figure = plt.figure(figsize=(figure_width, figure_height), facecolor="white")
    bottom = frame_bottom / figure_height
    height = frame_height / figure_height
    coast_axis = figure.add_axes((coast_left, bottom, coast_right - coast_left, height))
    draw_coast_panel(coast_axis, coast)
    non_overlap_axis = figure.add_axes((non_overlap_left, bottom,
                                        non_overlap_right - non_overlap_left, height))
    draw_non_overlap_panel(non_overlap_axis, non_overlap)

    for letter, left in (("b", coast_left), ("c", non_overlap_left)):
        figure.text(left - .035, (frame_top + .53) / figure_height, letter, fontsize=26,
                    fontweight="bold", va="top")
    figure.text(schematic_left + 23 / (72 * figure_width),
                (schematic_top - 10 / 72) / figure_height, "a",
                fontsize=26, fontweight="bold", va="top")

    legend_x = (coast_left + non_overlap_right) / 2
    legend_y = (frame_top + 12 / 72) / figure_height
    add_coast_legend(figure, legend_x, legend_y)
    transform = (
        Transformation()
        .translate(-float(schematic_box.left), -float(schematic_box.bottom))
        .scale(vector_scale)
        .translate(schematic_left * figure_width * 72, schematic_bottom * 72)
    )
    return figure, transform


def save_figure(figure, schematic, transform, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "EXTENDED_DATA_FIG9.pdf"
    with BytesIO() as canvas:
        figure.savefig(canvas, format="pdf", dpi=300, facecolor="none", edgecolor="none")
        canvas.seek(0)
        writer = PdfWriter()
        page = writer.add_page(PdfReader(canvas).pages[0])
        page.merge_transformed_page(schematic, transform, over=False)
        with pdf_path.open("wb") as output:
            writer.write(output)

    png_path = pdf_path.with_suffix(".png")
    with pypdfium2.PdfDocument(pdf_path) as document:
        page = document[0]
        bitmap = page.render(scale=300 / 72)
        bitmap.to_pil().save(png_path, dpi=(300, 300))
    print(pdf_path)
    print(png_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    source = PdfReader(SCHEMATIC_PATH)
    if len(source.pages) != 1:
        raise ValueError(f"Expected a single-page schematic in {SCHEMATIC_PATH}")
    schematic = source.pages[0]
    if schematic.rotation:
        schematic.transfer_rotation_to_content()
    coast, non_overlap = summarize_panels(*load_windows(DATA_DIR))
    figure, transform = draw_figure(coast, non_overlap, schematic.cropbox)
    save_figure(figure, schematic, transform, args.output_dir)
    plt.close(figure)


if __name__ == "__main__":
    main()
