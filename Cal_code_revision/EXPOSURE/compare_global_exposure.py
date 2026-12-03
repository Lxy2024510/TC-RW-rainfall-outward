"""Compare global nearshore RW and RI exposure at similar midpoint distances."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.image import BboxImage
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.transforms import Bbox, TransformedBbox
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "Results_revision/Calculation/Exposure/Coast_distance"
STYLE_DIR = PROJECT / "Plot_code_revision/Support"
sys.path.insert(0, str(STYLE_DIR))
import exposure_panels as original

TRACK_CSV = PROJECT / "Data/Figure_data/Revision/Extended_data/Fig10/PRE_DATA_IBT_1982_2024_MSWEP_THRESHOLD_30.csv"
BASELINE_CSV = PROJECT / "Data/Processed/Revision/Exposure/RW_RI_TC_LEVEL_BOOTSTRAP_SUMMARY.csv"
GROUPS = tuple(original.LABELS)
EXPOSURE = "NEW_EXPOSURE_POP_VALUE"
DISTANCE_CLASSES = ("Inland", "0–100", "100–200", "200–300", "300–400", "400–500", ">500")
OFFSHORE_CLASSES = DISTANCE_CLASSES[1:-1]
REFERENCE_FIGSIZE = (12.8, 8.2)
EXPECTED_COUNTS = {"RW": (938, 751, 330, 195, 141, 75, 15), "RI": (8, 175, 474, 461, 359, 109, 14)}


def distance_classes(distance):
    """Bin signed coastline distance, including exactly 500 km in the final offshore bin."""
    classes = np.searchsorted([0, 100, 200, 300, 400, 500], distance, side="right")
    classes[np.asarray(distance) == 500] = len(DISTANCE_CLASSES) - 2
    return pd.Categorical.from_codes(classes, categories=DISTANCE_CLASSES, ordered=True)


def load_windows():
    columns = ["SID", "SOURCE_INDEX", "ROW_ID_S", "ROW_ID_E", "ISO_TIME_S", "ISO_TIME_E",
               "CAL_DIST_REAL_S", "CAL_DIST_REAL_E", "DIFF_USA_WIND", "COUNT_ET_24H",
               "CORRECTED_STATUS", EXPOSURE]
    timestamps = ["ISO_TIME_S", "ISO_TIME_E"]
    frames = []
    for group in GROUPS:
        frame = pd.read_csv(original.INPUT_FILES[group], usecols=columns, parse_dates=timestamps, dtype={"SID": str})
        assert frame.SID.notna().all() and frame.SOURCE_INDEX.is_unique
        assert frame.CORRECTED_STATUS.isin(["valid", "empty_valid"]).all()
        assert np.isfinite(frame[EXPOSURE]).all() and frame[EXPOSURE].ge(0).all()
        assert frame.COUNT_ET_24H.eq(0).all()
        assert frame[["CAL_DIST_REAL_S", "CAL_DIST_REAL_E"]].le(500).all().all()
        assert all(frame[c].dt.year.between(2000, 2024).all() for c in timestamps)
        assert (frame.ISO_TIME_E - frame.ISO_TIME_S).eq(pd.Timedelta(hours=24)).all()
        assert (frame.DIFF_USA_WIND.le(-30) if group == "RW" else frame.DIFF_USA_WIND.ge(30)).all()
        frame.insert(0, "GROUP", group)
        frames.append(frame)
    windows = pd.concat(frames, ignore_index=True)
    assert not windows.duplicated(["SID", "ISO_TIME_S", "ISO_TIME_E"]).any()

    track = pd.read_csv(TRACK_CSV, usecols=["SID", "ROW_ID", "ISO_TIME", "CAL_DIST_REAL"],
                        parse_dates=["ISO_TIME"], dtype={"SID": str})
    assert track.ROW_ID.is_unique and not track.duplicated(["SID", "ISO_TIME"]).any()
    for phase in ("S", "E"):
        endpoint = windows.merge(track, left_on=["SID", f"ROW_ID_{phase}", f"ISO_TIME_{phase}"],
                                 right_on=["SID", "ROW_ID", "ISO_TIME"], how="left", validate="many_to_one")
        np.testing.assert_allclose(endpoint.CAL_DIST_REAL, endpoint[f"CAL_DIST_REAL_{phase}"],
                                   rtol=0, atol=1e-8, equal_nan=False)

    windows["ISO_TIME_M"] = windows.ISO_TIME_S + pd.Timedelta(hours=12)
    track = track.rename(columns={"ISO_TIME": "ISO_TIME_M", "ROW_ID": "ROW_ID_M", "CAL_DIST_REAL": "CAL_DIST_REAL_M"})
    windows = windows.merge(track, on=["SID", "ISO_TIME_M"], how="left", validate="many_to_one")
    assert windows.ROW_ID_M.notna().all() and np.isfinite(windows.CAL_DIST_REAL_M).all()
    windows["MIDPOINT_COAST_BIN"] = distance_classes(windows.CAL_DIST_REAL_M)
    return windows


def baseline_audit(windows):
    baseline = pd.read_csv(BASELINE_CSV).set_index("GROUP")
    audit = {}
    for group in GROUPS:
        frame = windows.loc[windows.GROUP.eq(group)]
        values = frame.groupby("SID")[EXPOSURE].sum()
        reproduced = values.mean() / original.PEOPLE_PER_MILLION
        reference = baseline.loc[group]
        assert len(frame) == reference.WINDOW_COUNT and len(values) == reference.TC_COUNT
        np.testing.assert_allclose(reproduced, reference.MEAN_NEW_EXPOSURE_PER_TC_MILLION, rtol=0, atol=1e-12)
        audit[group] = {"windows": len(frame), "storms": len(values), "mean_exposure_million_per_tc": reproduced}
    return audit


def distance_distribution(windows):
    rows = []
    for group in GROUPS:
        frame = windows.loc[windows.GROUP.eq(group)]
        for coast_bin, expected in zip(DISTANCE_CLASSES, EXPECTED_COUNTS[group]):
            subset = frame.loc[frame.MIDPOINT_COAST_BIN.eq(coast_bin)]
            assert len(subset) == expected
            rows.append({"GROUP": group, "MIDPOINT_COAST_BIN": coast_bin, "WINDOW_COUNT": len(subset),
                         "TC_COUNT": subset.SID.nunique(), "SHARE_OF_ALL_GROUP_WINDOWS_PCT": 100 * len(subset) / len(frame)})
    return pd.DataFrame(rows)


def bootstrap_exposure(windows, coast_classes=OFFSHORE_CLASSES):
    offshore = windows.loc[windows.MIDPOINT_COAST_BIN.isin(coast_classes)]
    index = pd.Index(sorted(offshore.SID.unique()), name="SID")
    group_bins = pd.MultiIndex.from_product([GROUPS, coast_classes], names=["GROUP", "MIDPOINT_COAST_BIN"])
    by_sid = (offshore.groupby(["SID", *group_bins.names], observed=True)[EXPOSURE]
              .agg(WINDOW_COUNT="size", EXPOSURE_TOTAL="sum"))

    def storm_matrix(column):
        return (by_sid[column].unstack(group_bins.names, fill_value=0)
                .reindex(index=index, columns=group_bins, fill_value=0).to_numpy())

    window_matrix = storm_matrix("WINDOW_COUNT")
    exposure_matrix = storm_matrix("EXPOSURE_TOTAL") / original.PEOPLE_PER_MILLION
    tc_matrix = window_matrix > 0
    zeros = (offshore.assign(ZERO=offshore[EXPOSURE].eq(0)).groupby(group_bins.names, observed=True).ZERO.sum()
             .reindex(group_bins).to_numpy())

    # Draw each SID once per bootstrap replicate across all event types and bins.
    # This preserves overlapping windows and carries shared SIDs into the contrast together.
    rng = np.random.default_rng(original.RANDOM_SEED)
    weights = rng.multinomial(len(index), np.full(len(index), 1 / len(index)),
                              size=original.BOOTSTRAP_REPETITIONS)
    numerators = weights @ exposure_matrix
    tc_counts = tc_matrix.sum(axis=0)
    window_counts = window_matrix.sum(axis=0)
    total_million = exposure_matrix.sum(axis=0)
    alpha = (1 - original.CONFIDENCE_LEVEL) / 2
    quantiles = [alpha, 1 - alpha]
    samples = {}
    for unit, denominator in (("TC", tc_matrix), ("WINDOW", window_matrix)):
        bootstrap_denominator = weights @ denominator
        assert np.all(bootstrap_denominator > 0)
        samples[unit] = numerators / bootstrap_denominator
    levels = pd.DataFrame({
        "WINDOW_COUNT": window_counts, "TC_COUNT": tc_counts, "ZERO_EXPOSURE_WINDOW_COUNT": zeros,
        "TOTAL_EXPOSURE_MILLION": total_million,
    }, index=group_bins)
    for unit, denominator in (("TC", tc_counts), ("WINDOW", window_counts)):
        levels[f"MEAN_PER_{unit}_MILLION"] = total_million / denominator
        levels[f"CI95_LOWER_PER_{unit}_MILLION"], levels[f"CI95_UPPER_PER_{unit}_MILLION"] = (
            np.quantile(samples[unit], quantiles, axis=0)
        )

    contrasts = pd.DataFrame(index=pd.Index(coast_classes, name=group_bins.names[1]))
    for unit, replicates in samples.items():
        estimates = levels[f"MEAN_PER_{unit}_MILLION"]
        contrasts[f"RW_MINUS_RI_PER_{unit}_MILLION"] = estimates.loc["RW"] - estimates.loc["RI"]
        rw_draws = replicates[:, group_bins.get_loc("RW")]
        ri_draws = replicates[:, group_bins.get_loc("RI")]
        contrasts[f"CI95_LOWER_PER_{unit}_MILLION"], contrasts[f"CI95_UPPER_PER_{unit}_MILLION"] = (
            np.quantile(rw_draws - ri_draws, quantiles, axis=0)
        )
    storm_coverage = {
        "offshore_distinct_sids": len(index),
        "offshore_sids_in_both_groups": int((tc_matrix[:, group_bins.get_loc("RW")].any(axis=1)
                                            & tc_matrix[:, group_bins.get_loc("RI")].any(axis=1)).sum()),
    }
    return levels.reset_index(), contrasts.reset_index(), storm_coverage


class GradientLegendHandler(HandlerBase):
    def create_artists(self, legend, handle, xdescent, ydescent, width, height, fontsize, transform):
        bounds = Bbox.from_bounds(-xdescent, -ydescent, width, height)
        colors = LinearSegmentedColormap.from_list("exposure_legend", ["white", handle.get_facecolor()])
        image = BboxImage(TransformedBbox(bounds, transform), cmap=colors, origin="lower",
                          interpolation="bicubic")
        image.set_data(np.linspace(0, 1, 256).reshape(-1, 1))
        outline = Rectangle((-xdescent, -ydescent), width, height, transform=transform,
                            fill=False, edgecolor="black", linewidth=1)
        return [image, outline]


def draw_comparison(exposure, *, coast_classes=OFFSHORE_CLASSES, figsize=REFERENCE_FIGSIZE,
                    stem="FIG3A_GLOBAL_COAST_DISTANCE", count_layout="both_per_bar", near_coast_legend=False,
                    distance_units_on_ticks=False, within_bin_gap=.14):
    font_size = original.PLOT_FONT_SIZE
    tick_font_size = 26 if distance_units_on_ticks else font_size
    bottom_margin = {"both_per_bar": .245, "tc_per_bar": .17, "windows_by_group": .245, "none": .17}[count_layout]
    plt.rcParams.update({"font.family": "Arial", "font.size": font_size, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
    panel_width, panel_height = figsize
    left_extension = .65 if count_layout == "windows_by_group" else 0
    canvas_width = panel_width + left_extension
    fig, ax = plt.subplots(figsize=(canvas_width, panel_height))
    fig.subplots_adjust(left=(.145 * panel_width + left_extension) / canvas_width,
                        right=(.98 * panel_width + left_extension) / canvas_width,
                        bottom=bottom_margin, top=.90)
    positions = np.arange(len(coast_classes))
    # Scale the bar geometry to the printed widths used in the five-bin reference.
    reference_slot = REFERENCE_FIGSIZE[0] / len(OFFSHORE_CLASSES)
    current_slot = figsize[0] / len(coast_classes)
    bar_scale = reference_slot / current_slot
    bar_width = original.BAR_WIDTH * bar_scale
    bar_spacing = (original.BAR_WIDTH + within_bin_gap) * bar_scale
    for number, (group, color) in enumerate(zip(GROUPS, original.BAR_COLORS)):
        part = exposure.loc[exposure.GROUP.eq(group)].set_index("MIDPOINT_COAST_BIN").loc[list(coast_classes)]
        locations = positions + (number - .5) * bar_spacing
        for x, row in zip(locations, part.itertuples()):
            if row.MEAN_PER_TC_MILLION > 0:
                original.draw_gradient_bar(ax, x, row.MEAN_PER_TC_MILLION, bar_width, color)
            if count_layout == "both_per_bar":
                counts = rf"$N_{{\mathrm{{TC}}}} = {row.TC_COUNT}$" + "\n" + rf"$N = {row.WINDOW_COUNT}$"
                ax.annotate(counts, xy=(x, 0), xycoords=ax.get_xaxis_transform(),
                            xytext=(0, -9), textcoords="offset points", ha="center", va="top",
                            fontsize=15, linespacing=1.12)
            elif count_layout == "tc_per_bar":
                ax.annotate(rf"$N_{{\mathrm{{TC}}}} = {row.TC_COUNT}$", xy=(x, 0),
                            xycoords=ax.get_xaxis_transform(), xytext=(-3 if number == 0 else 3, -45),
                            textcoords="offset points",
                            ha="center", va="top", fontsize=12)
        if count_layout == "windows_by_group":
            row_offset = -70 - 33 * number
            ax.annotate(f"near-coast {group}", xy=(0, 0), xycoords="axes fraction", xytext=(14, row_offset),
                        textcoords="offset points", ha="right", va="baseline", fontsize=tick_font_size)
            for center, count in zip(positions, part.WINDOW_COUNT):
                ax.annotate(rf"$N = {count}$", xy=(center, 0),
                            xycoords=ax.get_xaxis_transform(), xytext=(0, row_offset),
                            textcoords="offset points", ha="center", va="baseline", fontsize=tick_font_size)
        lower = part.CI95_LOWER_PER_TC_MILLION.to_numpy()
        upper = part.CI95_UPPER_PER_TC_MILLION.to_numpy()
        ax.errorbar(locations, (lower + upper) / 2, yerr=(upper - lower) / 2,
                    fmt="none", ecolor="black", elinewidth=original.ERROR_LINE_WIDTH,
                    capsize=original.ERROR_CAP_SIZE, capthick=original.ERROR_LINE_WIDTH, zorder=5)

    distance_labels = [f"{coast_bin} km" for coast_bin in coast_classes] if distance_units_on_ticks else coast_classes
    ax.set_xticks(positions, labels=distance_labels)
    ax.set_xlim(-.5, len(coast_classes) - .5)
    if not distance_units_on_ticks:
        ax.set_xlabel("Offshore distance at window midpoint (km)", labelpad=9)
    ax.set_ylabel("New population exposure (million)", labelpad=10)
    maximum = max(exposure.MEAN_PER_TC_MILLION.max(), exposure.CI95_UPPER_PER_TC_MILLION.max())
    ax.set_ylim(0, np.ceil((maximum + .15) * 2) / 2)
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_major_formatter(FuncFormatter(original.clean_decimal_tick))
    ax.tick_params(axis="x", direction="out", length=10, width=2,
                   pad=43 if count_layout == "both_per_bar" else 8, labelsize=tick_font_size)
    ax.tick_params(axis="y", direction="out", length=10, width=2.8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", color=original.GRID_COLOR,
            alpha=original.GRID_ALPHA, linewidth=original.GRID_LINE_WIDTH)
    ax.axhline(0, linestyle="--", color="black", linewidth=1.6, zorder=6)
    for spine in ax.spines.values():
        spine.set_linewidth(2.8)

    ax.text(.5, .97, "Global", transform=ax.transAxes, ha="center", va="top", zorder=10)

    labels = [f"near-coast {group}" if near_coast_legend else group for group in GROUPS]
    handles = [Patch(facecolor=color, edgecolor="black", label=label)
               for label, color in zip(labels, original.BAR_COLORS)]
    legend_handlers = {Patch: GradientLegendHandler()} if near_coast_legend else {}
    ax.legend(handles=handles, handler_map=legend_handlers, loc="upper right", frameon=False,
              fontsize=font_size * .8)
    for extension in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{stem}.{extension}",
                    dpi=original.FIGURE_DPI, facecolor="white")
    plt.close(fig)


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--exposure-root", type=Path, default=original.DATA_ROOT,
                        help="Directory containing RW and RI RUN6 tables")
    args = parser.parse_args()
    ROOT = args.output_dir
    original.INPUT_FILES = {group: args.exposure_root / group / "RUN6_FINAL_NEW_POPULATION_EXPOSURE.csv"
                            for group in GROUPS}
    assert list(distance_classes(np.array([-1, 0, 100, 200, 300, 400, 500, 501]))) == [
        "Inland", "0–100", "100–200", "200–300", "300–400", "400–500", "400–500", ">500"]
    for name in ("intermediate", "results", "figures", "logs"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)

    windows = load_windows()
    baseline = baseline_audit(windows)
    distribution = distance_distribution(windows)
    exposure, differences, coverage = bootstrap_exposure(windows)
    windows.to_csv(ROOT / "intermediate" / "GLOBAL_EXPOSURE_WINDOWS_WITH_MIDPOINT.csv", index=False)
    distribution.to_csv(ROOT / "results" / "GLOBAL_COAST_DISTANCE_DISTRIBUTION.csv", index=False)
    exposure.to_csv(ROOT / "results" / "GLOBAL_COAST_BIN_EXPOSURE.csv", index=False)
    differences.to_csv(ROOT / "results" / "GLOBAL_COAST_BIN_RW_MINUS_RI.csv", index=False)
    audit = {"baseline": baseline, "midpoint_matches": len(windows), "track_source": str(TRACK_CSV),
             "bootstrap_replicates": original.BOOTSTRAP_REPETITIONS, "seed": original.RANDOM_SEED,
             "confidence_level": original.CONFIDENCE_LEVEL, **coverage}
    text = json.dumps(audit, indent=2)
    (ROOT / "logs" / "analysis_qc.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(differences.to_string(index=False))
    draw_comparison(exposure, count_layout="windows_by_group", near_coast_legend=True,
                    distance_units_on_ticks=True, within_bin_gap=0)


if __name__ == "__main__":
    main()
