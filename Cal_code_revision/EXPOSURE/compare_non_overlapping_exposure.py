"""Compare global Fig. 3a exposure with and without overlapping windows."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "Plot_code_revision/Support"), str(PROJECT / "Cal_code_revision/MSWEP")]
import exposure_panels as original
from RUN3_BUILD_MSWEP_WINDOWS import OVERLAP_CONFIG, select_dynamic_overlap

ROOT = PROJECT / "Results_revision/Calculation/Exposure/Non_overlap"
GROUPS = tuple(original.LABELS)
COHORTS = ("All qualifying windows", "Non-overlapping windows")
EXPOSURE = "NEW_EXPOSURE_POP_VALUE"
BASELINE = PROJECT / "Data/Processed/Revision/Exposure/RW_RI_TC_LEVEL_BOOTSTRAP_SUMMARY.csv"
STEM = "FIG3A_GLOBAL_NON_OVERLAP_EXPOSURE"


def load_windows():
    windows = {}
    for group in GROUPS:
        data = pd.read_csv(original.INPUT_FILES[group], keep_default_na=False, dtype={"SID": str},
                           parse_dates=["ISO_TIME_S", "ISO_TIME_E"])
        data[EXPOSURE] = pd.to_numeric(data[EXPOSURE], errors="raise")
        assert data.SID.ne("").all() and data.SOURCE_INDEX.is_unique
        assert not data.duplicated(["SID", "ISO_TIME_S", "ISO_TIME_E"]).any()
        assert data.CORRECTED_STATUS.isin(["valid", "empty_valid"]).all()
        assert np.isfinite(data[EXPOSURE]).all() and data[EXPOSURE].ge(0).all()
        assert (data.ISO_TIME_E - data.ISO_TIME_S).eq(pd.Timedelta(hours=24)).all()
        assert data[["CAL_DIST_REAL_S", "CAL_DIST_REAL_E"]].le(500).all().all()
        assert data.ISO_TIME_S.dt.year.between(2000, 2024).all()
        assert data.ISO_TIME_E.dt.year.between(2000, 2024).all()
        assert data.COUNT_ET_24H.eq(0).all()
        assert (data.DIFF_USA_WIND.le(-30) if group == "RW" else data.DIFF_USA_WIND.ge(30)).all()
        windows[group] = data
    return windows


def select_non_overlapping(windows):
    selected = {}
    for group, data in windows.items():
        subset = select_dynamic_overlap(data, step_hours=OVERLAP_CONFIG[0])
        ordered = subset.sort_values(["SID", "ISO_TIME_S", "ROW_ID_S"])
        previous_end = ordered.groupby("SID", sort=False).ISO_TIME_E.shift()
        assert (previous_end.isna() | ordered.ISO_TIME_S.ge(previous_end)).all()
        assert set(subset.SID) == set(data.SID) and set(subset.SOURCE_INDEX) <= set(data.SOURCE_INDEX)
        selected[group] = subset
    return selected


def summarize_storms(windows, selected):
    frames = []
    for cohort, events in zip(COHORTS, (windows, selected)):
        for group, data in events.items():
            storms = data.groupby("SID", as_index=False)[EXPOSURE].agg(WINDOW_COUNT="size", NEW_EXPOSURE_POP_VALUE="sum")
            storms.insert(0, "GROUP", group)
            storms.insert(0, "COHORT", cohort)
            frames.append(storms)
    return pd.concat(frames, ignore_index=True)


def verify_baseline(storms):
    previous = pd.read_csv(BASELINE).set_index("GROUP")
    for group in GROUPS:
        data = storms.loc[storms.COHORT.eq(COHORTS[0]) & storms.GROUP.eq(group)]
        reference = previous.loc[group]
        assert len(data) == reference.TC_COUNT and data.WINDOW_COUNT.sum() == reference.WINDOW_COUNT
        np.testing.assert_allclose(data[EXPOSURE].mean() / original.PEOPLE_PER_MILLION,
                                   reference.MEAN_NEW_EXPOSURE_PER_TC_MILLION, atol=1e-12, rtol=0)


def compare_exposure(storms):
    columns = pd.MultiIndex.from_product([COHORTS, GROUPS], names=["COHORT", "GROUP"])
    wide = storms.pivot(index="SID", columns=columns.names, values=EXPOSURE).reindex(columns=columns)
    present = wide.notna().to_numpy()
    totals = wide.fillna(0).to_numpy() / original.PEOPLE_PER_MILLION
    means = totals.sum(axis=0) / present.sum(axis=0)

    # Resample the same SIDs for both cohorts and both event types.
    rng = np.random.default_rng(original.RANDOM_SEED)
    weights = rng.multinomial(len(wide), np.full(len(wide), 1 / len(wide)), size=original.BOOTSTRAP_REPETITIONS)
    denominator = weights @ present
    assert (denominator > 0).all()
    draws = (weights @ totals) / denominator
    alpha = (1 - original.CONFIDENCE_LEVEL) / 2
    quantiles = [alpha, 1 - alpha]

    summary = []
    low, high = np.quantile(draws, quantiles, axis=0)
    for i, (cohort, group) in enumerate(columns):
        counts = storms.loc[storms.COHORT.eq(cohort) & storms.GROUP.eq(group), "WINDOW_COUNT"]
        q25, q50, q75 = counts.quantile([.25, .50, .75])
        summary.append({
            "COHORT": cohort, "GROUP": group, "N_TC": len(counts), "N_WINDOWS": int(counts.sum()),
            "MEAN_WINDOWS_PER_TC": counts.mean(), "MEDIAN_WINDOWS_PER_TC": q50,
            "Q25_WINDOWS_PER_TC": q25, "Q75_WINDOWS_PER_TC": q75,
            "MIN_WINDOWS_PER_TC": int(counts.min()), "MAX_WINDOWS_PER_TC": int(counts.max()),
            "N_TC_WITH_ONE_WINDOW": int(counts.eq(1).sum()),
            "PCT_TC_WITH_ONE_WINDOW": 100 * counts.eq(1).mean(),
            "MEAN_EXPOSURE_MILLION_PER_TC": means[i],
            "CI95_LOWER_MILLION_PER_TC": low[i], "CI95_UPPER_MILLION_PER_TC": high[i],
        })

    contrasts = []
    difference_draws = []
    for cohort in COHORTS:
        rw, ri = (columns.get_loc((cohort, group)) for group in GROUPS)
        difference = draws[:, rw] - draws[:, ri]
        difference_draws.append(difference)
        lower, upper = np.quantile(difference, quantiles)
        contrasts.append({"COMPARISON": cohort, "RW_MINUS_RI_MILLION_PER_TC": means[rw] - means[ri],
                          "CI95_LOWER_MILLION_PER_TC": lower, "CI95_UPPER_MILLION_PER_TC": upper})
    lower, upper = np.quantile(difference_draws[1] - difference_draws[0], quantiles)
    contrasts.append({"COMPARISON": "Non-overlapping minus all qualifying contrast",
                      "RW_MINUS_RI_MILLION_PER_TC": contrasts[1]["RW_MINUS_RI_MILLION_PER_TC"]
                      - contrasts[0]["RW_MINUS_RI_MILLION_PER_TC"],
                      "CI95_LOWER_MILLION_PER_TC": lower, "CI95_UPPER_MILLION_PER_TC": upper})
    return pd.DataFrame(summary), pd.DataFrame(contrasts)


def set_figure_style():
    plt.rcParams.update({"font.family": "Arial", "font.size": original.PLOT_FONT_SIZE, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})


def draw_exposure_panel(ax, summary, region, *, show_window_count=True):
    exposure = summary.loc[summary.COHORT.eq(COHORTS[1])].set_index("GROUP").loc[list(GROUPS)]
    positions = np.arange(len(GROUPS))
    labels = []
    for x, group, color, row in zip(positions, GROUPS, original.BAR_COLORS, exposure.itertuples()):
        if row.MEAN_EXPOSURE_MILLION_PER_TC > 0:
            original.draw_gradient_bar(ax, x, row.MEAN_EXPOSURE_MILLION_PER_TC, original.BAR_WIDTH, color)
        tc = f"{row.N_TC:,}".replace(",", "{,}")
        label = group + "\n" + rf"$N_{{\mathrm{{TC}}}} = {tc}$"
        if show_window_count:
            count = f"{row.N_WINDOWS:,}".replace(",", "{,}")
            label += "\n" + rf"$N = {count}$"
        labels.append(label)
    lower = exposure.CI95_LOWER_MILLION_PER_TC.to_numpy()
    upper = exposure.CI95_UPPER_MILLION_PER_TC.to_numpy()
    ax.errorbar(positions, (lower + upper) / 2, yerr=(upper - lower) / 2, fmt="none",
                ecolor="black", elinewidth=original.ERROR_LINE_WIDTH, capsize=original.ERROR_CAP_SIZE,
                capthick=original.ERROR_LINE_WIDTH, zorder=5)

    ax.set_xticks(positions, labels=labels)
    ax.set_xlim(-.5, len(GROUPS) - .5)
    ax.yaxis.set_major_formatter(FuncFormatter(original.clean_decimal_tick))
    ax.tick_params(axis="x", direction="out", length=10, width=2, pad=8)
    ax.tick_params(axis="y", direction="out", length=10, width=2.8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", color=original.GRID_COLOR,
            alpha=original.GRID_ALPHA, linewidth=original.GRID_LINE_WIDTH)
    ax.axhline(0, linestyle="--", color="black", linewidth=1.6, zorder=6)
    for spine in ax.spines.values():
        spine.set_linewidth(2.8)
    ax.text(.5, .97, region, transform=ax.transAxes, ha="center", va="top", zorder=10)


def draw_figure(summary):
    set_figure_style()
    fig, ax = plt.subplots(figsize=original.FIGURE_SIZE)
    fig.subplots_adjust(left=.25, right=.98, bottom=.14, top=.90)
    draw_exposure_panel(ax, summary, "Global", show_window_count=False)
    upper = summary.loc[summary.COHORT.eq(COHORTS[1]), "CI95_UPPER_MILLION_PER_TC"]
    ax.set_ylim(0, np.ceil((upper.max() + .08) * 5) / 5)
    ax.set_ylabel("New population exposure (million)", labelpad=10)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    for extension in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{STEM}.{extension}", dpi=original.FIGURE_DPI, facecolor="white")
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
    for name in ("figures", "intermediate", "results", "logs"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    windows = load_windows()
    selected = select_non_overlapping(windows)
    storms = summarize_storms(windows, selected)
    verify_baseline(storms)
    summary, contrasts = compare_exposure(storms)

    for group in GROUPS:
        selected[group].to_csv(ROOT / "intermediate" / f"GLOBAL_{group}_0H_OVERLAP_WINDOWS.csv", index=False)
    storms.to_csv(ROOT / "intermediate" / "GLOBAL_TC_WINDOWS_AND_EXPOSURE.csv", index=False)
    summary.to_csv(ROOT / "results" / "GLOBAL_WINDOW_COUNTS_AND_POPULATION_EXPOSURE.csv", index=False)
    contrasts.to_csv(ROOT / "results" / "GLOBAL_RW_MINUS_RI_EXPOSURE.csv", index=False)
    audit = {"scope": "Fig. 3a global nearshore cohort",
             "window_length_hours": 24, "step_hours": OVERLAP_CONFIG[0],
             "selection": "Earliest eligible window for each SID and group, then start >= last retained end",
             "all_retained_intervals_valid": True, "original_global_means_reproduced": True,
             "bootstrap_unit": "Joint SID resamples", "bootstrap_repetitions": original.BOOTSTRAP_REPETITIONS,
             "seed": original.RANDOM_SEED,
             "counts": {group: {"all_windows": len(windows[group]), "zero_overlap": len(selected[group]),
                                "sids": windows[group].SID.nunique()} for group in GROUPS}}
    (ROOT / "logs" / "analysis_qc.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(contrasts.to_string(index=False))
    draw_figure(summary)


if __name__ == "__main__":
    main()
