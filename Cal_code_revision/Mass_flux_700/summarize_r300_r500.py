"""Compare the original regional RW windows using the new 300–500 km flux."""
import argparse
import os
from pathlib import Path
import runpy

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "Data/Processed/Revision/Mass_flux/700PB_R300_R500"
PREVIOUS = PROJECT / "Data/Processed/Revision/Mass_flux/700PB"
WINDOWS = "NON_ET_REGIONAL_RW_STEADY_RI_WINDOWS.csv"
ENDPOINTS = "RW_700PB_R300_R500_ENDPOINTS.csv"
COMPONENTS = ["INNER_BOUNDARY", "NET_INFLUX", "OUTER_BOUNDARY"]
VARIABLES = ["F300_700_PB_KG_S", "F500_MINUS_F300_700_PB_KG_S", "F500_700_PB_KG_S"]
COVERAGE = "F300_700_PB_VALID_AREA_FRACTION"
REGIONS = ["OPEN_OCEAN", "NEAR_COAST"]
CHANGE = ["DIFF_" + value for value in VARIABLES]
SEED, N_BOOT = 20261112, 5000
STEM = "700PB_RW_R300_R500_OPEN_OCEAN_VS_NEAR_COAST"


def pair_windows(prior):
    all_windows = pd.read_csv(prior / "windows" / WINDOWS)
    windows = all_windows[all_windows.INTENSITY_GROUP.eq("RW")].copy()
    old_f500 = windows[[f"{VARIABLES[2]}_S", f"{VARIABLES[2]}_E", CHANGE[2]]].to_numpy()
    endpoints = pd.read_csv(ROOT / ENDPOINTS, usecols=["ROW_ID", "SID", "ISO_TIME", *VARIABLES, COVERAGE])
    keys = ["ROW_ID", "SID", "ISO_TIME"]
    assert endpoints.ROW_ID.is_unique and len(endpoints) == 10435
    for side in ("S", "E"):
        windows = windows.drop(columns=[f"{VARIABLES[2]}_{side}"])
        columns = {name: f"{name}_{side}" for name in ["ROW_ID", "ISO_TIME", *VARIABLES, COVERAGE]}
        windows = windows.merge(endpoints.rename(columns=columns),
                                on=[columns.get(k, k) for k in keys], how="left", validate="many_to_one")
    for change, value in zip(CHANGE, VARIABLES):
        windows[change] = windows[f"{value}_E"] - windows[f"{value}_S"]
    assert np.isfinite(windows[CHANGE]).all().all()
    np.testing.assert_allclose(windows[[f"{VARIABLES[2]}_S", f"{VARIABLES[2]}_E", CHANGE[2]]],
                               old_f500, rtol=1e-10, atol=1e-4)
    np.testing.assert_allclose(windows[CHANGE[1]], windows[CHANGE[2]] - windows[CHANGE[0]],
                               rtol=1e-10, atol=1e-4)
    assert windows.groupby("SPATIAL_TYPE").SID.agg(["size", "nunique"]).to_dict("index") == {
        "OPEN_OCEAN": {"size": 1787, "nunique": 421}, "NEAR_COAST": {"size": 3668, "nunique": 791}
    }
    return windows


def summarize(windows, prior):
    sids = sorted(windows.SID.unique())
    summary, means = [], []
    multiplicities = np.random.default_rng(SEED).multinomial(
        len(sids), np.full(len(sids), 1 / len(sids)), size=N_BOOT
    )
    control = pd.read_csv(prior / "RW_COMPARISON_SUMMARY.csv").set_index(["SPATIAL_TYPE", "COMPONENT"])
    for region in REGIONS:
        data = windows[windows.SPATIAL_TYPE.eq(region)]
        grouped = data.groupby("SID")
        sums = grouped[CHANGE].sum().reindex(sids, fill_value=0).to_numpy()
        counts = grouped.size().reindex(sids, fill_value=0).to_numpy()
        mean = sums.sum(axis=0) / len(data)
        boot = (multiplicities @ sums) / (multiplicities @ counts)[:, None]
        low, high = np.quantile(boot, [.025, .975], axis=0)
        reference = control.loc[(region, "OUTER_BOUNDARY"),
                                ["OBSERVED_MEAN", "BOOTSTRAP_CI_LOWER", "BOOTSTRAP_CI_UPPER"]].to_numpy(float)
        np.testing.assert_allclose([mean[2], low[2], high[2]], reference, rtol=1e-10, atol=1e-4)
        for i, component in enumerate(COMPONENTS):
            delta = data[CHANGE[i]]
            summary.append({
                "SPATIAL_TYPE": region, "COMPONENT": component, "N_WINDOWS": len(data),
                "N_TC": data.SID.nunique(), "MEAN_START_KG_S": data[VARIABLES[i] + "_S"].mean(),
                "MEAN_END_KG_S": data[VARIABLES[i] + "_E"].mean(), "MEAN_CHANGE_KG_S": mean[i],
                "MEDIAN_CHANGE_KG_S": delta.median(), "SD_CHANGE_KG_S": delta.std(),
                "N_POSITIVE_CHANGE": int(delta.gt(0).sum()),
                "CI95_LOWER_KG_S": low[i], "CI95_UPPER_KG_S": high[i],
            })
        means.append((mean, boot))
    open_mean, open_boot = means[0]
    near_mean, near_boot = means[1]
    difference = near_mean - open_mean
    lo, hi = np.quantile(near_boot - open_boot, [.025, .975], axis=0)
    contrast = pd.DataFrame({
        "CONTRAST": "NEAR_COAST_MINUS_OPEN_OCEAN", "COMPONENT": COMPONENTS,
        "MEAN_DIFFERENCE_KG_S": difference, "CI95_LOWER_KG_S": lo, "CI95_UPPER_KG_S": hi,
    })
    return pd.DataFrame(summary), contrast


def plot(summary, prior):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    path = prior / "NEAR_COAST_COARSE_DISTANCE_GROUPS_20261113/PLOT_STYLE/REFERENCE_EX_FIG3D.py"
    style = runpy.run_path(str(path))
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=style["FIGURE_SIZE"])
    x = np.arange(len(COMPONENTS))
    for region, label, color, marker in zip(REGIONS, ["Open ocean", "Nearshore"],
                                            ["#4F9DB8", "#D5A0B6"], ["o", "s"]):
        data = summary[summary.SPATIAL_TYPE.eq(region)].set_index("COMPONENT").loc[COMPONENTS]
        ax.fill_between(x, data.CI95_LOWER_KG_S, data.CI95_UPPER_KG_S, color=color,
                        linewidth=0, alpha=.18)
        ax.plot(x, data.MEAN_CHANGE_KG_S, color=color, marker=marker, linewidth=4, markersize=10,
                label=label)
    bottom = min(summary.CI95_LOWER_KG_S.min(), 0)
    top = max(style["Y_MAX"], summary.CI95_UPPER_KG_S.max() * 1.08)
    step = style["Y_TICK_STEP"]
    ax.set_ylim(np.floor(bottom / step) * step - .15 * step, top)
    ax.set_yticks(np.arange(np.floor(bottom / step) * step, top + 1, step))
    ax.yaxis.set_major_formatter(FuncFormatter(style["format_scaled_tick"]))
    ax.set_xlim(-.1, 2.1)
    ax.set_xticks(x, ["300 km", "300–500 km\nnet flux", "500 km"], rotation=45, ha="right",
                  rotation_mode="anchor", multialignment="center")
    ax.set_ylabel(r"24-h change in mass flux (kg s$^{-1}$)", labelpad=16)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color="#C4C4C4", linestyle="--", linewidth=1.2, alpha=.85)
    ax.axhline(0, color="#333333", linestyle="--", linewidth=1.4)
    ax.tick_params(length=10, width=2, direction="out")
    ax.tick_params(axis="x", pad=8)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.text(0, 1.010, "1e9", transform=ax.transAxes, ha="left", va="bottom")
    ax.legend(loc="lower right", bbox_to_anchor=(1.04, 1.025), frameon=False,
              fontsize=style["LEGEND_FONT_SIZE"], handlelength=1.6, handletextpad=.55,
              labelspacing=.18, borderaxespad=0.)
    fig.subplots_adjust(left=.13, right=.98, bottom=3.20/14.40, top=12.288/14.40)
    for extension, dpi in (("pdf", 600), ("png", 300), ("svg", 600)):
        fig.savefig(ROOT / f"{STEM}.{extension}", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=PREVIOUS)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    windows = pair_windows(args.prior)
    summary, contrast = summarize(windows, args.prior)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    windows.to_csv(args.output_dir / "RW_700PB_R300_R500_WINDOWS.csv", index=False)
    summary.to_csv(args.output_dir / "RW_700PB_R300_R500_REGIONAL_SUMMARY.csv", index=False)
    contrast.to_csv(args.output_dir / "RW_700PB_R300_R500_NEAR_MINUS_OCEAN.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(contrast.to_string(index=False), flush=True)
    for (region, side), coverage in (
        ((region, side), part[COVERAGE + "_" + side])
        for region, part in windows.groupby("SPATIAL_TYPE") for side in ("S", "E")
    ):
        print(region, side, f"minimum F300 coverage {coverage.min():.4f}, "
                          f"{coverage.lt(.95).sum()} windows below 95%")


if __name__ == "__main__":
    main()
