"""Complete isolated windows -> joint SID bootstrap -> regional comparison."""
import os
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
from pathlib import Path
import hashlib
import importlib.util
import json
import platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "Data/Processed/Revision/Mass_flux/700PB"
ENDPOINT = ROOT / "endpoints" / "PRE_DATA_IBT_1982_2024_MSWEP30_MASS_FLUX_700PB_R200_R500.csv"
WINDOW_DIR, BOOT_DIR, FIG_DIR = ROOT / "windows", ROOT / "bootstrap", ROOT / "figures"
N_BOOT, SEED = 5000, 20261112
REGIONS = ["OPEN_OCEAN", "NEAR_COAST"]
GROUPS = ["RW", "STEADY", "RI"]
F200, F500, NET = "F200_700_PB_KG_S", "F500_700_PB_KG_S", "F500_MINUS_F200_700_PB_KG_S"
METRIC_COLUMNS = [F200, NET, F500]
CHANGE_COLUMNS = ["DIFF_" + name for name in METRIC_COLUMNS]
COMPONENTS = ["INNER_BOUNDARY", "NET_INFLUX", "OUTER_BOUNDARY"]
spec = importlib.util.spec_from_file_location("legacy_windows", PROJECT / "Cal_code_revision/ERA5/Mass_flux/RUN4_BUILD_RADIAL_MASS_FLUX_WINDOWS.py")
window = importlib.util.module_from_spec(spec)
spec.loader.exec_module(window)
window.INPUT_CSV = ENDPOINT
window.METRICS = [{"product_order": 1, "product": "700_PB_R200_R500", "product_label": "700 hPa-PB",
    "component_order": i+1, "component": COMPONENTS[i],
    "component_label": label, "endpoint": endpoint, "change": "DIFF_"+endpoint}
    for i, (label, endpoint) in enumerate(zip(["200 km", "200-500 km net flux", "500 km"], METRIC_COLUMNS))]
window.ENDPOINT_METRICS = METRIC_COLUMNS
window.CHANGE_METRICS = CHANGE_COLUMNS

def save_csv(table, path):
    temporary = path.with_name(path.name + ".tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, path)

def make_windows():
    endpoints = window.read_endpoint_table()
    pairs = window.build_exact_pairs(endpoints)
    cleaned, removed, analysis, selected = window.clean_and_classify(pairs)
    np.testing.assert_allclose(pairs[CHANGE_COLUMNS[1]], pairs[CHANGE_COLUMNS[2]]-pairs[CHANGE_COLUMNS[0]],
                               rtol=1e-9, atol=1e-4, equal_nan=True)
    save_csv(pairs, WINDOW_DIR / "ALL_EXACT_24H_WINDOWS.csv")
    save_csv(cleaned, WINDOW_DIR / "CLEANED_ENDPOINT_VALID_24H_WINDOWS.csv")
    save_csv(removed, WINDOW_DIR / "REMOVED_24H_WINDOWS.csv")
    save_csv(analysis, WINDOW_DIR / "ALL_NON_ET_REGIONAL_24H_WINDOWS.csv")
    save_csv(selected, WINDOW_DIR / "NON_ET_REGIONAL_RW_STEADY_RI_WINDOWS.csv")
    save_csv(window.summarize_groups(selected), WINDOW_DIR / "DESCRIPTIVE_STATISTICS.csv")
    keys = ["SID", "ROW_ID_S", "ROW_ID_E"]
    old_path = PROJECT / "Data/Processed/ERA5/Mass_flux/Windows/24H/PRE_DATA_IBT_1982_2024_MSWEP30_RADIAL_MASS_FLUX_NON_ET_REGIONAL_RW_STEADY_RI_WINDOWS.csv"
    old = pd.read_csv(old_path, usecols=keys+["SPATIAL_TYPE", "INTENSITY_GROUP"])
    comparison = old.merge(selected[keys], on=keys, how="outer", indicator=True, validate="one_to_one")
    save_csv(comparison, ROOT / "validation" / "WINDOW_COHORT_COMPARISON_WITH_ORIGINAL.csv")
    summary = {"endpoint_rows": len(endpoints), "all_exact_24h_pairs": len(pairs),
        "cleaned_pairs": len(cleaned), "removed_pairs": len(removed),
        "non_et_regional_all_intensities": len(analysis), "rw_steady_ri_windows": len(selected),
        "original_target_windows": len(old), "retained_original_windows": int(comparison._merge.eq("both").sum()),
        "original_only_windows": int(comparison._merge.eq("left_only").sum()),
        "new_only_windows": int(comparison._merge.eq("right_only").sum()),
        "require_intermediate_completeness": False,
        "incomplete_windows_retained": int((~selected.COMPLETE_24H_FLAG).sum())}
    (ROOT / "WINDOW_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "windows_complete", **summary}), flush=True)
    return selected

def cluster_bootstrap(selected):
    rows, differences, group_counts = [], [], []
    rng_info = []
    for group_index, intensity in enumerate(GROUPS):
        data = selected.loc[selected.INTENSITY_GROUP.eq(intensity)].copy()
        assert data[CHANGE_COLUMNS].notna().all().all()
        sids = sorted(data.SID.unique())
        sid_index = {sid: i for i, sid in enumerate(sids)}
        sums = np.zeros((len(sids), 2, 3))
        n_window = np.zeros((len(sids), 2), dtype=int)
        for (sid, region), part in data.groupby(["SID", "SPATIAL_TYPE"]):
            i, r = sid_index[sid], REGIONS.index(region)
            sums[i, r] = part[CHANGE_COLUMNS].sum().to_numpy()
            n_window[i, r] = len(part)
        observed = sums.sum(axis=0) / n_window.sum(axis=0)[:, None]
        seed = SEED + 100 * group_index
        rng = np.random.default_rng(seed)
        # Resample the union of SIDs jointly across regions: a TC present in
        # both regions receives the same multiplicity in each region.
        multiplicity = rng.multinomial(len(sids), np.full(len(sids), 1/len(sids)), size=N_BOOT)
        denominator = multiplicity @ n_window
        assert (denominator > 0).all()
        boot = (multiplicity @ sums.reshape(len(sids), -1)).reshape(N_BOOT, 2, 3) / denominator[:, :, None]
        np.testing.assert_allclose(boot[:, :, 1], boot[:, :, 2]-boot[:, :, 0], rtol=1e-8, atol=1e-4)
        lower, upper = np.quantile(boot, [.025, .975], axis=0)
        difference = boot[:, 1, :] - boot[:, 0, :]
        difference_bounds = np.quantile(difference, [.025, .975], axis=0)
        np.savez_compressed(BOOT_DIR / f"{intensity}_JOINT_SID_BOOTSTRAP_REPLICATES.npz",
            bootstrap_means=boot, region_order=REGIONS, component_order=COMPONENTS,
            near_minus_open=difference, n_windows_per_replicate=denominator,
            sid_order=sids, seed=seed)
        for r, region in enumerate(REGIONS):
            part = data.loc[data.SPATIAL_TYPE.eq(region)]
            np.testing.assert_allclose(observed[r], part[CHANGE_COLUMNS].mean(), rtol=1e-12, atol=1e-5)
            group_counts.append({"SPATIAL_TYPE": region, "INTENSITY_GROUP": intensity,
                "WINDOW_COUNT": len(part), "UNIQUE_SID_COUNT": part.SID.nunique(),
                "INCOMPLETE_WINDOW_COUNT_RETAINED": int((~part.COMPLETE_24H_FLAG).sum()),
                "JOINT_RESAMPLING_SID_COUNT": len(sids), "BOOTSTRAP_REPLICATES": N_BOOT, "SEED": seed})
            for m, metric in enumerate(CHANGE_COLUMNS):
                rows.append({"SPATIAL_TYPE": region, "INTENSITY_GROUP": intensity,
                    "PRODUCT": "700_PB_R200_R500", "COMPONENT": COMPONENTS[m], "VARIABLE": metric,
                    "WINDOW_COUNT": len(part), "UNIQUE_SID_COUNT": part.SID.nunique(),
                    "OBSERVED_MEAN": observed[r, m], "BOOTSTRAP_CI_LOWER": lower[r, m],
                    "BOOTSTRAP_CI_UPPER": upper[r, m], "BOOTSTRAP_SE": boot[:, r, m].std(ddof=1),
                    "BOOTSTRAP_UNIT": "SID cluster, joint across regions", "BOOTSTRAP_REPLICATES": N_BOOT})
        for m, component in enumerate(COMPONENTS):
            differences.append({"INTENSITY_GROUP": intensity, "COMPONENT": component,
                "CONTRAST": "NEAR_COAST_MINUS_OPEN_OCEAN", "OBSERVED_DIFFERENCE": observed[1, m]-observed[0, m],
                "CI95_LOWER": difference_bounds[0, m], "CI95_UPPER": difference_bounds[1, m],
                "BOOTSTRAP_SE": difference[:, m].std(ddof=1), "BOOTSTRAP_REPLICATES": N_BOOT})
        rng_info.append({"intensity": intensity, "seed": seed, "joint_sid_count": len(sids),
                         "sid_in_both_regions": int((n_window > 0).all(axis=1).sum())})
    table = pd.DataFrame(rows)
    save_csv(table, BOOT_DIR / "700PB_R200_R500_REGIONAL_BOOTSTRAP_LONG.csv")
    save_csv(pd.DataFrame(differences), BOOT_DIR / "NEAR_COAST_MINUS_OPEN_OCEAN_DIFFERENCES.csv")
    save_csv(pd.DataFrame(group_counts), BOOT_DIR / "BOOTSTRAP_GROUP_COUNTS.csv")
    (BOOT_DIR / "METHOD.json").write_text(json.dumps({
        "estimand": "Mean 24-h change per window, NOT equal-weight mean of per-TC means",
        "unit": "kg/s", "sampling_unit": "SID with all its windows retained", "iterations": N_BOOT,
        "regional_dependence": "Joint union-SID resampling preserves TCs that contribute to both regions",
        "aggregation": "Replicate TC multiplicities weight regional window sums and regional window counts; ratio gives each replicate mean",
        "intervals": "Two-sided pointwise 95% percentile intervals; no multiple-comparison adjustment",
        "contrast": "Near-coast minus open-ocean, calculated in each joint replicate",
        "scope": "Cluster dependence within TC represented; does not remove environmental confounding or represent selection/measurement uncertainty",
        "groups": rng_info, "software": {"python": platform.python_version(), "numpy": np.__version__,
                                         "pandas": pd.__version__, "matplotlib": matplotlib.__version__}},
        indent=2), encoding="utf-8")
    print(table.loc[table.INTENSITY_GROUP.eq("RW")].to_string(index=False), flush=True)
    return table

def plot(table):
    plt.rcParams.update({"font.family": "Arial", "font.size": 18,
        "axes.linewidth": 1.8, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    colors = ["#4F9DB8", "#D5A0B6"]
    for intensity in GROUPS:
        fig, ax = plt.subplots(figsize=(9, 5.63))
        fig.subplots_adjust(left=.15, right=.97, bottom=.21, top=.90)
        lo_all, hi_all = [], []
        for r, region in enumerate(REGIONS):
            part = table.loc[table.INTENSITY_GROUP.eq(intensity) & table.SPATIAL_TYPE.eq(region)].set_index("COMPONENT").loc[COMPONENTS]
            y, lo, hi = [part[c].to_numpy(float) for c in ["OBSERVED_MEAN", "BOOTSTRAP_CI_LOWER", "BOOTSTRAP_CI_UPPER"]]
            lo_all.extend(lo)
            hi_all.extend(hi)
            label = ("Open ocean" if r == 0 else "Near coast") + f" ($N$ = {int(part.WINDOW_COUNT.iloc[0]):,})"
            ax.fill_between(np.arange(3), lo, hi, color=colors[r], alpha=.18, linewidth=0)
            ax.plot(np.arange(3), y, color=colors[r], marker="o" if r == 0 else "s",
                    linestyle="-" if r == 0 else "--", linewidth=2.2, markersize=6, label=label)
            ax.errorbar(np.arange(3), y, yerr=[y-lo, hi-y], fmt="none", ecolor=colors[r], capsize=4, linewidth=1.3)
        bottom, top = min(min(lo_all), 0.), max(max(hi_all), 0.)
        span = max(top-bottom, 1.)
        ax.set_ylim(bottom-.14*span, top+.42*span)
        ax.set_xlim(-.2, 2.2)
        ax.set_xticks(np.arange(3), ["200 km", "200–500 km\nnet flux", "500 km"])
        ax.set_ylabel("24-h change in mass flux (kg·s$^{-1}$)")
        formatter = ScalarFormatter(useMathText=False)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        formatter.set_useOffset(False)
        ax.yaxis.set_major_formatter(formatter)
        ax.axhline(0, color=".5", linestyle="--", linewidth=1)
        ax.grid(axis="y", color=".82", linestyle="--", linewidth=.8)
        ax.text(.025, .965, f"700 hPa–PB | {intensity}", transform=ax.transAxes, va="top", fontsize=17)
        ax.legend(loc="upper right", bbox_to_anchor=(1, 1.04), frameon=False, fontsize=14.5)
        stem = FIG_DIR / f"700PB_R200_R500_{intensity}_OPEN_OCEAN_NEAR_COAST"
        for extension in ["png", "pdf", "svg"]:
            fig.savefig(stem.with_suffix("."+extension), dpi=300)
        plt.close(fig)

def verify_originals():
    before = json.loads((ROOT / "ORIGINAL_FILES_MANIFEST.json").read_text())
    rows = []
    for name, info in before.items():
        h = hashlib.sha256()
        with open(name, "rb") as source:
            for block in iter(lambda: source.read(8*1024*1024), b""):
                h.update(block)
        unchanged = h.hexdigest() == info["sha256"] and Path(name).stat().st_size == info["bytes"]
        assert unchanged, f"Original file changed: {name}"
        rows.append({"PATH": name, "UNCHANGED": unchanged, "SHA256": h.hexdigest()})
    save_csv(pd.DataFrame(rows), ROOT / "validation" / "ORIGINAL_FILES_UNCHANGED.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, help="Reuse a prepared window table")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.windows is not None:
        selected = pd.read_csv(args.windows)
    else:
        assert ENDPOINT.is_file(), "Run compute_endpoints.py or provide --windows"
        for folder in (WINDOW_DIR, ROOT / "validation"):
            folder.mkdir(parents=True, exist_ok=True)
        selected = make_windows()
        verify_originals()
    BOOT_DIR = args.output_dir / "bootstrap"
    BOOT_DIR.mkdir(parents=True, exist_ok=True)
    stats = cluster_bootstrap(selected)
    rw = stats.loc[stats.INTENSITY_GROUP.eq("RW")].copy()
    for name, output_name in (
        ("OBSERVED_MEAN", "MEAN_1E9_KG_S"),
        ("BOOTSTRAP_CI_LOWER", "CI95_LOWER_1E9_KG_S"),
        ("BOOTSTRAP_CI_UPPER", "CI95_UPPER_1E9_KG_S"),
    ):
        rw[output_name] = rw[name] / 1e9
    save_csv(rw, args.output_dir / "RW_COMPARISON_SUMMARY.csv")
    print("Rebuilt the 200-km and 500-km regional mass-flux statistics.")
