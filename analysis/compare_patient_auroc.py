#!/usr/bin/env python3
"""Compare a proposed model against the CODE-AE baseline on patient cohorts.

NEW CODE (not part of CODE-AE).
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from results_io import PATIENT_COHORTS, default_results_root, load_patient_auroc
from stats_utils import (
    OUTCOME_LABELS, OUTCOME_ORDER, classify_outcome, compare_auroc_groups,
    significance_marker,
)

from results_io import ARCHIVE_PATIENT_SUMMARY, PATIENT_SUMMARY

from shortcut_mitigation.model_registry import BASELINE_KEY, MODELS, get


def analyse_model(model, results_root, baseline_key=BASELINE_KEY,
                  summary_file=PATIENT_SUMMARY):
    """One row per cohort, comparing `model` against the baseline.

    Exclude Blood trains on its own re-standardised matrix (see
    ModelConfig.feature_root) but its results sit in the same tree as the rest,
    so one root serves every model.
    """
    rows = []
    for cohort, label in PATIENT_COHORTS.items():
        baseline = load_patient_auroc(baseline_key, cohort, results_root,
                                      filename=summary_file)
        proposed = load_patient_auroc(model.key, cohort, results_root,
                                      filename=summary_file)
        stats = compare_auroc_groups(baseline, proposed)
        if stats is None:
            print(f"  skipping {cohort}: no data")
            continue
        stats.update({
            "model": model.key,
            "model_display": model.display_name,
            "cohort": cohort,
            "cohort_label": label,
            "outcome": classify_outcome(stats["mean_diff"], stats["welch_p_two_sided"]),
            "welch_marker": significance_marker(stats["welch_p_two_sided"]),
        })
        rows.append(stats)
    return pd.DataFrame(rows)


def summarise(details):
    """Percentage of cohorts in each Table 6 category, plus the net score."""
    counts = details["outcome"].value_counts()
    total = len(details)
    summary = {"model": details["model"].iloc[0],
               "model_display": details["model_display"].iloc[0],
               "n_cohorts": total}
    for outcome in OUTCOME_ORDER:
        summary[f"{outcome}_pct"] = 100.0 * counts.get(outcome, 0) / total if total else 0.0
    summary["net_improvement_pct"] = (
        summary["sig_improved_pct"] - summary["sig_worsened_pct"])
    return summary


def plot_model(details, model, output_dir):
    """Bar chart of mean AUROC per cohort plus a Cohen's d panel (Figure 3)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    details = details.sort_values("cohort_label")
    x = np.arange(len(details))
    width = 0.38

    fig, (ax_auc, ax_d) = plt.subplots(1, 2, figsize=(16, 6))

    ax_auc.bar(x - width / 2, details["old_mean"], width, yerr=details["old_std"],
               capsize=3, label="Original CODE-AE", color="#4C79B0")
    ax_auc.bar(x + width / 2, details["new_mean"], width, yerr=details["new_std"],
               capsize=3, label=model.display_name, color="#C44E52")
    for i, marker in enumerate(details["welch_marker"]):
        if marker != "n.s.":
            top = max(details["old_mean"].iloc[i] + details["old_std"].iloc[i],
                      details["new_mean"].iloc[i] + details["new_std"].iloc[i])
            ax_auc.text(i, top + 0.02, marker, ha="center", fontsize=13)
    ax_auc.set_xticks(x)
    ax_auc.set_xticklabels(details["cohort_label"], rotation=45, ha="right")
    ax_auc.set_ylabel("Mean AUROC")
    ax_auc.set_title(f"Mean AUROC by cohort\nWelch's t-test: * p<0.05, ** p<0.01, *** p<0.001")
    ax_auc.legend()

    colors = ["#2E8B57" if d > 0 else "#C0392B" for d in details["cohens_d"]]
    alphas = [1.0 if m != "n.s." else 0.45 for m in details["welch_marker"]]
    for i, (d, color, alpha) in enumerate(zip(details["cohens_d"], colors, alphas)):
        ax_d.barh(i, d, color=color, alpha=alpha)
    for threshold, style in [(0.2, ":"), (0.5, "--"), (0.8, "-.")]:
        for sign in (1, -1):
            ax_d.axvline(sign * threshold, color="grey", linestyle=style, linewidth=0.8)
    ax_d.axvline(0, color="black", linewidth=0.8)
    ax_d.set_yticks(x)
    ax_d.set_yticklabels(details["cohort_label"])
    ax_d.set_xlabel("Cohen's d  (positive = proposed model better)")
    ax_d.set_title("Effect size")

    fig.suptitle(f"{model.display_name} vs Original CODE-AE", fontsize=15)
    fig.tight_layout()
    path = output_dir / f"patient_auroc_{model.key}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all",
                        help=f"model key or 'all'. one of {sorted(MODELS)}")
    parser.add_argument("--results-root", default=None,
                        help="root of the per-run results tree")
    parser.add_argument("--output-dir", default="analysis_output/patient")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--archive", action="store_true",
                        help="read the archived runs, which hold the published "
                             "pipeline's output under its original file name. "
                             "Use with --results-root pointing at the archive; "
                             "this is how the manuscript's Table 6 is "
                             "reproduced and compared against a fresh run.")
    args = parser.parse_args()

    results_root = Path(args.results_root or default_results_root())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"results root: {results_root}")

    if args.model == "all":
        models = [m for k, m in MODELS.items() if k != BASELINE_KEY]
    else:
        models = [get(args.model)]

    all_details, all_summaries = [], []
    for model in models:
        print(f"\n=== {model.display_name} ===")
        details = analyse_model(model, results_root,
                                summary_file=(ARCHIVE_PATIENT_SUMMARY if args.archive
                                              else PATIENT_SUMMARY))
        if details.empty:
            print("  no results found; skipping")
            continue
        all_details.append(details)
        all_summaries.append(summarise(details))
        if not args.no_plots:
            plot_model(details, model, output_dir)

    if not all_details:
        raise SystemExit("No results found. Check --results-root.")

    details_df = pd.concat(all_details, ignore_index=True)
    summary_df = pd.DataFrame(all_summaries)

    details_path = output_dir / "patient_cohort_details.csv"
    summary_path = output_dir / "patient_cohort_summary.csv"
    details_df.to_csv(details_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 78)
    print("Table 6 - change in prediction performance across patient datasets (%)")
    print("=" * 78)
    header = f"{'Model':38s}" + "".join(f"{OUTCOME_LABELS[o]:>16s}" for o in OUTCOME_ORDER) + f"{'Net':>8s}"
    print(header)
    for _, row in summary_df.iterrows():
        line = f"{row['model_display']:38s}"
        line += "".join(f"{row[f'{o}_pct']:>15.1f}%" for o in OUTCOME_ORDER)
        line += f"{row['net_improvement_pct']:>+7.1f}%"
        print(line)
    print(f"\nwrote {details_path}\nwrote {summary_path}")


if __name__ == "__main__":
    main()
