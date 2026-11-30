#!/usr/bin/env python3
"""Compare a proposed model against the CODE-AE baseline on cell-line data.

NEW CODE (not part of CODE-AE).
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from results_io import CELLLINE_DRUGS, default_results_root, load_cellline_auc
from stats_utils import (
    OUTCOME_LABELS, OUTCOME_ORDER, classify_outcome, compare_auroc_groups,
    significance_marker,
)

from shortcut_mitigation.model_registry import BASELINE_KEY, MODELS, get

MIN_N_TOTAL = 30
EXCLUDED_CANCER_TYPES = {"Leukemia", "Lymphoma"}
PANCANCER_LABEL = "Pan-Cancer"


def _auc_column(df):
    for candidate in ("AUC", "AUROC", "auc", "auroc"):
        if candidate in df.columns:
            return candidate
    raise KeyError(f"no AUC column in {list(df.columns)}")


def _cancer_column(df):
    for candidate in ("Cancer_Type", "CancerType", "Cancer", "cancer_type"):
        if candidate in df.columns:
            return candidate
    raise KeyError(f"no cancer-type column in {list(df.columns)}")


def valid_cancer_types(df, cancer_col, filtered):
    """Cancer types surviving the `--filtered` criteria."""
    types = set(df[cancer_col].dropna().unique())
    if not filtered:
        return types
    types = {t for t in types
             if t not in EXCLUDED_CANCER_TYPES and PANCANCER_LABEL.lower() not in str(t).lower()}
    if "N_Total" in df.columns:
        big_enough = df.groupby(cancer_col)["N_Total"].max()
        types &= set(big_enough.index[big_enough >= MIN_N_TOTAL])
    return types


def analyse_model(model, results_root, filtered, baseline_key=BASELINE_KEY):
    """One row per (drug, cancer type)."""
    rows = []
    for drug in CELLLINE_DRUGS:
        baseline_df = load_cellline_auc(baseline_key, drug, results_root)
        proposed_df = load_cellline_auc(model.key, drug, results_root)
        if baseline_df is None or proposed_df is None:
            continue

        cancer_col = _cancer_column(baseline_df)
        auc_col = _auc_column(baseline_df)
        keep = (valid_cancer_types(baseline_df, cancer_col, filtered)
                & valid_cancer_types(proposed_df, cancer_col, filtered))

        for cancer_type in sorted(keep):
            old = baseline_df.loc[baseline_df[cancer_col] == cancer_type, auc_col].dropna().values
            new = proposed_df.loc[proposed_df[cancer_col] == cancer_type, auc_col].dropna().values
            stats = compare_auroc_groups(old, new)
            if stats is None:
                continue
            stats.update({
                "model": model.key,
                "model_display": model.display_name,
                "drug": drug,
                "cancer_type": cancer_type,
                "outcome": classify_outcome(stats["mean_diff"], stats["welch_p_two_sided"]),
                "welch_marker": significance_marker(stats["welch_p_two_sided"]),
            })
            rows.append(stats)
    return pd.DataFrame(rows)


def summarise(details):
    counts = details["outcome"].value_counts()
    total = len(details)
    summary = {"model": details["model"].iloc[0],
               "model_display": details["model_display"].iloc[0],
               "n_comparisons": total}
    for outcome in OUTCOME_ORDER:
        summary[f"{outcome}_pct"] = 100.0 * counts.get(outcome, 0) / total if total else 0.0
    summary["net_improvement_pct"] = summary["sig_improved_pct"] - summary["sig_worsened_pct"]
    summary["mean_auc_diff"] = details["mean_diff"].mean()
    return summary


def plot_effect_heatmap(details, model, output_dir):
    """Cohen's d per (drug, cancer type)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    pivot = details.pivot_table(index="cancer_type", columns="drug",
                                values="cohens_d", aggfunc="mean")
    if pivot.empty:
        return
    fig, ax = plt.subplots(figsize=(1.4 * len(pivot.columns) + 4, 0.42 * len(pivot) + 3))
    sns.heatmap(pivot, cmap="RdBu_r", center=0, annot=True, fmt=".2f",
                linewidths=0.5, cbar_kws={"label": "Cohen's d"}, ax=ax)
    ax.set_title(f"{model.display_name} vs Original CODE-AE\n"
                 f"Cohen's d by drug and cancer type (positive = proposed better)")
    fig.tight_layout()
    path = output_dir / f"cellline_cohens_d_{model.key}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all",
                        help=f"model key or 'all'. one of {sorted(MODELS)}")
    parser.add_argument("--filtered", action="store_true",
                        help="apply the manuscript's filters (equivalent to the old *_detail scripts)")
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--output-dir", default="analysis_output/cellline")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    results_root = Path(args.results_root or default_results_root())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"results root: {results_root}")
    print(f"filters: {'ON (N>=30, no Pan-Cancer, no Leukemia/Lymphoma)' if args.filtered else 'OFF'}")

    models = ([m for k, m in MODELS.items() if k != BASELINE_KEY]
              if args.model == "all" else [get(args.model)])

    all_details, all_summaries = [], []
    for model in models:
        print(f"\n=== {model.display_name} ===")
        details = analyse_model(model, results_root, args.filtered)
        if details.empty:
            print("  no results found; skipping")
            continue
        all_details.append(details)
        all_summaries.append(summarise(details))
        print(f"  {len(details)} (drug, cancer type) comparisons")
        if not args.no_plots:
            plot_effect_heatmap(details, model, output_dir)

    if not all_details:
        raise SystemExit("No results found. Check --results-root.")

    suffix = "_filtered" if args.filtered else ""
    details_df = pd.concat(all_details, ignore_index=True)
    summary_df = pd.DataFrame(all_summaries)
    details_path = output_dir / f"cellline_details{suffix}.csv"
    summary_path = output_dir / f"cellline_summary{suffix}.csv"
    details_df.to_csv(details_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 88)
    print("Cell-line AUROC: change vs original CODE-AE, over (drug, cancer type) pairs")
    print("=" * 88)
    header = f"{'Model':38s}{'n':>5s}" + "".join(f"{OUTCOME_LABELS[o]:>16s}" for o in OUTCOME_ORDER)
    print(header)
    for _, row in summary_df.iterrows():
        line = f"{row['model_display']:38s}{int(row['n_comparisons']):>5d}"
        line += "".join(f"{row[f'{o}_pct']:>15.1f}%" for o in OUTCOME_ORDER)
        print(line)
    print(f"\nwrote {details_path}\nwrote {summary_path}")


if __name__ == "__main__":
    main()
