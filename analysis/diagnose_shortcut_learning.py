#!/usr/bin/env python3
"""Evidence that the original CODE-AE relies on a hematological shortcut.

NEW CODE (not part of CODE-AE).
"""

import argparse
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from results_io import (CELLLINE_DRUGS, default_results_root, run_directories,
                        scores_dir)

from shortcut_mitigation.model_registry import BASELINE_KEY, DRUG_FULL_NAMES

HEMATOLOGIC_KEYWORDS = ("leukemia", "lymphoma", "myeloma")
PANCANCER_LABEL = "Pan-Cancer"
N_CLASSIFIERS = 5


def is_hematologic(cancer_name):
    name = str(cancer_name).lower()
    return any(keyword in name for keyword in HEMATOLOGIC_KEYWORDS)


def _cancer_from_filename(path, classifier):
    """Handle both `prediction_results_<cancer>_<clf>.csv` and `..._<clf>_<cancer>.csv`."""
    stem = os.path.basename(path)[len("prediction_results_"):-len(".csv")]
    stem = re.sub(rf"^{classifier}_", "", stem)
    stem = re.sub(rf"_{classifier}$", "", stem)
    return stem


def table3_pancancer_gap(results_root, model_key):
    """Pan-cancer AUROC vs the mean per-cancer-type AUROC (Welch's t-test)."""
    rows = []
    for drug in CELLLINE_DRUGS:
        pancancer, per_type_means = [], []
        for run_dir in run_directories(model_key, results_root):
            path = (scores_dir(run_dir) / f"prediction_results_{drug}"
                    / f"auc_summary_all_cancers_{drug}.csv")
            if not path.exists():
                continue
            df = pd.read_csv(path)
            for classifier in range(N_CLASSIFIERS):
                sub = df[df["Classifier"] == classifier]
                if sub.empty:
                    continue
                pan = sub[sub["Cancer_Type"].astype(str).str.contains(PANCANCER_LABEL, case=False)]
                specific = sub[~sub["Cancer_Type"].astype(str).str.contains(PANCANCER_LABEL, case=False)]
                if pan.empty or specific.empty:
                    continue
                pancancer.append(float(pan["AUC"].iloc[0]))
                # AUC is NaN where a cancer type has only one class present
                # (e.g. myeloma is 100% responder for 5-FU, so AUROC is
                # undefined there). Those types are excluded from both the mean
                # and the reported count, matching the manuscript's n.
                usable = specific.dropna(subset=["AUC"])
                if usable.empty:
                    continue
                per_type_means.append(float(usable["AUC"].mean()))
                n_types = usable["Cancer_Type"].nunique()

        if not pancancer:
            continue
        t_stat, p_value = stats.ttest_ind(pancancer, per_type_means, equal_var=False)
        rows.append({
            "drug": DRUG_FULL_NAMES[drug],
            "pancancer_auroc_mean": np.mean(pancancer),
            "pancancer_auroc_std": np.std(pancancer, ddof=1),
            "cancer_type_auroc_mean": np.mean(per_type_means),
            "cancer_type_auroc_std": np.std(per_type_means, ddof=1),
            "n_cancer_types": n_types,
            "difference": np.mean(pancancer) - np.mean(per_type_means),
            "welch_t": t_stat,
            "welch_p": p_value,
        })
    return pd.DataFrame(rows)


def table4_score_separation(results_root, model_key):
    """How many of the 25 predictors score hematological cell lines higher."""
    rows, details = [], []
    for drug in CELLLINE_DRUGS:
        significant, total = 0, 0
        for run_dir in run_directories(model_key, results_root):
            base = scores_dir(run_dir) / f"prediction_results_{drug}"
            for classifier in range(N_CLASSIFIERS):
                files = glob.glob(str(base / f"prediction_results_*_{classifier}.csv"))
                if not files:
                    continue
                blood, solid = [], []
                for path in files:
                    cancer = _cancer_from_filename(path, classifier)
                    try:
                        scores = pd.read_csv(path)["Predicted_Score"].values
                    except (KeyError, pd.errors.EmptyDataError):
                        continue
                    (blood if is_hematologic(cancer) else solid).extend(scores)
                if not blood or not solid:
                    continue
                # One-sided: are hematological scores stochastically larger?
                _, p_value = stats.mannwhitneyu(blood, solid, alternative="greater")
                total += 1
                significant += int(p_value < 0.05)
                details.append({"drug": drug, "run": run_dir.name,
                                "classifier": classifier, "p_value": p_value})
        if total:
            rows.append({
                "drug": DRUG_FULL_NAMES[drug],
                "n_predictors": total,
                "n_significant": significant,
                "proportion_pct": 100.0 * significant / total,
            })
    return pd.DataFrame(rows), pd.DataFrame(details)


def table5_responder_ratio(results_root, model_key):
    """Responder rate among hematological vs solid cell lines (Fisher's exact)."""
    rows, details = [], []
    for drug in CELLLINE_DRUGS:
        blood, solid = [], []
        # Labels are identical across seeds and folds; one run/classifier suffices.
        for run_dir in run_directories(model_key, results_root):
            base = scores_dir(run_dir) / f"prediction_results_{drug}"
            files = glob.glob(str(base / "prediction_results_*_0.csv"))
            if not files:
                continue
            for path in files:
                cancer = _cancer_from_filename(path, 0)
                try:
                    labels = pd.read_csv(path)["True_Label"].values
                except (KeyError, pd.errors.EmptyDataError):
                    continue
                details.append({
                    "drug": drug, "cancer_type": cancer,
                    "group": "Hematological" if is_hematologic(cancer) else "Solid",
                    "n_total": len(labels),
                    "n_responder": int((labels == 1).sum()),
                    "responder_pct": 100.0 * (labels == 1).mean() if len(labels) else 0.0,
                })
                (blood if is_hematologic(cancer) else solid).extend(labels)
            break  # labels do not vary by seed

        if not blood or not solid:
            continue
        blood, solid = np.array(blood), np.array(solid)
        table = [[int((blood == 1).sum()), int((blood == 0).sum())],
                 [int((solid == 1).sum()), int((solid == 0).sum())]]
        _, p_value = stats.fisher_exact(table)
        rows.append({
            "drug": DRUG_FULL_NAMES[drug],
            "hematological_pct": 100.0 * (blood == 1).mean(),
            "solid_pct": 100.0 * (solid == 1).mean(),
            "difference_pct": 100.0 * ((blood == 1).mean() - (solid == 1).mean()),
            "fisher_p": p_value,
        })
    return pd.DataFrame(rows), pd.DataFrame(details)


def _show(title, df, float_fmt="%.3f"):
    print(f"\n{'='*80}\n{title}\n{'='*80}")
    print(df.to_string(index=False, float_format=lambda v: float_fmt % v) if not df.empty
          else "  (no data)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=BASELINE_KEY,
                        help="model to diagnose (default: the original CODE-AE baseline)")
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--output-dir", default="analysis_output/diagnosis")
    args = parser.parse_args()

    results_root = Path(args.results_root or default_results_root())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"results root: {results_root}\nmodel: {args.model}")

    t3 = table3_pancancer_gap(results_root, args.model)
    t4, t4_detail = table4_score_separation(results_root, args.model)
    t5, t5_detail = table5_responder_ratio(results_root, args.model)

    _show("Table 3 - pan-cancer vs cancer-type-specific AUROC", t3)
    _show("Table 4 - predictors scoring hematological cancers significantly higher", t4, "%.1f")
    _show("Table 5 - responder proportion, hematological vs solid", t5, "%.1f")

    for name, df in [("table3_pancancer_gap", t3),
                     ("table4_score_separation", t4),
                     ("table4_score_separation_detail", t4_detail),
                     ("table5_responder_ratio", t5),
                     ("table5_responder_ratio_detail", t5_detail)]:
        if not df.empty:
            path = output_dir / f"{name}.csv"
            df.to_csv(path, index=False)
            print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
