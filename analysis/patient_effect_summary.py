#!/usr/bin/env python3
"""Model comparison on patient cohorts using continuous measures.

NEW CODE (not part of CODE-AE).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.dont_write_bytecode = True

from results_io import (PATIENT_SUMMARY, PATIENT_COHORTS, find_cohort_dir,  # noqa: E402
                        run_directories, scores_dir)
from stats_utils import cohens_d  # noqa: E402

from shortcut_mitigation.model_registry import BASELINE_KEY, MODELS  # noqa: E402


def cohort_values(root, model_key, cohort, summary_name):
    """All 25 fold AUROCs (5 seeds x 5 folds) for one model and cohort.

    `run_directories` handles both layouts -- this repository's
    <model>/seed_<n>/ and the archive's <letter><1-5>/ -- so the same call works
    against either.
    """
    values = []
    for run_dir in run_directories(model_key, root):
        cohort_dir = find_cohort_dir(scores_dir(run_dir) / "ctr_db", cohort)
        if cohort_dir is None:
            continue
        path = os.path.join(str(cohort_dir), summary_name)
        if not os.path.exists(path):
            continue
        frame = pd.read_csv(path, index_col=0)
        values += [float(frame.loc[f"Classifier_{i}", "AUROC"])
                   for i in range(5) if f"Classifier_{i}" in frame.index]
    return values


def summarise(root, model_key, summary_name):
    per_cohort = []
    for cohort in PATIENT_COHORTS:
        base = cohort_values(root, BASELINE_KEY, cohort, summary_name)
        prop = cohort_values(root, model_key, cohort, summary_name)
        if not base or not prop:
            continue
        per_cohort.append({
            "cohort": cohort,
            "baseline": float(np.mean(base)),
            "proposed": float(np.mean(prop)),
            "diff": float(np.mean(prop) - np.mean(base)),
            "cohens_d": cohens_d(base, prop),
        })
    if not per_cohort:
        return None
    frame = pd.DataFrame(per_cohort)
    diffs = frame["diff"].values
    n = len(diffs)
    # Paired CI over cohorts: each cohort is one observation of the difference.
    half = (student_t.ppf(0.975, n - 1) * diffs.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return {
        "n_cohorts": n,
        "baseline_mean_auroc": frame["baseline"].mean(),
        "proposed_mean_auroc": frame["proposed"].mean(),
        "mean_diff": diffs.mean(),
        "ci_low": diffs.mean() - half,
        "ci_high": diffs.mean() + half,
        "mean_cohens_d": frame["cohens_d"].mean(),
        "cohorts_improved": int((diffs > 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--summary-name", default=PATIENT_SUMMARY,
                        help="summary file to read; the archived runs use "
                             "auroc_summary.csv")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    rows = []
    for key, model in MODELS.items():
        if key == BASELINE_KEY:
            continue
        result = summarise(args.results_root, key, args.summary_name)
        if result:
            rows.append({"model": key, "model_display": model.display_name, **result})

    if not rows:
        raise SystemExit(
            f"no patient results under {args.results_root}.\n"
            f"Check --results-root and --summary-name.")
    table = pd.DataFrame(rows).sort_values("mean_diff", ascending=False)
    print(f"  {'Model':38s}{'baseline':>9s}{'proposed':>9s}{'diff':>8s}"
          f"{'95% CI':>18s}{'d':>7s}{'better':>7s}")
    print("  " + "-" * 98)
    for _, r in table.iterrows():
        ci = f"[{r.ci_low:+.3f},{r.ci_high:+.3f}]"
        print(f"  {r.model_display:38s}{r.baseline_mean_auroc:9.4f}"
              f"{r.proposed_mean_auroc:9.4f}{r.mean_diff:+8.4f}{ci:>18s}"
              f"{r.mean_cohens_d:+7.2f}{r.cohorts_improved:4d}/11")
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        table.to_csv(args.output, index=False)
        print(f"\n  wrote {args.output}")


if __name__ == "__main__":
    main()
