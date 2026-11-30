#!/usr/bin/env python3
"""How stable is Table 6 across random seeds?

NEW CODE (not part of CODE-AE).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.dont_write_bytecode = True

from results_io import (PATIENT_SUMMARY, PATIENT_COHORTS, find_cohort_dir,  # noqa: E402
                        run_directories, scores_dir)
from stats_utils import classify_outcome, compare_auroc_groups  # noqa: E402

from shortcut_mitigation.model_registry import BASELINE_KEY, MODELS, SEEDS  # noqa: E402


def cohort_auroc(root, model_key, seed, cohort, summary_name):
    """The five fold AUROCs for one (model, seed, cohort).

    `run_directories` resolves both layouts -- this repository's
    <model>/seed_<n>/ and the archive's <letter><1-5>/ -- so this works against
    either; the seed's position in SEEDS picks the directory.
    """
    runs = run_directories(model_key, root)
    base = scores_dir(runs[list(SEEDS).index(seed)]) / "ctr_db"
    cohort_dir = find_cohort_dir(base, cohort)
    if cohort_dir is None:
        return []
    path = os.path.join(str(cohort_dir), summary_name)
    if not os.path.exists(path):
        return []
    frame = pd.read_csv(path, index_col=0)
    return [float(frame.loc[f"Classifier_{i}", "AUROC"])
            for i in range(5) if f"Classifier_{i}" in frame.index]


def net_for_seed(root, model_key, seed, summary_name):
    """Table 6's net improvement, computed from a single seed."""
    improved = worsened = counted = 0
    for cohort in PATIENT_COHORTS:
        base = cohort_auroc(root, BASELINE_KEY, seed, cohort, summary_name)
        prop = cohort_auroc(root, model_key, seed, cohort, summary_name)
        stats = compare_auroc_groups(base, prop)
        if stats is None:
            continue
        counted += 1
        outcome = classify_outcome(stats["mean_diff"], stats["welch_p_two_sided"])
        improved += outcome == "sig_improved"
        worsened += outcome == "sig_worsened"
    if not counted:
        return None
    return 100.0 * (improved - worsened) / counted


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
        per_seed = [net_for_seed(args.results_root, key, seed, args.summary_name)
                    for seed in SEEDS]
        values = [v for v in per_seed if v is not None]
        if not values:
            continue
        rows.append({
            "model": key, "model_display": model.display_name,
            **{f"seed_{s}": v for s, v in zip(SEEDS, per_seed)},
            "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "min": min(values), "max": max(values), "range": max(values) - min(values),
        })

    if not rows:
        raise SystemExit(
            f"no patient results under {args.results_root}.\n"
            f"Check --results-root and --summary-name.")
    table = pd.DataFrame(rows)
    print(f"  {'Model':38s}" + "".join(f"{f'seed{s}':>8s}" for s in SEEDS)
          + f"{'mean':>8s}{'sd':>7s}{'range':>7s}")
    print("  " + "-" * 100)
    for _, r in table.iterrows():
        line = f"  {r.model_display:38s}"
        line += "".join(f"{r[f'seed_{s}']:+8.1f}" for s in SEEDS)
        line += f"{r['mean']:+8.1f}{r['sd']:7.1f}{r['range']:7.1f}"
        print(line)
    print(f"\n  median across-seed range (max - min): "
          f"{table['range'].median():.1f} points")

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        table.to_csv(args.output, index=False)
        print(f"  wrote {args.output}")


if __name__ == "__main__":
    main()
