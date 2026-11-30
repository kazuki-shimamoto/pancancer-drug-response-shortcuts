#!/usr/bin/env python3
"""Compare Exclude Blood trained on the two different feature matrices.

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

from results_io import PATIENT_COHORTS, find_cohort_dir, scores_dir  # noqa: E402

from shortcut_mitigation import archive
from shortcut_mitigation.model_registry import SEEDS  # noqa: E402

ARCHIVE = archive.require()


def mean_auroc(base_dir):
    """Mean AUROC over the 11 cohorts for one run directory."""
    per_cohort = []
    for cohort in PATIENT_COHORTS:
        cohort_dir = find_cohort_dir(base_dir, cohort)
        if cohort_dir is None:
            continue
        path = os.path.join(str(cohort_dir), "auroc_summary.csv")
        if not os.path.exists(path):
            continue
        frame = pd.read_csv(path, index_col=0)
        vals = [float(frame.loc[f"Classifier_{i}", "AUROC"])
                for i in range(5) if f"Classifier_{i}" in frame.index]
        if vals:
            per_cohort.append(np.mean(vals))
    return np.mean(per_cohort) if per_cohort else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh-root", default="runs_best_patient",
                        help="patient results for the re-trained runs")
    args = parser.parse_args()

    print(f"  {'seed':6s}{'archive a':>12s}{'archive b':>12s}{'fresh excl':>12s}"
          f"{'fresh orig':>12s}")
    print("  " + "-" * 56)
    rows = []
    for index, seed in enumerate(SEEDS, start=1):
        arch_a = mean_auroc(f"{ARCHIVE}/a{index}/data/my_dat/ctr_db")
        arch_b = mean_auroc(f"{ARCHIVE}/b{index}/data/my_dat/ctr_db")
        new_a = mean_auroc(str(scores_dir(
            f"{args.fresh_root}/exclude_blood/seed_{seed}") / "ctr_db"))
        new_b = mean_auroc(str(scores_dir(
            f"{args.fresh_root}/original/seed_{seed}") / "ctr_db"))
        rows.append((arch_a, arch_b, new_a, new_b))
        print(f"  {seed:<6d}{arch_a:12.4f}{arch_b:12.4f}{new_a:12.4f}{new_b:12.4f}")

    values = np.array(rows)
    print("  " + "-" * 56)
    print(f"  {'mean':6s}" + "".join(f"{values[:, i].mean():12.4f}" for i in range(4)))
    print()
    print(f"  archive: excl - orig = {values[:, 0].mean() - values[:, 1].mean():+.4f}"
          "   (feature matrix with hematological samples already removed)")
    print(f"  fresh  : excl - orig = {values[:, 2].mean() - values[:, 3].mean():+.4f}"
          "   (full matrix, removal done at load time)")


if __name__ == "__main__":
    main()
