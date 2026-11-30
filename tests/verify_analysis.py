#!/usr/bin/env python3
"""Check the unified analysis scripts against the original scripts' saved output.

NEW CODE (not part of CODE-AE).

The original `mann_whitney_b_vs_<letter>_detail.py` scripts wrote their results
to CSV in the working-tree root. This compares those CSVs against what
`analysis/compare_cellline_auroc.py --filtered` produces now.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from shortcut_mitigation import archive  # noqa: E402
LEGACY_ROOT = archive.require()

CASES = [("blood_dup30_cw", "j"), ("blood_dup40_cw", "k"), ("blood_cw_only", "m")]


def main():
    out_dir = REPO / "analysis_output" / "cellline"
    # The comparison reads the archived runs, which `archive.require()` located;
    # without this it would look under the repository's own runs/ instead.
    env = {**os.environ, "CODEAE_RESULTS_ROOT": str(LEGACY_ROOT)}
    subprocess.run(
        [sys.executable, str(REPO / "analysis" / "compare_cellline_auroc.py"),
         "--model", "all", "--filtered", "--no-plots"],
        cwd=REPO, check=True, stdout=subprocess.DEVNULL, env=env)

    new_all = pd.read_csv(out_dir / "cellline_details_filtered.csv")
    ok = True

    for model_key, letter in CASES:
        legacy_path = LEGACY_ROOT / f"mannwhitney_model_comparison_results_b_vs_{letter}_filtered.csv"
        if not legacy_path.exists():
            print(f"  skip {model_key}: no legacy CSV at {legacy_path}")
            continue

        old = pd.read_csv(legacy_path).rename(columns={
            "Drug": "drug", "Cancer_Type": "cancer_type",
            "welch_p_value": "welch_p"})
        new = new_all[new_all.model == model_key].rename(
            columns={"welch_p_two_sided": "welch_p"})

        merged = old.merge(new, on=["drug", "cancer_type"], suffixes=("_leg", "_new"))
        if len(merged) != len(old):
            print(f"  {model_key}: MISMATCH -- matched {len(merged)} of {len(old)} rows")
            ok = False
            continue

        worst = 0.0
        for col in ["old_mean", "new_mean", "welch_p", "cohens_d"]:
            worst = max(worst, float(np.abs(merged[f"{col}_leg"] - merged[f"{col}_new"]).max()))
        status = "OK" if worst < 1e-9 else "MISMATCH"
        ok &= worst < 1e-9
        print(f"  {model_key:18s} ({len(merged)} rows)  max|diff| = {worst:.3e}  {status}")

    print("\nRESULT:", "analysis output reproduces the originals" if ok else "MISMATCHES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
