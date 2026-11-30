#!/usr/bin/env python3
"""The pipeline's rank_ensemble mode against the analysis that produced Fig. 5.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "external_methods" / "vaen"))

DEFAULT_RUN = (REPO / "external_runs" / "vaen_baseline" /
               "vaen_output_epochs200_baseline")
# in units of 1/(n_responders * n_non_responders); see the module docstring
TOLERANCE_PAIRS = 1.0


def pipeline_aurocs(run_dir, drug):
    """Score the drug's cohorts through the pipeline in ensemble mode."""
    from run_vaen_cb import DATA_PATHS, DRUG_FILES
    from vaen_model_cb import VAENPipelineFast, evaluate_on_geo_data

    pipeline = VAENPipelineFast(output_dir=str(run_dir), prediction="rank_ensemble")
    pipeline.load_models(prefix="vaen")
    # load_models restores the mode the run was trained under, which for an
    # archived run is 'best'; this test is about the other mode.
    pipeline.prediction = "rank_ensemble"

    expression = pipeline.load_and_preprocess_expression(DATA_PATHS["ccle_expression"])
    table = pd.read_csv(os.path.join(DATA_PATHS["gdsc_drug_dir"], DRUG_FILES[drug]))
    table["AUC"] = -table["AUC"]          # the runs' convention

    pipeline.train_drug_model(expression, table, drug, sample_col="ModelID",
                              response_col="AUC",
                              disease_col="OncotreePrimaryDisease", n_folds=10)
    return evaluate_on_geo_data(
        pipeline, os.path.join(DATA_PATHS["geo_test_dir"], drug), drug)


def analysis_aurocs(run_dir, drug):
    """The same quantity from analysis/vaen_ensemble_prediction.py."""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as handle:
        out = handle.name
    subprocess.run([sys.executable,
                    str(REPO / "analysis" / "vaen_ensemble_prediction.py"),
                    "--run", str(run_dir), "--drug", drug,
                    "--n-jobs", "8", "--output", out], check=True)
    frame = pd.read_csv(out)
    os.unlink(out)
    return {row.cohort: row.ensemble_rank for row in frame.itertuples()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    ap.add_argument("--drug", default="Cisplatin")
    ap.add_argument("--tolerance-pairs", type=float, default=TOLERANCE_PAIRS,
                    help="how many sample pairs the two paths may order "
                         "differently (default: 1)")
    args = ap.parse_args()

    if not os.path.isdir(args.run):
        raise SystemExit(f"no finished run at {args.run}")

    print(f"run   {args.run}\ndrug  {args.drug}\n")
    through_analysis = analysis_aurocs(args.run, args.drug)
    results = pipeline_aurocs(args.run, args.drug)

    print(f"\n  cohort                      pipeline   analysis   difference"
          f"   in pairs")
    worst, failures, compared = 0.0, [], 0
    for row in results.itertuples():
        if row.cohort not in through_analysis:
            continue
        a, b = row.auc_roc, through_analysis[row.cohort]
        if np.isnan(a) and np.isnan(b):
            continue
        compared += 1
        # the smallest difference this cohort's AUROC can express
        step = 1.0 / (row.n_responders * row.n_non_responders)
        difference = abs(a - b)
        pairs = difference / step
        worst = max(worst, pairs)
        if pairs > args.tolerance_pairs:
            failures.append(row.cohort)
        print(f"  {row.cohort:<26}{a:.6f}   {b:.6f}   {difference:.2e}"
              f"   {pairs:5.2f}"
              f"{'   MISMATCH' if pairs > args.tolerance_pairs else ''}")

    if not compared:
        raise SystemExit("the two paths scored no cohort in common")
    print(f"\n  {compared} cohorts, largest disagreement {worst:.2f} sample "
          f"pairs, allowed {args.tolerance_pairs:.0f}")
    if failures:
        raise SystemExit(f"FAIL: {len(failures)} cohort(s) disagree by more "
                         f"than {args.tolerance_pairs:.0f} pair(s): "
                         + ", ".join(failures))
    print("PASS: the pipeline's rank_ensemble matches the analysis it is "
          "checked against, to within tie-breaking")


if __name__ == "__main__":
    main()
