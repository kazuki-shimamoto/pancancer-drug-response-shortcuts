#!/usr/bin/env python3
"""Figure 5: VAEN with none of its hundred autoencoders discarded.

NEW CODE (not part of CODE-AE).

Reads the summaries under `VAEN_ENSEMBLE_DIR` (default
`analysis_output/vaen_ensemble/`).
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "external_methods"))
sys.path.insert(0, HERE)
from evaluation_set import EVALUATED_PAIRS  # noqa: E402
from make_replicate_figure import draw, stem_of  # noqa: E402

STUDY = os.environ.get("VAEN_ENSEMBLE_DIR",
                       os.path.join(REPO, "analysis_output", "vaen_ensemble"))
CONDITIONS = [("baseline", "Original"), ("exclude", "Exclude Blood"),
              ("oversample_r50", "Blood 50% Dup"),
              ("combined_r30", "Blood 30% Dup + CW"),
              ("combined_r40", "Blood 40% Dup + CW"), ("weight", "Blood CW Only")]


def collect(column="ensemble_rank", restrict_to_evaluated=True, runs=5):
    """{arm: {run: mean AUROC}}, over one set of pairs, and that set."""
    frames = []
    for run in range(1, runs + 1):
        for stem, label in CONDITIONS:
            path = os.path.join(STUDY, f"rep{run}_{stem}_summary.csv")
            if not os.path.exists(path):
                raise SystemExit(
                    f"missing {path}\n"
                    "Run scripts/run_vaen_ensemble_replicates.sh first, or point "
                    "VAEN_ENSEMBLE_DIR at the directory holding these summaries.")
            frame = pd.read_csv(path)
            frame["arm"], frame["run"] = label, run
            frames.append(frame)
    table = pd.concat(frames)
    # The pairs every arm and run reported an AUROC for, so both estimators
    # describe the same cohorts.
    pairs = set.intersection(*[set(zip(g.drug, g.cohort))
                               for _, g in table.groupby(["arm", "run"])])
    if restrict_to_evaluated:
        pairs &= EVALUATED_PAIRS
    else:
        # the pairs each run also reported under its own best-of-100 pick
        usable = table.dropna(subset=["reported"])
        pairs &= set.intersection(*[set(zip(g.drug, g.cohort))
                                    for _, g in usable.groupby(["arm", "run"])])
    table = table[[(d, c) in pairs for d, c in zip(table.drug, table.cohort)]]
    return table.groupby(["arm", "run"])[column].mean().unstack(), sorted(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="fig5_ensemble.png")
    ap.add_argument("--pairs", choices=["evaluated", "method"], default="evaluated",
                    help="which (drug, cohort) pairs to average over")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--no-title", action="store_true",
                    help="leave the title to the caption")
    args = ap.parse_args()

    data, pairs = collect(restrict_to_evaluated=args.pairs == "evaluated",
                          runs=args.runs)
    arms = [label for _, label in CONDITIONS]
    groups = [data.loc[arm].values for arm in arms]

    draw(groups, arms, "Mean AUROC Across All Cohorts (VAEN)",
         args.out, len(pairs), args.no_title)

    out_csv = stem_of(args.out) + ".csv"
    data.loc[arms].round(6).to_csv(out_csv)
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
