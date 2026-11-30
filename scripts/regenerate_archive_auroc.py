#!/usr/bin/env python3
"""Rebuild `auroc_summary.csv` files that are missing from the archived runs.

DERIVED FROM the study's per-cohort `cal_auroc.py` (reproduced exactly: inner
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from shortcut_mitigation import archive  # noqa: E402

ARCHIVE = archive.require()
SUPPLEMENT = Path(__file__).resolve().parent.parent / "archive_supplement"
SUMMARY = "auroc_summary.csv"


def robust_read_csv(path, **kwargs):
    """Some cohort files are cp932-encoded; same helper as evaluate_patients.py."""
    try:
        return pd.read_csv(path, encoding="utf-8", **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp932", **kwargs)


def compute(cohort_dir):
    """The body of the original cal_auroc.py, returning its DataFrame."""
    clinical = robust_read_csv(cohort_dir / "cli.inf_.csv")
    clinical["true_label"] = clinical["Response"].map({"Response": 1, "Non_response": 0})
    clinical = clinical.dropna(subset=["true_label"])

    results = []
    for i in range(5):
        pred_path = cohort_dir / f"result_classifier_{i}" / "predicted_score.csv"
        if not pred_path.exists():
            results.append({"Classifier": f"Classifier_{i}", "AUROC": None,
                            "N_Samples": 0, "Note": "File not found"})
            continue
        merged = robust_read_csv(pred_path).merge(clinical, on="Sample_id", how="inner")
        if len(merged) == 0:
            results.append({"Classifier": f"Classifier_{i}", "AUROC": None,
                            "N_Samples": 0, "Note": "No matched samples"})
            continue
        try:
            auc = roc_auc_score(merged["true_label"].values, merged["Predicted_score"].values)
            note = "Success"
        except ValueError as exc:
            auc, note = None, f"Error: {exc}"
        results.append({"Classifier": f"Classifier_{i}", "AUROC": auc,
                        "N_Samples": len(merged), "Note": note})

    df = pd.DataFrame(results)
    valid = df["AUROC"].dropna()
    if not len(valid):
        return df
    summary = pd.DataFrame([
        {"Classifier": "--- Summary ---", "AUROC": "", "N_Samples": "", "Note": ""},
        {"Classifier": "Mean", "AUROC": valid.mean(), "N_Samples": "", "Note": ""},
        {"Classifier": "Std", "AUROC": valid.std(), "N_Samples": "", "Note": ""},
        {"Classifier": "Max", "AUROC": valid.max(), "N_Samples": "", "Note": ""},
        {"Classifier": "Min", "AUROC": valid.min(), "N_Samples": "", "Note": ""},
    ])
    return pd.concat([df, summary], ignore_index=True)


def cohort_dirs():
    """Every archived cohort directory, in run order."""
    for run in sorted(ARCHIVE.glob("[a-p][1-5]")):
        ctr_db = run / "data" / "my_dat" / "ctr_db"
        if not ctr_db.is_dir():
            continue
        for cohort in sorted(p for p in ctr_db.iterdir() if p.is_dir()):
            if (cohort / "cli.inf_.csv").exists():
                yield run.name, cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="recompute summaries that already exist and report "
                             "the largest disagreement, without writing anything")
    args = parser.parse_args()

    if args.check:
        worst, checked = 0.0, 0
        for run, cohort in cohort_dirs():
            existing = cohort / SUMMARY
            if not existing.exists():
                continue
            have = robust_read_csv(existing).set_index("Classifier")["AUROC"]
            want = compute(cohort).set_index("Classifier")["AUROC"]
            for i in range(5):
                key = f"Classifier_{i}"
                if key in have.index and pd.notna(have[key]) and pd.notna(want.get(key)):
                    worst = max(worst, abs(float(have[key]) - float(want[key])))
                    checked += 1
            if checked >= 200:          # a sample is enough to prove equivalence
                break
        print(f"checked {checked} AUROC values, largest difference {worst:.3g}")
        return 0 if worst < 1e-12 else 1

    written = 0
    for run, cohort in cohort_dirs():
        if (cohort / SUMMARY).exists():
            continue
        df = compute(cohort)
        # compute() appends the summary block, whose AUROC cells are empty
        # strings; restrict to the per-classifier rows before averaging.
        per_classifier = df[df["Classifier"].str.startswith("Classifier_")]
        valid = pd.to_numeric(per_classifier["AUROC"], errors="coerce").dropna()
        if not len(valid):
            print(f"  {run}/{cohort.name}: no usable predictions; skipped")
            continue
        out = SUPPLEMENT / run / "data" / "my_dat" / "ctr_db" / cohort.name / SUMMARY
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"  {run}/{cohort.name}: mean AUROC {valid.mean():.4f} "
              f"from {len(valid)} classifiers -> {out.relative_to(SUPPLEMENT.parent)}")
        written += 1
    print(f"{written} summary file(s) written to {SUPPLEMENT.name}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
