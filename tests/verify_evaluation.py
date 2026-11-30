#!/usr/bin/env python3
"""Check the ported evaluators against the original scripts' saved output.

NEW CODE (not part of CODE-AE).

`LEGACY_ROOT` points at the archived run.
"""

import sys

# These tests import modules from the original working tree. Keep Python from
# dropping __pycache__ directories into it -- that tree must stay untouched.
sys.dont_write_bytecode = True

import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from shortcut_mitigation import archive

LEGACY_RUN = str(archive.require() / "b1")
TOLERANCE = 1e-5


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = _load("score_celllines", os.path.join(REPO, "scripts", "score_celllines.py"))
ep = _load("evaluate_patients", os.path.join(REPO, "scripts", "evaluate_patients.py"))


def check_celllines(drug="fu"):
    print(f"\n=== cell lines ({drug}) ===")
    data_dir = f"{LEGACY_RUN}/data/my_dat/gene_expr_{drug}_each_cancer"
    ckpt_root = f"{LEGACY_RUN}/code/model_save/code_adv_norm/AUC/{drug}"
    legacy_csv = (f"{LEGACY_RUN}/data/my_dat/prediction_results_{drug}"
                  f"/auc_summary_all_cancers_{drug}.csv")
    if not os.path.exists(legacy_csv):
        print("  legacy CSV missing; skipping")
        return True

    rows = []
    for clf in range(5):
        ckpt = f"{ckpt_root}/target_classifier_{clf}.pt"
        if not os.path.exists(ckpt):
            continue
        model = ev.TargetClassifier(input_dim=1426)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()
        pooled_y, pooled_s = [], []
        for cancer_type in ev.ALL_CANCER_TYPES:
            loaded = ev.load_cancer_type(data_dir, cancer_type)
            if loaded is None:
                continue
            features, y_true, _, n_sen, n_res = loaded
            with torch.no_grad():
                scores = np.atleast_1d(
                    model(torch.FloatTensor(features.values)).numpy().squeeze())
            pooled_y.extend(y_true)
            pooled_s.extend(scores)
            rows.append({
                "Classifier": clf, "Cancer_Type": cancer_type,
                "AUC": roc_auc_score(y_true, scores) if len(set(y_true)) >= 2 else None,
                "N_Total": len(y_true), "N_Sensitive": n_sen, "N_Resistant": n_res})
        if len(set(pooled_y)) >= 2:
            rows.append({
                "Classifier": clf, "Cancer_Type": "Pan-Cancer",
                "AUC": roc_auc_score(pooled_y, pooled_s), "N_Total": len(pooled_y),
                "N_Sensitive": int(sum(pooled_y)),
                "N_Resistant": len(pooled_y) - int(sum(pooled_y))})

    new = pd.DataFrame(rows)
    old = pd.read_csv(legacy_csv)
    merged = old.merge(new, on=["Classifier", "Cancer_Type"], suffixes=("_leg", "_new"))
    print(f"  matched {len(merged)} of {len(old)} rows")
    ok = len(merged) == len(old)
    for col in ["AUC", "N_Total", "N_Sensitive", "N_Resistant"]:
        left, right = merged[f"{col}_leg"], merged[f"{col}_new"]
        both = left.notna() & right.notna()
        worst = float(np.abs(left[both] - right[both]).max()) if both.any() else 0.0
        nan_match = bool((left.isna() == right.isna()).all())
        good = worst < TOLERANCE and nan_match
        ok &= good
        print(f"    {col:12s} max|diff|={worst:.3e}  NaN aligned={nan_match}  "
              f"{'OK' if good else 'MISMATCH'}")
    return ok


def check_patients(cohorts=("CTR_Microarray_48-I", "CTR_RNAseq_202-I")):
    print("\n=== patient cohorts ===")
    ok = True
    for cohort in cohorts:
        cohort_dir = f"{LEGACY_RUN}/data/my_dat/ctr_db/{cohort}"
        spec = ep.COHORT_SPECS[cohort]
        if not os.path.isdir(cohort_dir):
            print(f"  {cohort}: absent; skipping")
            continue
        mean_series, std_series = ep.standardization_params(
            os.path.join(cohort_dir, "standardization_params.csv"))
        model_input = ep.build_model_input(cohort_dir, spec, mean_series, std_series)

        worst = 0.0
        compared = 0
        for clf in range(5):
            saved = f"{cohort_dir}/result_classifier_{clf}/predicted_score.csv"
            ckpt = (f"{LEGACY_RUN}/code/model_save/code_adv_norm/AUC/"
                    f"{spec['drug']}/target_classifier_{clf}.pt")
            if not (os.path.exists(saved) and os.path.exists(ckpt)):
                continue
            model = ev.TargetClassifier(input_dim=model_input.shape[1])
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()
            with torch.no_grad():
                scores = model(torch.FloatTensor(model_input.values)).numpy().flatten()
            merged = pd.read_csv(saved).merge(
                pd.DataFrame({"Sample_id": model_input.index, "new": scores}),
                on="Sample_id")
            if merged.empty:
                continue
            compared += 1
            worst = max(worst, float(np.abs(merged["Predicted_score"] - merged["new"]).max()))
        good = compared > 0 and worst < TOLERANCE
        ok &= good
        print(f"  {cohort:24s} ({spec['platform']:10s}) {compared} classifiers, "
              f"max|diff|={worst:.3e}  {'OK' if good else 'MISMATCH'}")
    return ok


def main():
    ok = check_celllines() & check_patients()
    print("\nRESULT:", "evaluators reproduce the originals" if ok else "MISMATCHES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
