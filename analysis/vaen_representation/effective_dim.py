#!/usr/bin/env python3
"""How many directions each method's representation actually uses.
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

import rep_paths  # noqa: E402  (same directory)
rep_paths.add_sys_path()
sys.path.insert(0, os.path.join(rep_paths.REPO, "src", "codeae_upstream"))
sys.path.insert(0, os.path.join(rep_paths.REPO, "scripts"))
REPO, HERE = rep_paths.REPO, rep_paths.HERE


def spectrum(Z, label, n_total):
    """(dims > 1% of max, dims for 95% of variance, share of the largest)."""
    v = np.sort(np.asarray(Z).var(axis=0))[::-1]
    v = v[v > 0] if (v > 0).any() else v
    above = int((v > v[0] * 0.01).sum())
    frac = int(np.searchsorted(np.cumsum(v) / v.sum(), 0.95) + 1)
    return {"representation": label, "dims": n_total, "above_1pct": above,
            "dims_for_95pct": frac, "top_share": float(v[0] / v.sum())}


def transact_rows(run_dir, expression_cols):
    """TRANSACT's consensus features for the cell lines it was fitted on."""
    with open(os.path.join(run_dir, "transact_model.pkl"), "rb") as handle:
        model = pickle.load(handle)
    genes = [g.strip() for g in
             open(os.path.join(run_dir, "selected_genes.txt")) if g.strip()]
    return model, genes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transact-run", default=None,
                    help="a TRANSACT run directory; by default the baseline "
                         "run under --transact-root")
    ap.add_argument("--transact-root",
                    default=os.path.join(REPO, "external_runs"),
                    help="where transact_baseline_thr05/ sits")
    ap.add_argument("--out", default=os.path.join(HERE, "effective_dim.csv"))
    args = ap.parse_args()
    rows = []

    # ---- VAEN -------------------------------------------------------------
    from vaen_selection_sensitivity import (DATA, latent_of, load_encoders,
                                            rank_transform)
    expression = pd.read_csv(DATA["expression"], index_col=0)
    expression = expression.drop(columns=[c for c in ("source", "Source", "sample")
                                          if c in expression.columns])
    expression = expression[~expression.index.duplicated(keep="first")]
    run = f"{REPO}/external_runs/vaen_baseline/vaen_output_epochs200_baseline"
    encoders, genes, _ = load_encoders(run)
    X = rank_transform(expression[genes]).values.astype("float32")
    for index, weight in encoders[:20]:
        rows.append(spectrum(latent_of(weight, X), "VAEN latent", 100))
    print("VAEN done")

    # ---- TRANSACT ---------------------------------------------------------
    run_dir = args.transact_run or next(
        d for d in glob.glob(os.path.join(args.transact_root,
                                          "transact_baseline_thr05", "*"))
        if os.path.isdir(d))
    model, tgenes = transact_rows(run_dir, expression.columns)
    ccle = pd.read_csv(f"{REPO}/data/external_methods/unified_expr/"
                       "ccle_expression_common_genes_with_geo.csv", index_col=0)
    ccle = ccle.drop(columns=[c for c in ("source", "Source") if c in ccle.columns])
    M = np.zeros((len(ccle), len(tgenes)))
    for i, g in enumerate(tgenes):
        if g in ccle.columns:
            M[:, i] = ccle[g].values
    C = np.nan_to_num(model.transform_source(M))
    rows.append(spectrum(C, "TRANSACT consensus", C.shape[1]))
    print(f"TRANSACT done ({C.shape[1]} consensus features)")

    # ---- CODE-AE ----------------------------------------------------------
    import codeae_shared_code as cg
    from shortcut_mitigation import paths as data_config
    model_dir = os.path.join(REPO, "runs_best", "original")
    training = pd.read_csv(data_config.gex_feature_file, index_col=0)
    ccle_frame, _ = cg.domain_split(training, data_config)
    seed = cg.SEEDS[0]
    picks = cg.best_setting(model_dir, seed, False)
    if not picks:
        print("CODE-AE: no evaluation json under", model_dir)
    else:
        param = picks[0][0]
        source, _ = cg.load_pair(model_dir, seed, param)
        code = cg.shared_code(source, ccle_frame.values)
        rows.append(spectrum(code, "CODE-AE shared code", code.shape[1]))
        print(f"CODE-AE done ({code.shape[1]} dims, seed {seed}, {param})")

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    print()
    print(frame.groupby("representation").agg(
        dims=("dims", "first"), above_1pct=("above_1pct", "mean"),
        dims_for_95pct=("dims_for_95pct", "mean"),
        top_share=("top_share", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
