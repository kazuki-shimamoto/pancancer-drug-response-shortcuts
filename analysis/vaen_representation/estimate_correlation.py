#!/usr/bin/env python3
"""VAEN's live latent dimension against the ESTIMATE scores.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import rep_paths  # noqa: E402  (same directory)
rep_paths.add_sys_path()
REPO, HERE = rep_paths.REPO, rep_paths.HERE
from vaen_selection_sensitivity import (  # noqa: E402
    DATA, latent_of, load_encoders, rank_transform,
)
from vaen_model_cb import is_heme_sample  # noqa: E402

ROOTS = rep_paths.replicate_roots()


def read_gct(path):
    """GCT: two header lines, then NAME / Description / one column per sample."""
    frame = pd.read_csv(path, sep="\t", skiprows=2, index_col=0)
    frame = frame.drop(columns=[c for c in ("Description",) if c in frame.columns])
    # R turns ACH-001113 into ACH.001113 when it makes column names
    frame.columns = [c.replace(".", "-") for c in frame.columns]
    return frame.T


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gct", default=os.path.join(HERE, "estimate_scores_vaen.gct"))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "estimate_correlation.csv"))
    args = ap.parse_args()
    if not os.path.exists(args.gct):
        raise SystemExit(
            f"ESTIMATE scores not found: {args.gct}\n"
            "Run the ESTIMATE R package over the cell-line expression matrix "
            "and pass its .gct output with --gct.")

    scores = read_gct(args.gct)
    print(f"ESTIMATE: {scores.shape[0]} cell lines x {scores.shape[1]} scores")
    print(f"  {list(scores.columns)}\n")

    expression = pd.read_csv(DATA["expression"], index_col=0)
    expression = expression.drop(columns=[c for c in ("source", "Source", "sample")
                                          if c in expression.columns])
    expression = expression[~expression.index.duplicated(keep="first")]
    cells = [s for s in expression.index if s in set(scores.index)]
    print(f"matched to the expression matrix: {len(cells)} cell lines")
    expression = expression.loc[cells]
    scores = scores.loc[cells]

    table = pd.read_csv(f"{REPO}/data/external_methods/gdsc_union/5-Fluorouracil.csv")
    disease = (table.dropna(subset=["ModelID"]).drop_duplicates("ModelID")
               .set_index("ModelID").OncotreePrimaryDisease)
    heme = np.array([is_heme_sample(disease.get(s, "")) if s in disease.index
                     else False for s in cells])
    print(f"  {int(heme.sum())} hematological, {int((~heme).sum())} solid\n")

    print(f"  {'score':18s}{'blood mean':>13}{'solid mean':>13}"
          f"{'blood vs solid AUROC':>22}")
    for col in scores.columns:
        v = scores[col].values
        print(f"  {col:18s}{v[heme].mean():13.1f}{v[~heme].mean():13.1f}"
              f"{roc_auc_score(heme.astype(int), v):22.3f}")
    print()

    rows = []
    for rep in range(1, args.reps + 1):
        for stem, arm in (("baseline", "Original"), ("exclude", "Exclude Blood")):
            found = [d for d in glob.glob(os.path.join(ROOTS[rep], f"vaen_{stem}", "*"))
                     if os.path.isdir(d)]
            if not found:
                continue
            encoders, genes, _ = load_encoders(found[0])
            X = rank_transform(expression[genes]).values.astype("float32")
            for i, w in encoders:
                z = latent_of(w, X)
                v = z[:, int(np.argmax(z.var(axis=0)))]
                sign = 1.0 if v[heme].mean() > v[~heme].mean() else -1.0
                row = {"rep": rep, "arm": arm, "vae": i}
                for col in scores.columns:
                    row[col] = np.corrcoef(v * sign, scores[col].values)[0, 1]
                rows.append(row)
            print(f"  rep{rep} {arm}: done", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}\n")
    print("correlation with the live latent dimension, oriented to the")
    print("hematopoietic direction\n")
    print(f"  {'score':18s}{'Original':>11}{'sd':>7}{'Exclude Blood':>16}"
          f"{'sd':>7}{'change':>9}")
    for col in scores.columns:
        a = frame[frame.arm == "Original"][col]
        b = frame[frame.arm == "Exclude Blood"][col]
        print(f"  {col:18s}{a.mean():+11.3f}{a.std():7.3f}"
              f"{b.mean():+16.3f}{b.std():7.3f}{b.mean()-a.mean():+9.3f}")


if __name__ == "__main__":
    main()
