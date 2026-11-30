#!/usr/bin/env python3
"""The ESTIMATE scores per drug: against the latent axis, and against response.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import rep_paths  # noqa: E402  (same directory)
rep_paths.add_sys_path()
REPO, HERE = rep_paths.REPO, rep_paths.HERE
from vaen_selection_sensitivity import (  # noqa: E402
    DATA, DRUG_FILES, latent_of, load_encoders, rank_transform,
)
from vaen_model_cb import is_heme_sample  # noqa: E402

ROOTS = rep_paths.replicate_roots()


def read_gct(path):
    frame = pd.read_csv(path, sep="\t", skiprows=2, index_col=0)
    frame = frame.drop(columns=[c for c in ("Description",) if c in frame.columns])
    frame.columns = [c.replace(".", "-") for c in frame.columns]
    return frame.T


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gct", default=os.path.join(HERE, "estimate_scores_vaen.gct"))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "estimate_by_drug.csv"))
    args = ap.parse_args()
    if not os.path.exists(args.gct):
        raise SystemExit(
            f"ESTIMATE scores not found: {args.gct}\n"
            "Run the ESTIMATE R package over the cell-line expression matrix "
            "and pass its .gct output with --gct.")

    scores = read_gct(args.gct)
    expression = pd.read_csv(DATA["expression"], index_col=0)
    expression = expression.drop(columns=[c for c in ("source", "Source", "sample")
                                          if c in expression.columns])
    expression = expression[~expression.index.duplicated(keep="first")]
    position = {s: i for i, s in enumerate(expression.index)}

    # ---- part 2 first, it needs no encoders -----------------------------
    print("ESTIMATE score against the drug's own response\n")
    print(f"  {'drug':16s}{'n':>6}{'score':14s}{'r all':>9}"
          f"{'r BLOOD':>10}{'r SOLID':>10}")
    for drug in sorted(DRUG_FILES):
        table = pd.read_csv(os.path.join(str(DATA["drug_dir"]), DRUG_FILES[drug]))
        column = next(c for c in table.columns if c in ("ModelID", "SampleID"))
        table = table.dropna(subset=[column, "AUC"]).drop_duplicates(column)
        table = table[table[column].isin(set(scores.index))]
        response = -table["AUC"].values          # larger means more sensitive
        heme = table.OncotreePrimaryDisease.apply(is_heme_sample).values
        sub = scores.loc[table[column]]
        for col in scores.columns:
            v = sub[col].values
            print(f"  {drug if col == scores.columns[0] else '':16s}"
                  f"{len(v) if col == scores.columns[0] else '':>6}{col:14s}"
                  f"{np.corrcoef(v, response)[0, 1]:+9.3f}"
                  f"{np.corrcoef(v[heme], response[heme])[0, 1]:+10.3f}"
                  f"{np.corrcoef(v[~heme], response[~heme])[0, 1]:+10.3f}")
        print()

    # ---- part 1: the latent axis, restricted to each drug's lines -------
    rows = []
    for rep in range(1, args.reps + 1):
        for stem, arm in (("baseline", "Original"), ("exclude", "Exclude Blood")):
            found = [d for d in glob.glob(os.path.join(ROOTS[rep], f"vaen_{stem}", "*"))
                     if os.path.isdir(d)]
            if not found:
                continue
            encoders, genes, _ = load_encoders(found[0])
            for drug in sorted(DRUG_FILES):
                table = pd.read_csv(os.path.join(str(DATA["drug_dir"]),
                                                 DRUG_FILES[drug]))
                column = next(c for c in table.columns
                              if c in ("ModelID", "SampleID"))
                table = table.dropna(subset=[column, "AUC"]).drop_duplicates(column)
                table = table[table[column].isin(set(scores.index))
                              & table[column].isin(position)]
                ids = table[column].tolist()
                heme = table.OncotreePrimaryDisease.apply(is_heme_sample).values
                X = rank_transform(
                    expression[genes].iloc[[position[s] for s in ids]]
                ).values.astype("float32")
                sub = scores.loc[ids]
                for i, w in encoders:
                    z = latent_of(w, X)
                    v = z[:, int(np.argmax(z.var(axis=0)))]
                    sign = 1.0 if v[heme].mean() > v[~heme].mean() else -1.0
                    row = {"rep": rep, "arm": arm, "drug": drug, "vae": i}
                    for col in scores.columns:
                        row[col] = np.corrcoef(v * sign, sub[col].values)[0, 1]
                    rows.append(row)
            print(f"  rep{rep} {arm}: done", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    print("\n\nlatent dimension against each ESTIMATE score, within each drug's")
    print("own cell lines, oriented to the hematopoietic direction\n")
    print(f"  {'drug':16s}{'n':>6}{'arm':16s}"
          + "".join(f"{c:>16}" for c in scores.columns))
    for drug, by_drug in frame.groupby("drug"):
        for arm in ("Original", "Exclude Blood"):
            g = by_drug[by_drug.arm == arm]
            if g.empty:
                continue
            print(f"  {drug if arm == 'Original' else '':16s}"
                  f"{'':>6}{arm:16s}"
                  + "".join(f"{g[c].mean():+16.3f}" for c in scores.columns))
        print()


if __name__ == "__main__":
    main()
