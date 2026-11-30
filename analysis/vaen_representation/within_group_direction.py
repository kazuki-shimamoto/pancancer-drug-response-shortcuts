#!/usr/bin/env python3
"""Does VAEN's embedding order blood and solid cell lines the same way?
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
ARMS = [("baseline", "Original"), ("exclude", "Exclude Blood")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "within_group_direction.csv"))
    args = ap.parse_args()

    expression = pd.read_csv(DATA["expression"], index_col=0)
    expression = expression.drop(columns=[c for c in ("source", "Source", "sample")
                                          if c in expression.columns])
    expression = expression[~expression.index.duplicated(keep="first")]
    position = {s: i for i, s in enumerate(expression.index)}

    rows = []
    for rep in range(1, args.reps + 1):
        root = ROOTS.get(rep)
        for stem, arm in ARMS:
            found = [d for d in glob.glob(os.path.join(root, f"vaen_{stem}", "*"))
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
                table = table[table[column].isin(position)]
                # the pipeline's convention: larger means more sensitive
                response = -table["AUC"].values
                heme = table.OncotreePrimaryDisease.apply(is_heme_sample).values
                index = [position[s] for s in table[column]]
                X = rank_transform(expression[genes].iloc[index]).values.astype("float32")
                for i, w in encoders:
                    z = latent_of(w, X)
                    v = z[:, int(np.argmax(z.var(axis=0)))]
                    overall = np.corrcoef(v, response)[0, 1]
                    sign = np.sign(overall) or 1.0
                    rows.append({
                        "rep": rep, "arm": arm, "drug": drug, "vae": i,
                        "n_blood": int(heme.sum()), "n_solid": int((~heme).sum()),
                        "r_all": overall * sign,
                        "r_blood": np.corrcoef(v[heme], response[heme])[0, 1] * sign,
                        "r_solid": np.corrcoef(v[~heme], response[~heme])[0, 1] * sign,
                    })
            print(f"  rep{rep} {arm}: done", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}\n")

    print("signed correlation with response, each encoder oriented so that the")
    print("correlation over all cell lines is positive\n")
    print(f"  {'drug':16s}{'arm':16s}{'blood n':>8}{'r BLOOD':>10}"
          f"{'r SOLID':>10}{'same sign':>12}")
    for drug, by_drug in frame.groupby("drug"):
        for arm in ("Original", "Exclude Blood"):
            g = by_drug[by_drug.arm == arm]
            if g.empty:
                continue
            same = int((np.sign(g.r_blood) == np.sign(g.r_solid)).sum())
            print(f"  {drug:16s}{arm:16s}{int(g.n_blood.iloc[0]):8d}"
                  f"{g.r_blood.mean():+10.3f}{g.r_solid.mean():+10.3f}"
                  f"{same:>7}/{len(g)}")
        print()


if __name__ == "__main__":
    main()
