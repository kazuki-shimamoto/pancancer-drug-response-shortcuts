#!/usr/bin/env python3
"""How many of VAEN's hundred latent dimensions carry anything.
"""
import argparse
import os

import numpy as np
import pandas as pd

import rep_paths  # noqa: E402  (same directory)
rep_paths.add_sys_path()
REPO, HERE = rep_paths.REPO, rep_paths.HERE
from vaen_selection_sensitivity import (  # noqa: E402
    DATA, latent_of, load_encoders, rank_transform,
)

ROOTS = {f"rep{i}": r for i, r in rep_paths.replicate_roots().items()}
THRESHOLD = 0.01


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "latent_activity.csv"))
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()

    expression = pd.read_csv(DATA["expression"], index_col=0)
    expression = expression.drop(columns=[c for c in ("source", "Source", "sample")
                                          if c in expression.columns])
    expression = expression[~expression.index.duplicated(keep="first")]

    rows = []
    for rep, root in ROOTS.items():
        for arm in ("baseline", "exclude"):
            import glob
            found = glob.glob(os.path.join(root, f"vaen_{arm}", "*"))
            run_dir = next((d for d in found if os.path.isdir(d)), None)
            if run_dir is None:
                print(f"  missing {rep}/{arm}")
                continue
            encoders, genes, _ = load_encoders(run_dir)
            # the arm's own pre-training set: Exclude Blood dropped the
            # hematological lines before training, so scoring it on the full
            # matrix would measure the encoder off its own domain
            X = rank_transform(expression[genes]).values.astype("float32")
            print(f"{rep}/{arm}: {len(encoders)} encoders, X {X.shape}")
            for index, weight in encoders:
                z = latent_of(weight, X)
                variance = z.var(axis=0)
                rows.append({"rep": rep, "arm": arm, "vae": index,
                             "active": int((variance > args.threshold).sum()),
                             "var_median": float(np.median(variance)),
                             "var_max": float(variance.max())})
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}\n")

    print(f"active latent dimensions of 100 (variance > {args.threshold})")
    print(f"  {'arm':10s}{'n':>6}{'mean':>8}{'median':>8}{'sd':>7}{'min':>6}{'max':>6}")
    for arm, group in frame.groupby("arm"):
        a = group.active
        print(f"  {arm:10s}{len(a):6d}{a.mean():8.2f}{a.median():8.1f}"
              f"{a.std():7.2f}{a.min():6d}{a.max():6d}")
    print("\n  by replicate")
    print(frame.pivot_table(index="rep", columns="arm", values="active",
                            aggfunc="mean").round(2).to_string())


if __name__ == "__main__":
    main()
