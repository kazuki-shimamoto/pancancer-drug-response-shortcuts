#!/usr/bin/env python3
"""Why does only Sorafenib's response track the latent axis inside a lineage?
"""
import argparse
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

TARGETS = ["FLT3", "KIT", "PDGFRA", "PDGFRB", "KDR", "FLT1", "FLT4",
           "RAF1", "BRAF", "ARAF", "RET"]
RUN = f"{REPO}/external_runs/vaen_baseline/vaen_output_epochs200_baseline"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-pcs", type=int, default=5)
    args = ap.parse_args()

    expression = pd.read_csv(DATA["expression"], index_col=0)
    expression = expression.drop(columns=[c for c in ("source", "Source", "sample")
                                          if c in expression.columns])
    expression = expression[~expression.index.duplicated(keep="first")]
    position = {s: i for i, s in enumerate(expression.index)}
    encoders, genes, _ = load_encoders(RUN)

    # one response table per drug, over the lines the expression matrix has
    drugs = {}
    for drug in sorted(DRUG_FILES):
        t = pd.read_csv(os.path.join(str(DATA["drug_dir"]), DRUG_FILES[drug]))
        col = next(c for c in t.columns if c in ("ModelID", "SampleID"))
        t = t.dropna(subset=[col, "AUC"]).drop_duplicates(col)
        t = t[t[col].isin(position)]
        drugs[drug] = (t[col].tolist(), -t["AUC"].values,
                       t.OncotreePrimaryDisease.values,
                       t.OncotreePrimaryDisease.apply(is_heme_sample).values)

    from sklearn.decomposition import PCA
    print("=" * 72)
    print("1. does the response follow the dominant expression axis of its own group?")
    print("=" * 72)
    for group in ("blood", "solid"):
        print(f"\n--- within {group} lines ---")
        print(f"  {'drug':16s}{'n':>5}" +
              "".join(f"{'PC'+str(k+1):>8}" for k in range(args.n_pcs)) +
              f"{'latent':>9}")
        for drug, (ids, resp, dis, heme) in drugs.items():
            mask = heme if group == "blood" else ~heme
            sub = [i for i, m in zip(ids, mask) if m]
            y = resp[mask]
            X = rank_transform(expression[genes].iloc[[position[s] for s in sub]])
            Xv = X.values.astype("float32")
            pcs = PCA(n_components=args.n_pcs, random_state=0).fit_transform(
                Xv - Xv.mean(0))
            line = f"  {drug:16s}{len(sub):5d}"
            for k in range(args.n_pcs):
                line += f"{abs(np.corrcoef(pcs[:, k], y)[0, 1]):8.3f}"
            lat = [abs(np.corrcoef(latent_of(w, Xv)[:, int(np.argmax(
                latent_of(w, Xv).var(axis=0)))], y)[0, 1]) for _, w in encoders[:30]]
            line += f"{np.mean(lat):9.3f}"
            print(line)

    print("\n" + "=" * 72)
    print("2. the drug's own targets, inside each group")
    print("=" * 72)
    ids, resp, dis, heme = drugs["Sorafenib"]
    frame = expression.loc[ids]
    print(f"\n  {'gene':10s}{'r with Sorafenib response':>28}"
          f"{'r with the latent':>20}")
    print(f"  {'':10s}{'blood':>13}{'solid':>15}{'blood':>11}{'solid':>9}")
    Xv = rank_transform(expression[genes].loc[ids]).values.astype("float32")
    z = latent_of(encoders[0][1], Xv)
    v = z[:, int(np.argmax(z.var(axis=0)))]
    for g in TARGETS:
        if g not in frame.columns:
            continue
        e = frame[g].values
        print(f"  {g:10s}{np.corrcoef(e[heme], resp[heme])[0, 1]:+13.3f}"
              f"{np.corrcoef(e[~heme], resp[~heme])[0, 1]:+15.3f}"
              f"{np.corrcoef(e[heme], v[heme])[0, 1]:+11.3f}"
              f"{np.corrcoef(e[~heme], v[~heme])[0, 1]:+9.3f}")

    print("\n" + "=" * 72)
    print("3. blood subtypes: does the latent order them the way response does?")
    print("=" * 72)
    sub = pd.DataFrame({"disease": dis[heme], "response": resp[heme],
                        "latent": v[heme]})
    table = sub.groupby("disease").agg(n=("response", "size"),
                                       response=("response", "mean"),
                                       latent=("latent", "mean"))
    table = table[table.n >= 5].sort_values("response", ascending=False)
    print(f"\n  {'blood subtype':44s}{'n':>4}{'mean response':>15}{'mean latent':>13}")
    for name, r in table.iterrows():
        print(f"  {name[:44]:44s}{int(r.n):4d}{r.response:15.3f}{r.latent:13.3f}")
    if len(table) > 2:
        from scipy.stats import spearmanr
        rho, p = spearmanr(table.response, table.latent)
        print(f"\n  Spearman between the two column orders: {rho:+.3f} (p={p:.3f}, "
              f"{len(table)} subtypes)")


if __name__ == "__main__":
    main()
