#!/usr/bin/env python3
"""One GDSC response table per drug, pooling every drug ID that drug was screened under.
"""
import argparse
import glob
import os

import pandas as pd

# The three drugs the eight patient cohorts cover, plus Gemcitabine, which
# TRANSACT tunes gamma on before the consensus space is fitted and which is
# therefore needed even though it is not evaluated.
DRUGS = ["5-Fluorouracil", "Cisplatin", "Sorafenib", "Gemcitabine"]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(HERE, "data", "external_methods", "Cell-Line", "gdsc_by_drug")
TARGET = os.path.join(HERE, "data", "external_methods", "gdsc_union")


def union_for(drug, source):
    """Every file for this drug, pooled; GDSC2 wins on a shared cell line."""
    paths = sorted(p for p in glob.glob(os.path.join(source, f"*_{drug}.csv"))
                   if os.path.basename(p).split("_", 1)[1] == f"{drug}.csv")
    if not paths:
        raise SystemExit(f"no files for {drug} under {source}")
    frames = [pd.read_csv(p) for p in paths]
    table = pd.concat(frames, ignore_index=True)
    table = table.dropna(subset=["ModelID", "AUC"])

    kept = []
    for model_id, group in table.groupby("ModelID", sort=False):
        preferred = group[group.DATASET == "GDSC2"]
        chosen = preferred if len(preferred) else group
        row = chosen.iloc[0].copy()
        row["AUC"] = chosen.AUC.mean()
        if "Z_SCORE" in chosen:
            row["Z_SCORE"] = chosen.Z_SCORE.mean()
        if "LN_IC50" in chosen:
            row["LN_IC50"] = chosen.LN_IC50.mean()
        kept.append(row)
    out = pd.DataFrame(kept).reset_index(drop=True)
    return out, [os.path.basename(p) for p in paths]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--target", default=TARGET)
    args = ap.parse_args()
    os.makedirs(args.target, exist_ok=True)

    print(f"{'drug':16s}{'union':>7s}{'was':>7s}{'gain':>7s}   sources")
    current = {"5-Fluorouracil": "1073_5-Fluorouracil.csv",
               "Cisplatin": "1005_Cisplatin.csv",
               "Gemcitabine": "1190_Gemcitabine.csv",
               "Sorafenib": "30_Sorafenib.csv"}
    for drug in DRUGS:
        out, sources = union_for(drug, args.source)
        was = len(pd.read_csv(os.path.join(args.source, current[drug]))
                  .dropna(subset=["ModelID", "AUC"]).drop_duplicates("ModelID"))
        path = os.path.join(args.target, f"{drug}.csv")
        out.to_csv(path, index=False)
        print(f"{drug:16s}{len(out):7d}{was:7d}{len(out) - was:+7d}   {', '.join(sources)}")


if __name__ == "__main__":
    main()
