#!/usr/bin/env python3
"""What VAEN's live latent dimension tracks, scored against MSigDB hallmarks.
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
    DATA, latent_of, load_encoders, rank_transform,
)
from vaen_model_cb import is_heme_sample  # noqa: E402

# The gene sets are not redistributed here. h.all.v?.Hs.symbols.gmt comes
# from MSigDB (gsea-msigdb.org, registration required); the breast-subtype
# proliferation sets are supplied separately in the same GMT format and are
# read alongside the hallmarks so they are scored and oriented identically.
GMT = os.path.join(HERE, "genesets", "h.all.v2023.2.Hs.symbols.gmt")
EXTRA_GMT = os.path.join(HERE, "genesets", "breast_proliferation.gmt")
ROOTS = rep_paths.replicate_roots()
# the hallmark sets that describe proliferation, plus the immune ones for scale
PROLIFERATION = ["HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT",
                 "HALLMARK_MYC_TARGETS_V1", "HALLMARK_MYC_TARGETS_V2",
                 "HALLMARK_MITOTIC_SPINDLE", "HALLMARK_DNA_REPAIR"]
# every immune-related hallmark, not a selection, so the spread within the
# collection is visible rather than hidden by which five were picked
IMMUNE = ["HALLMARK_ALLOGRAFT_REJECTION", "HALLMARK_INFLAMMATORY_RESPONSE",
          "HALLMARK_INTERFERON_ALPHA_RESPONSE",
          "HALLMARK_INTERFERON_GAMMA_RESPONSE",
          "HALLMARK_IL2_STAT5_SIGNALING", "HALLMARK_IL6_JAK_STAT3_SIGNALING",
          "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_COMPLEMENT",
          "HALLMARK_COAGULATION"]


def read_gmt(path):
    sets = {}
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        if len(parts) > 2:
            sets[parts[0]] = [g for g in parts[2:] if g]
    return sets


def score(frame, genes):
    present = [g for g in genes if g in frame.columns]
    if not present:
        return None, 0
    block = frame[present]
    sd = block.std(ddof=0).replace(0, np.nan)
    return ((block - block.mean()) / sd).mean(axis=1).values, len(present)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "hallmarks_and_breast.csv"))
    ap.add_argument("--gmt", default=GMT,
                    help="MSigDB hallmark GMT; not redistributed here")
    ap.add_argument("--extra-gmt", default=EXTRA_GMT,
                    help="further sets in GMT format, scored identically; skipped if absent")
    args = ap.parse_args()
    if not os.path.exists(args.gmt):
        raise SystemExit(
            f"gene sets not found: {args.gmt}\n"
            "Download the hallmark collection from MSigDB "
            "(https://www.gsea-msigdb.org/gsea/msigdb) and pass it with --gmt.")

    sets = read_gmt(args.gmt)
    extra = read_gmt(args.extra_gmt) if os.path.exists(args.extra_gmt) else {}
    sets.update(extra)
    PROLIFERATION.extend(k for k in extra if k not in PROLIFERATION)
    print(f"{len(sets) - len(extra)} hallmark sets, {len(extra)} supplied sets\n")

    narrow = pd.read_csv(DATA["expression"], index_col=0)
    narrow = narrow.drop(columns=[c for c in ("source", "Source", "sample")
                                  if c in narrow.columns])
    narrow = narrow[~narrow.index.duplicated(keep="first")]
    wide = pd.read_csv(rep_paths.CCLE_WIDE,
                       index_col=0)
    wide = wide.drop(columns=[c for c in ("source", "Source") if c in wide.columns])
    wide = wide[~wide.index.duplicated(keep="first")]
    cells = [s for s in narrow.index if s in set(wide.index)]
    narrow, wide = narrow.loc[cells], wide.loc[cells]
    print(f"{len(cells)} cell lines; signatures from {wide.shape[1]} genes, "
          f"latent from {narrow.shape[1]}\n")

    table = pd.read_csv(f"{REPO}/data/external_methods/gdsc_union/5-Fluorouracil.csv")
    disease = (table.dropna(subset=["ModelID"]).drop_duplicates("ModelID")
               .set_index("ModelID").OncotreePrimaryDisease)
    heme = np.array([is_heme_sample(disease.get(s, "")) if s in disease.index
                     else False for s in cells])
    print(f"{int(heme.sum())} hematological, {int((~heme).sum())} solid\n")

    scores = {}
    print(f"  {'hallmark set':42s}{'genes':>8}{'covered':>9}{'blood vs solid AUROC':>22}")
    from sklearn.metrics import roc_auc_score
    for name in PROLIFERATION + IMMUNE:
        if name not in sets:
            print(f"  {name:42s} MISSING")
            continue
        s, n = score(wide, sets[name])
        scores[name] = s
        print(f"  {name:42s}{len(sets[name]):8d}{n:9d}"
              f"{roc_auc_score(heme.astype(int), s):22.3f}")

    rows = []
    for rep in range(1, args.reps + 1):
        for stem, arm in (("baseline", "Original"), ("exclude", "Exclude Blood")):
            found = [d for d in glob.glob(os.path.join(ROOTS[rep], f"vaen_{stem}", "*"))
                     if os.path.isdir(d)]
            if not found:
                continue
            encoders, genes, _ = load_encoders(found[0])
            X = rank_transform(narrow[genes]).values.astype("float32")
            for i, w in encoders:
                z = latent_of(w, X)
                v = z[:, int(np.argmax(z.var(axis=0)))]
                # orient to the hematopoietic direction
                sign = 1.0 if v[heme].mean() > v[~heme].mean() else -1.0
                row = {"rep": rep, "arm": arm, "vae": i}
                for name, s in scores.items():
                    row[name] = np.corrcoef(v * sign, s)[0, 1]
                rows.append(row)
            print(f"  rep{rep} {arm}: done", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}\n")
    print("correlation of the live latent dimension with each hallmark set,")
    print("every encoder oriented so the latent is higher in hematological lines\n")
    print(f"  {'hallmark set':42s}{'Original':>11}{'sd':>7}"
          f"{'Exclude Blood':>16}{'sd':>7}{'change':>9}")
    for name in PROLIFERATION + IMMUNE:
        if name not in frame.columns:
            continue
        a = frame[frame.arm == "Original"][name]
        b = frame[frame.arm == "Exclude Blood"][name]
        tag = "  <- proliferation" if name in PROLIFERATION else ""
        print(f"  {name:42s}{a.mean():+11.3f}{a.std():7.3f}"
              f"{b.mean():+16.3f}{b.std():7.3f}{b.mean()-a.mean():+9.3f}{tag}")


if __name__ == "__main__":
    main()
