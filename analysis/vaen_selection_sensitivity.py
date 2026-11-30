#!/usr/bin/env python3
"""How much does VAEN's choice of VAE decide its final score?

NEW CODE (not part of CODE-AE).
"""

import argparse
import glob
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import roc_auc_score
from concurrent.futures import ThreadPoolExecutor

REPO = Path(__file__).resolve().parent.parent
VAEN_DIR = REPO / "external_methods" / "vaen"
sys.path.insert(0, str(VAEN_DIR))
sys.path.insert(0, str(REPO / "src"))

from shortcut_mitigation import archive  # noqa: E402

# The strategies and the selection criterion come from the run's own module, so
# the two cannot drift apart.
sys.path.insert(0, str(REPO / "external_methods"))
from evaluation_set import cohorts_for  # noqa: E402

from vaen_model_cb import (  # noqa: E402
    compute_class_weights_for_heme,
    evaluate_vae_for_drug,
    evaluate_vae_for_drug_weighted,
    identify_heme_samples,
    oversample_heme_non_responders,
)

# The external methods read their own data tree, separate from CODE-AE's.
# run_vaen_cb.py has the same four paths at the top of the file; point
# EXTERNAL_DATA_ROOT at the directory holding unified_expr/, Cell-Line/ and
# GEO_for_test/.
# Defaults to data/external_methods/ inside the repository, which is where README.md
# says to put these trees; EXTERNAL_DATA_ROOT overrides it.
EXTERNAL_DATA = archive.get("EXTERNAL_DATA_ROOT", REPO / "data" / "external_methods")
DATA = {
    "expression": EXTERNAL_DATA / "unified_expr" / "combined_expression_common_genes_with_geo.csv",
    "drug_dir": REPO / "data" / "external_methods" / "gdsc_union",  # built in-repo, not part of the shared dataset tree
    "geo_dir": EXTERNAL_DATA / "GEO_for_test",
}
# GDSC splits a drug's screens across several drug IDs, and the per-ID tables
# under Cell-Line/gdsc_by_drug are split the same way. For Sorafenib and
# Paclitaxel the single ID the runners used to name covered only ~395 cell lines
# because each was re-screened under a new ID in GDSC2; pooling the IDs gives
# ~967, and smaller gains for the drugs that were already on a full ID. Of the
# seven drugs named at the time only the three below remain. CODE-AE never
# had this problem -- it matches the GDSC masters on drug *name*. The pooled
# tables (scripts/build_gdsc_union.py, same rule: average within a release,
# GDSC2 wins on a shared line) put the three methods on the same footing.
LEGACY_DRUG_FILES = {
    "5-Fluorouracil": "1073_5-Fluorouracil.csv",
    "Cisplatin": "1005_Cisplatin.csv",
    "Sorafenib": "30_Sorafenib.csv",
}
DRUG_FILES = {drug: f"{drug}.csv" for drug in LEGACY_DRUG_FILES}


def load_encoders(run_dir):
    """[(index, weights)] for every VAE a run saved, plus its gene list."""
    batches = sorted(glob.glob(os.path.join(run_dir, "**", "vae_batch_*.pkl"),
                               recursive=True))
    if not batches:
        raise SystemExit(f"no vae_batch_*.pkl under {run_dir}")
    encoders, genes, input_dim = [], None, None
    for path in batches:
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        genes = data["selected_genes"]
        input_dim = data["input_dim"]
        encoders.extend((i, w) for i, w in data["encoder_weights"] if w is not None)
    return sorted(encoders), genes, input_dim


def rank_transform(df):
    """The pipeline's own preprocessing: per-sample rank, scaled to [0, 1]."""
    ranked = df.rank(axis=1, method="average")
    return (ranked - 1) / (df.shape[1] - 1)


def latent_of(weights, X):
    """z_mean for X, using only the encoder's deterministic path.

    Weight layout, as saved by build_vae: two sigmoid hidden layers
    (6132->512, 512->256) then two heads off the same hidden state,
    z_mean at [4:6] and z_log_var at [6:8]. The pipeline reads z_mean, so the
    Sampling layer's noise never enters -- what differs between individuals is
    the learned weights.
    """
    h = X
    for i in range(0, len(weights) - 4, 2):
        z = h @ weights[i] + weights[i + 1]
        h = np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))),
                     np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))
    return h @ weights[-4] + weights[-3]


def cohort_labels(geo_drug_dir, drug=None):
    """[(cohort, expression_df, labels)] for one drug's evaluated cohorts.

    `GEO_for_test/<drug>/` holds more cohorts than the study reports, so the
    listing is filtered to the pairs in external_methods/evaluation_set.py --
    the same set the two runners score. `drug` defaults to the directory's own
    name, which is how both callers address it.
    """
    out = []
    if not os.path.isdir(geo_drug_dir):
        return out
    wanted = cohorts_for(drug or os.path.basename(os.path.normpath(geo_drug_dir)))
    for name in sorted(os.listdir(geo_drug_dir)):
        if wanted is not None and name not in wanted:
            continue
        directory = os.path.join(geo_drug_dir, name)
        expr = os.path.join(directory, "matrix_corrected.csv")
        clinical = os.path.join(directory, "cli.inf_.csv")
        if not (os.path.exists(expr) and os.path.exists(clinical)):
            continue
        info = pd.read_csv(clinical, encoding="latin1")
        label_col = next((c for c in info.columns
                          if c.lower() in ("response", "responder")), None)
        id_col = next((c for c in info.columns
                       if c.lower() in ("sample_id", "sample", "geo_accession")), None)
        if label_col is None or id_col is None:
            continue
        mapped = info[label_col].map({"Response": 1, "Non_response": 0,
                                      "R": 1, "NR": 0}).dropna()
        if mapped.nunique() < 2:
            continue
        labels = pd.Series(mapped.values, index=info.loc[mapped.index, id_col])
        out.append((name, pd.read_csv(expr, index_col=0), labels))
    return out


def resolve_strategy(run_dir, approach, ratio):
    """The strategy a run used, from its directory name unless overridden.

    Directories are named vaen_<approach>[_r<ratio>] by run_external_vaen.sh,
    e.g. vaen_combined_r30, and the published baseline is vaen_output_epochs200.
    """
    name = os.path.basename(os.path.normpath(run_dir))
    if approach is None:
        for candidate in ("combined", "oversample", "exclude", "weight"):
            if candidate in name:
                approach = candidate
                break
        else:
            approach = "baseline"
    if ratio is None:
        match = re.search(r"_r(\d+)", name)
        ratio = int(match.group(1)) / 100 if match else 0.5
    if approach not in ("oversample", "combined"):
        ratio = None
    return approach, ratio


def training_table(drug, expression, sample_col, approach, ratio):
    """(row positions, response, weights) after the strategy is applied.

    Mirrors train_drug_model in external_methods/vaen/vaen_model_cb.py, using
    that module's helpers: exclusion and duplication act on the drug-response
    table, so they change which cell lines -- and how many times each -- reach
    the regression. Duplicated rows carry a _dupN suffix and are looked up in
    the expression matrix by their base identifier.
    """
    heme_ids = identify_heme_samples(drug, sample_col)
    working = drug.copy()
    if approach == "exclude" and heme_ids:
        working = working[~working[sample_col].isin(heme_ids)].copy()
    elif approach in ("oversample", "combined") and heme_ids:
        working = oversample_heme_non_responders(
            working, heme_ids, target_non_respond_ratio=ratio,
            sample_col=sample_col, response_col="AUC")
        if approach == "combined":
            # the duplicates are hematological too, so the weights must see them
            heme_ids = {sid for sid in working[sample_col]
                        if str(sid).split("_dup")[0] in heme_ids}

    clean = working[[sample_col, "AUC"]].dropna()
    position = {sample: i for i, sample in enumerate(expression.index)}
    # train_drug_model takes the set of identifiers and sorts it. The order
    # decides nothing about the fit, but KFold(shuffle=True, random_state=42)
    # splits by position, so the held-out R^2 -- the selection criterion --
    # depends on it. Sort the same way or the ranking will not reproduce.
    kept = sorted({sid for sid in clean[sample_col]
                   if str(sid).split("_dup")[0] in position})
    rows = [position[str(sid).split("_dup")[0]] for sid in kept]

    indexed = clean.set_index(sample_col)
    indexed = indexed[~indexed.index.duplicated(keep="first")]
    response = indexed.loc[kept, "AUC"].values.astype(np.float64)

    weights = None
    if approach in ("weight", "combined") and heme_ids:
        weight_of = compute_class_weights_for_heme(
            working[working[sample_col].isin(kept)], heme_ids,
            sample_col, "AUC")
        weights = np.array([weight_of.get(sid, 1.0) for sid in kept])
    return rows, response, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="archive",
                        help="run directory, or 'archive' for the published "
                             "baseline under $VAEN_ARCHIVE")
    parser.add_argument("--drug", default="5-Fluorouracil", choices=sorted(DRUG_FILES))
    parser.add_argument("--n-vaes", type=int, default=100)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--approach", default=None,
                        choices=["baseline", "exclude", "weight",
                                 "oversample", "combined"],
                        help="the strategy this run used; inferred from the "
                             "run directory name when omitted")
    parser.add_argument("--oversample-ratio", type=float, default=None,
                        help="duplication target; inferred from the run "
                             "directory name when omitted")
    parser.add_argument("--n-folds", type=int, default=10,
                        help="folds for the held-out R^2, as the runs use")
    parser.add_argument("--n-jobs", type=int, default=8,
                        help="individuals scored in parallel")
    args = parser.parse_args()

    run_dir = (str(archive.require("VAEN_ARCHIVE") / "vaen_output_epochs200")
               if args.run == "archive" else args.run)
    approach, ratio = resolve_strategy(run_dir, args.approach,
                                       args.oversample_ratio)
    print(f"approach={approach}" + (f" ratio={ratio}" if ratio else ""))

    encoders, genes, _ = load_encoders(run_dir)
    encoders = encoders[:args.n_vaes]
    print(f"{len(encoders)} encoders from {run_dir}")

    expression = pd.read_csv(DATA["expression"], index_col=0)
    expression = expression.drop(columns=[c for c in ("source", "Source", "sample")
                                          if c in expression.columns])
    if expression.index.duplicated().any():
        expression = expression[~expression.index.duplicated(keep="first")]

    drug = pd.read_csv(os.path.join(str(DATA["drug_dir"]), DRUG_FILES[args.drug]))
    sample_col = next(c for c in drug.columns if c in ("ModelID", "SampleID"))
    drug = drug.dropna(subset=[sample_col, "AUC"]).drop_duplicates(sample_col)

    # The runs negate AUC before fitting, so a higher value means more
    # sensitive, and read the prediction directly at evaluation time.
    drug = drug.copy()
    drug["AUC"] = -drug["AUC"]

    rows, response, weights = training_table(drug, expression, sample_col,
                                             approach, ratio)
    X_train = rank_transform(expression[genes].iloc[rows]).values.astype("float32")
    print(f"{args.drug}: {len(rows)} training cell lines"
          + (f", weights {weights.min():.3f}-{weights.max():.3f}"
             if weights is not None else ""))

    cohorts = cohort_labels(os.path.join(str(DATA["geo_dir"]), args.drug))
    print(f"{len(cohorts)} external cohorts")
    if not cohorts:
        raise SystemExit("no cohorts to score")

    # Pre-align each cohort once; only the encoder changes per individual.
    prepared = []
    for name, expr, labels in cohorts:
        aligned = expr.T.reindex(columns=genes).fillna(0.0)
        common = aligned.index.intersection(labels.index)
        if len(common) < 5 or labels.loc[common].nunique() < 2:
            continue
        prepared.append((name, rank_transform(aligned.loc[common]).values.astype("float32"),
                         labels.loc[common].values))

    def score_one(item):
        """One individual: the run's own criterion, then its cohort AUROCs."""
        index, w = item
        latent = latent_of(w, X_train)
        if weights is not None:
            _, holdout = evaluate_vae_for_drug_weighted(
                (index, latent, response, weights, args.n_folds))
            # the runs refit the kept individual on a weight-proportional
            # resample, with a fixed seed of 42
            rng = np.random.RandomState(42)
            probability = weights / weights.sum()
            pick = rng.choice(len(latent), size=len(latent), replace=True,
                              p=probability)
            model = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42,
                                 max_iter=10000, n_jobs=1)
            model.fit(latent[pick], response[pick])
        else:
            _, holdout = evaluate_vae_for_drug(
                (index, latent, response, args.n_folds))
            model = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42,
                                 max_iter=10000, n_jobs=1)
            model.fit(latent, response)
        row = {"vae_idx": index, "holdout_r2": holdout}
        for name, matrix, labels in prepared:
            row[name] = roc_auc_score(labels, model.predict(latent_of(w, matrix)))
        return row

    records = []
    with ThreadPoolExecutor(max_workers=args.n_jobs) as pool:
        for n, row in enumerate(pool.map(score_one, encoders), 1):
            records.append(row)
            if n % 10 == 0:
                print(f"  {n}/{len(encoders)}")

    table = pd.DataFrame(records).set_index("vae_idx")
    cohort_cols = [c for c in table.columns if c != "holdout_r2"]
    table["mean_auroc"] = table[cohort_cols].mean(axis=1)

    output_dir = Path(args.output_dir or REPO / "analysis_output" / "vaen_selection")
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = "archive" if args.run == "archive" else Path(run_dir).name
    table.to_csv(output_dir / f"{tag}_{args.drug}.csv")

    print(f"\n{args.drug}, {len(table)} individuals\n")
    print(f"  mean AUROC over individuals : {table.mean_auroc.mean():.4f}")
    print(f"  spread (sd / min / max)     : {table.mean_auroc.std():.4f} / "
          f"{table.mean_auroc.min():.4f} / {table.mean_auroc.max():.4f}")
    rho, p = spearmanr(table.holdout_r2, table.mean_auroc)
    print(f"  selection criterion vs AUROC: rho={rho:+.3f} p={p:.3g}")
    best = table.holdout_r2.idxmax()
    print(f"  the individual the criterion picks: #{best} "
          f"-> AUROC {table.loc[best, 'mean_auroc']:.4f} "
          f"(rank {int((table.mean_auroc > table.loc[best, 'mean_auroc']).sum()) + 1}"
          f"/{len(table)})")
    print(f"\nwritten to {output_dir}/{tag}_{args.drug}.csv")


if __name__ == "__main__":
    main()
