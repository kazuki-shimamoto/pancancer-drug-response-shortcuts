#!/usr/bin/env python3
"""What VAEN scores if it never picks one autoencoder out of the hundred.

NEW CODE (not part of CODE-AE).
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "external_methods" / "vaen"))

# Everything about loading a run, rebuilding its training table and reading the
# cohorts already exists; importing it keeps the two analyses on one definition.
from vaen_selection_sensitivity import (  # noqa: E402
    DATA, DRUG_FILES, cohort_labels, latent_of, load_encoders, rank_transform,
    resolve_strategy, training_table,
)


def fit_one(latent, response, weights):
    """The Elastic Net the run would fit on this individual's latent space."""
    model = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42,
                         max_iter=10000, n_jobs=1)
    if weights is None:
        model.fit(latent, response)
        return model
    # the weighting arms fit on a weight-proportional resample, seed 42
    rng = np.random.RandomState(42)
    pick = rng.choice(len(latent), size=len(latent), replace=True,
                      p=weights / weights.sum())
    model.fit(latent[pick], response[pick])
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a run directory")
    ap.add_argument("--drug", default=None,
                    help="one drug; every drug the run trained, when omitted")
    ap.add_argument("--n-vaes", type=int, default=100)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--approach", default=None)
    ap.add_argument("--oversample-ratio", type=float, default=None)
    ap.add_argument("--output", default=None, help="write the rows here as CSV")
    ap.add_argument("--per-individual", default=None,
                    help="write each of the hundred AUROCs here as CSV, one row "
                         "per (drug, cohort, individual) -- the distribution the "
                         "summary columns above collapse")
    args = ap.parse_args()

    approach, ratio = resolve_strategy(args.run, args.approach,
                                       args.oversample_ratio)
    encoders, genes, _ = load_encoders(args.run)
    encoders = encoders[:args.n_vaes]

    expression = pd.read_csv(DATA["expression"], index_col=0)
    expression = expression.drop(columns=[c for c in ("source", "Source", "sample")
                                          if c in expression.columns])
    if expression.index.duplicated().any():
        expression = expression[~expression.index.duplicated(keep="first")]

    reported = read_reported(args.run)
    drugs = [args.drug] if args.drug else sorted(
        {d for d, _ in reported} & set(DRUG_FILES))
    print(f"{approach}{f' r{ratio}' if ratio else ''}, {len(encoders)} encoders, "
          f"{len(drugs)} drug(s)")

    rows, per_individual_rows = [], []
    for drug in drugs:
        table = pd.read_csv(os.path.join(str(DATA["drug_dir"]), DRUG_FILES[drug]))
        sample_col = next(c for c in table.columns if c in ("ModelID", "SampleID"))
        table = table.dropna(subset=[sample_col, "AUC"]).drop_duplicates(sample_col).copy()
        table["AUC"] = -table["AUC"]          # the runs' convention

        index, response, weights = training_table(table, expression,
                                                  sample_col, approach, ratio)
        X_train = rank_transform(expression[genes].iloc[index]).values.astype("float32")

        cohorts = []
        for name, expr, labels in cohort_labels(os.path.join(str(DATA["geo_dir"]), drug)):
            aligned = expr.T.reindex(columns=genes).fillna(0.0)
            common = aligned.index.intersection(labels.index)
            if len(common) < 5 or labels.loc[common].nunique() < 2:
                continue
            cohorts.append((name,
                            rank_transform(aligned.loc[common]).values.astype("float32"),
                            labels.loc[common].values))
        if not cohorts:
            continue

        def predict_one(item):
            _, w = item
            model = fit_one(latent_of(w, X_train), response, weights)
            return [model.predict(latent_of(w, matrix)) for _, matrix, _ in cohorts]

        with ThreadPoolExecutor(max_workers=args.n_jobs) as pool:
            per_individual = list(pool.map(predict_one, encoders))

        for position, (name, _, labels) in enumerate(cohorts):
            stack = np.vstack([p[position] for p in per_individual])
            mean_auroc = roc_auc_score(labels, stack.mean(axis=0))
            ranked = np.vstack([rankdata(row) for row in stack])
            rank_auroc = roc_auc_score(labels, ranked.mean(axis=0))
            singles = [roc_auc_score(labels, row) for row in stack]
            rows.append({
                "drug": drug, "cohort": name, "n_samples": len(labels),
                "n_individuals": len(stack),
                "ensemble_mean": mean_auroc,
                "ensemble_rank": rank_auroc,
                "individual_mean": float(np.mean(singles)),
                "individual_sd": float(np.std(singles, ddof=1)),
                "individual_min": float(np.min(singles)),
                "individual_max": float(np.max(singles)),
                "reported": reported.get((drug, name), float("nan")),
            })
            per_individual_rows.extend(
                {"drug": drug, "cohort": name, "individual": i, "auroc": value}
                for i, value in enumerate(singles))
            print(f"  {drug:<16}{name:<26} ensemble {mean_auroc:.4f} / rank "
                  f"{rank_auroc:.4f}   individuals {np.mean(singles):.4f}"
                  f" ({np.min(singles):.3f}-{np.max(singles):.3f})"
                  f"   run {rows[-1]['reported']:.4f}")

    if args.output and rows:
        with open(args.output, "w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.output}")

    if args.per_individual and per_individual_rows:
        with open(args.per_individual, "w", newline="") as handle:
            writer = csv.DictWriter(handle, list(per_individual_rows[0]))
            writer.writeheader()
            writer.writerows(per_individual_rows)
        print(f"wrote {args.per_individual} "
              f"({len(per_individual_rows)} individual AUROCs)")

    if rows:
        frame = pd.DataFrame(rows)
        print(f"\nover {len(frame)} (drug, cohort) pairs")
        for column, label in (("reported", "the run's kept individual"),
                              ("individual_mean", "mean of the 100 AUROCs"),
                              ("ensemble_mean", "ensemble, mean prediction"),
                              ("ensemble_rank", "ensemble, mean rank")):
            print(f"  {label:<28}{frame[column].mean():.4f}")


def read_reported(run_dir):
    """(drug, cohort) -> the AUROC the run itself wrote out."""
    out = {}
    for root, _, files in os.walk(run_dir):
        if "all_eval_results.csv" in files:
            with open(os.path.join(root, "all_eval_results.csv")) as handle:
                for row in csv.DictReader(handle):
                    if row.get("auc_roc") not in (None, "", "nan"):
                        out[(row["drug"], row["cohort"])] = float(row["auc_roc"])
    return out


if __name__ == "__main__":
    main()
