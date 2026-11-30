#!/usr/bin/env python3
"""Score trained classifiers on the 11 external patient cohorts.

DERIVED FROM the study's `codeae_prediction_pipeline.py` and `cal_auroc.py`.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))

from score_celllines import TargetClassifier
from results_io import find_cohort_dir

# Exclude Blood trains on its own re-standardised matrix, and the data root
# must be chosen before `paths` resolves it at import time.
from shortcut_mitigation.feature_matrix import select_from_argv
select_from_argv()

from shortcut_mitigation import paths as data_config
from shortcut_mitigation.model_registry import MODELS, SEEDS, get

# Per-cohort facts that used to be hard-coded in 11 copies of the pipeline.
COHORT_SPECS = {
    "CTR_Microarray_48-I":   {"drug": "fu",  "platform": "microarray", "label": "Breast_5-FU"},
    "CTR_Microarray_89-I":   {"drug": "fu",  "platform": "microarray", "label": "Breast_5-FU"},
    "CTR_Microarray_91-I":   {"drug": "fu",  "platform": "microarray", "label": "Colorectal_5-FU"},
    "CTR_Microarray_119-I":  {"drug": "sor", "platform": "microarray", "label": "Liver_Sorafenib"},
    "CTR_Microarray_150-I":  {"drug": "fu",  "platform": "microarray", "label": "Breast_5-FU"},
    "CTR_Microarray_163-I":  {"drug": "fu",  "platform": "microarray", "label": "Esophageal_5-FU"},
    "CTR_Microarray_208-I":  {"drug": "cis", "platform": "microarray", "label": "Lung_Cisplatin"},
    "CTR_Microarray_230-II": {"drug": "fu",  "platform": "microarray", "label": "Stomach_5-FU"},
    "CTR_RNAseq_38-I":       {"drug": "tem", "platform": "rnaseq",     "label": "Lung_Temozolomide"},
    "CTR_RNAseq_202-I":      {"drug": "gem", "platform": "rnaseq",     "label": "Pancreatic_Gemcitabine"},
    "CTR_RNAseq_213-I":      {"drug": "gem", "platform": "rnaseq",     "label": "Bladder_Gemcitabine"},
}

RESPONSE_LABEL_MAP = {"Response": 1, "Non_response": 0}


def robust_read_csv(path, **kwargs):
    """Some cohort files are cp932-encoded rather than UTF-8."""
    try:
        return pd.read_csv(path, encoding="utf-8", **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp932", **kwargs)


# CTR-DB ships only matrix_.csv and cli.inf_.csv. Three more files are needed to
# score a cohort, and every cohort directory in the study's working tree held an
# identical copy of each, so they are kept once under configs/cohort_scoring/:
#   gene_list_codeae.txt         the 1,426 genes CODE-AE's classifier expects
#   standardization_params.csv   per-gene mean and s.d. from uq1000_feature.csv
#   gene_lengths.csv             gene lengths in bp, for the RNA-seq cohorts only
# None depends on the cohort: each has one checksum across all eleven. They
# describe the model and the training matrix, not the patients. --cohort-inputs
# reads them from elsewhere, for instance an archived cohort directory.
COHORT_INPUTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs", "cohort_scoring")


def cohort_input(cohort_dir, filename, fallback_root=None):
    """`filename` from the cohort directory, else from the shared copies.

    An archived cohort directory carries its own; one unpacked from CTR-DB does
    not. Returns None when neither has it, which only `gene_lengths.csv` is
    allowed to be.
    """
    own = os.path.join(cohort_dir, filename)
    if os.path.exists(own):
        return own
    shared = os.path.join(fallback_root or COHORT_INPUTS, filename)
    return shared if os.path.exists(shared) else None


def standardization_params(cache_path):
    """Per-gene mean/std of the CCLE training matrix, cached to `cache_path`."""
    if os.path.exists(cache_path):
        params = pd.read_csv(cache_path, index_col=0)
        return params["mean"], params["std"]

    training = pd.read_csv(data_config.gex_feature_file, index_col=0)
    mean_series, std_series = training.mean(), training.std()
    pd.DataFrame({"mean": mean_series, "std": std_series}).to_csv(cache_path)
    return mean_series, std_series


def compute_log_tpm(raw_counts, gene_lengths, base="e"):
    """TPM-normalise raw RNA-seq counts (genes x samples), then log(TPM + 1).

    :param base: ``"e"`` reproduces the original pipeline, which used
        `np.log1p` (natural log). ``"2"`` uses log2, matching how CCLE training
        features and the microarray cohorts are scaled. The two differ by a
        constant factor of 1/ln2 = 1.4427; that factor is absorbed by per-gene
        z-scoring but *not* by the legacy standardisation, which divides by
        statistics taken from a differently-scaled matrix.
    """
    gene_length_bp = dict(zip(gene_lengths["Gene"], gene_lengths["Length_bp"])) \
        if "Gene" in gene_lengths.columns \
        else gene_lengths.iloc[:, 0].to_dict()

    valid_genes = [g for g in raw_counts.index if g in gene_length_bp]
    counts = raw_counts.loc[valid_genes]
    lengths_kb = np.array([gene_length_bp[g] / 1000.0 for g in valid_genes])

    rpk = counts.div(lengths_kb, axis=0)
    tpm = rpk.div(rpk.sum(axis=0) / 1e6, axis=1)
    return np.log2(tpm + 1) if base == "2" else np.log1p(tpm)


def build_model_input(cohort_dir, spec, mean_series, std_series,
                      inputs_root=None):
    """Cohort expression aligned to CODE-AE's gene list, as the study scored it.

    RNA-seq counts become ln(TPM + 1), then every gene is divided by the
    statistics in `standardization_params.csv`. Those statistics come from
    `uq1000_feature.csv`, which is already z-scored per gene within each domain,
    so their means are ~0 and their standard deviations ~1 and the division is
    close to a no-op: cohort expression reaches the classifier as raw log values
    with a mean of roughly +4 to +7, against training data centred on 0. This is
    what produced the published numbers and is kept so they reproduce.
    """
    gene_list_path = cohort_input(cohort_dir, "gene_list_codeae.txt", inputs_root)
    if gene_list_path is None:
        raise SystemExit(
            f"gene_list_codeae.txt is in neither {cohort_dir} nor "
            f"{inputs_root or COHORT_INPUTS}. CTR-DB does not ship it; see "
            f"pass --cohort-inputs to point at a directory that has it.")
    with open(gene_list_path) as handle:
        target_genes = [line.strip() for line in handle if line.strip()]

    matrix = robust_read_csv(os.path.join(cohort_dir, "matrix_.csv"), index_col=0)

    if spec["platform"] == "rnaseq":
        lengths_path = cohort_input(cohort_dir, "gene_lengths.csv", inputs_root)
        if lengths_path is not None:
            gene_lengths = robust_read_csv(lengths_path)
            matrix = compute_log_tpm(matrix, gene_lengths, base="e").T
        else:
            print("    warning: gene_lengths.csv missing; using matrix as given")
            matrix = matrix.T if matrix.shape[0] > matrix.shape[1] else matrix
    else:
        matrix = matrix.T if set(target_genes) & set(matrix.index) else matrix

    present = [g for g in target_genes if g in matrix.columns]
    aligned = pd.DataFrame(0.0, index=matrix.index, columns=target_genes)
    for gene in present:
        aligned[gene] = matrix[gene]

    result = aligned.copy()
    for gene in target_genes:
        mean = mean_series.get(gene)
        std = std_series.get(gene)
        if mean is not None and std is not None and std > 0:
            result[gene] = (aligned[gene] - mean) / std
        else:
            result[gene] = 0.0
    return result


def _find_checkpoint_root(run_root, measurement):
    """Locate the trained classifiers, whichever normalisation setting was used.

    Upstream writes to `model_save/code_adv_norm/` when the embedding is
    L2-normalised (the setting all published runs used) and `model_save/code_adv/`
    otherwise. Prefer the normalised folder, matching training's default.
    """
    for method_name in ("code_adv_norm", "code_adv"):
        candidate = os.path.join(run_root, "model_save", method_name, measurement)
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(run_root, "model_save", "code_adv_norm", measurement)

def evaluate_cohort(cohort, spec, cohort_dir, checkpoint_root, n_classifiers, device,
                    summary_name="auroc_summary.csv",
                    output_dir=None, inputs_root=None):
    """Predicted scores and AUROC for each fold classifier on one cohort.

    :param output_dir: where to write results. Defaults to `cohort_dir`, which
        is what the original pipeline did. Point it elsewhere to evaluate an
        archived run without writing into it -- an archive should stay read-only.
    """
    output_dir = output_dir or cohort_dir
    os.makedirs(output_dir, exist_ok=True)
    clinical_path = os.path.join(cohort_dir, "cli.inf_.csv")
    if not os.path.exists(clinical_path):
        print(f"  {cohort}: no clinical file; skipping")
        return None

    clinical = robust_read_csv(clinical_path)
    clinical["true_label"] = clinical["Response"].map(RESPONSE_LABEL_MAP)
    clinical = clinical.dropna(subset=["true_label"])

    params_path = cohort_input(cohort_dir, "standardization_params.csv", inputs_root)
    if params_path is None:
        raise SystemExit(
            f"standardization_params.csv is in neither {cohort_dir} nor "
            f"{inputs_root or COHORT_INPUTS}. CTR-DB does not ship it; see "
            f"pass --cohort-inputs to point at a directory that has it.")
    mean_series, std_series = standardization_params(params_path)
    model_input = build_model_input(cohort_dir, spec, mean_series, std_series,
                                    inputs_root)

    rows = []
    for classifier_num in range(n_classifiers):
        checkpoint = os.path.join(checkpoint_root, spec["drug"],
                                  f"target_classifier_{classifier_num}.pt")
        if not os.path.exists(checkpoint):
            rows.append({"Classifier": f"Classifier_{classifier_num}", "AUROC": None,
                         "N_Samples": 0, "Note": "File not found"})
            continue

        model = TargetClassifier(input_dim=model_input.shape[1])
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.to(device).eval()

        with torch.no_grad():
            scores = model(
                torch.FloatTensor(model_input.values).to(device)
            ).cpu().numpy().flatten()

        predicted = pd.DataFrame({"Sample_id": model_input.index,
                                  "Predicted_score": scores})
        suffix = ""
        out_dir = os.path.join(output_dir, f"result_classifier_{classifier_num}{suffix}")
        os.makedirs(out_dir, exist_ok=True)
        predicted.to_csv(os.path.join(out_dir, "predicted_score.csv"), index=False)

        merged = predicted.merge(clinical, on="Sample_id", how="inner")
        if merged.empty:
            rows.append({"Classifier": f"Classifier_{classifier_num}", "AUROC": None,
                         "N_Samples": 0, "Note": "No matched samples"})
            continue

        try:
            auroc = roc_auc_score(merged["true_label"].values,
                                  merged["Predicted_score"].values)
            note = "Success"
        except ValueError as exc:
            auroc, note = None, f"Error: {exc}"

        rows.append({"Classifier": f"Classifier_{classifier_num}", "AUROC": auroc,
                     "N_Samples": len(merged), "Note": note})

    results = pd.DataFrame(rows)
    valid = results["AUROC"].dropna()
    if len(valid):
        summary = pd.DataFrame([
            {"Classifier": "--- Summary ---", "AUROC": "", "N_Samples": "", "Note": ""},
            {"Classifier": "Mean", "AUROC": valid.mean(), "N_Samples": "", "Note": ""},
            {"Classifier": "Std", "AUROC": valid.std(), "N_Samples": "", "Note": ""},
            {"Classifier": "Max", "AUROC": valid.max(), "N_Samples": "", "Note": ""},
            {"Classifier": "Min", "AUROC": valid.min(), "N_Samples": "", "Note": ""},
        ])
        results = pd.concat([results, summary], ignore_index=True)

    path = os.path.join(output_dir, summary_name)
    results.to_csv(path, index=False)
    mean_text = f"{valid.mean():.4f}" if len(valid) else "n/a"
    print(f"  {cohort} ({spec['label']}): mean AUROC = {mean_text} -> {path}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help=f"model key, or 'all'. one of: {sorted(MODELS)}")
    parser.add_argument("--seed", default="all")
    parser.add_argument("--cohort", default="all",
                        help=f"cohort id or 'all'. one of {list(COHORT_SPECS)}")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--output-root", default="runs",
                        help="results go to <root>/<model>/seed_<n>/scores/ctr_db/"
                             "<cohort>/, one place per model and seed "
                             "(default: runs)")
    parser.add_argument("--in-place", action="store_true",
                        help="write into the cohort directory instead, as the "
                             "original pipeline did. Every model and seed then "
                             "shares one file per cohort and overwrites the "
                             "last, so this is only for reproducing that "
                             "behaviour -- and never against an archive.")
    parser.add_argument("--checkpoint-root", default=None,
                        help="directory holding <drug>/target_classifier_*.pt. "
                             "Needed for the archived tree, whose layout is "
                             "<letter><n>/code/model_save/code_adv_norm/AUC/. "
                             "It names one model's checkpoints, so it cannot "
                             "be combined with --model all.")
    parser.add_argument("--ctr-db-root", default=None,
                        help="directory holding the cohort folders (default: "
                             "<extra-data root>/ctr_db). The archived tree "
                             "keeps a copy per run under "
                             "<run>/data/my_dat/ctr_db.")
    parser.add_argument("--cohort-inputs", default=None,
                        help="where gene_list_codeae.txt, "
                             "standardization_params.csv and gene_lengths.csv "
                             "live when a cohort directory has none of its own "
                             "(default: configs/cohort_scoring)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--measurement", default="AUC")
    parser.add_argument("--n-classifiers", type=int, default=5)
    args = parser.parse_args()

    models = sorted(MODELS) if args.model == "all" else [args.model]
    # resolve every key before scoring, so a typo fails now
    model_configs = [get(key) for key in models]
    if args.checkpoint_root and len(model_configs) > 1:
        raise SystemExit("--checkpoint-root names one model's checkpoints; "
                         "it cannot be combined with --model all.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seeds = list(SEEDS) if args.seed == "all" else [int(args.seed)]
    cohorts = list(COHORT_SPECS) if args.cohort == "all" else [args.cohort]

    # The cohorts do not vary by seed. The archived tree keeps a copy inside
    # each run; a checkout keeps one under the data root.
    ctr_db_root = args.ctr_db_root or data_config.ctr_db_folder

    for model_config in model_configs:
        for seed in seeds:
            run_root = os.path.join(args.runs_root, model_config.key, f"seed_{seed}")
            checkpoint_root = args.checkpoint_root or _find_checkpoint_root(run_root, args.measurement)

            print(f"\n{'='*70}\n{model_config.display_name} | seed={seed}\n{'='*70}")
            if not os.path.isdir(checkpoint_root):
                print(f"  no checkpoints at {checkpoint_root}; skipping")
                continue
            if not os.path.isdir(ctr_db_root):
                print(f"  no cohort data at {ctr_db_root}; skipping")
                continue

            for cohort in cohorts:
                # Tolerates directories named with U+2160 `Ⅰ` instead of ASCII `I`;
                # see results_io.find_cohort_dir.
                found = find_cohort_dir(ctr_db_root, cohort)
                if found is None:
                    print(f"  {cohort}: not present; skipping")
                    continue
                cohort_dir = str(found)
                summary = "auroc_summary.csv"
                # analysis/results_io.scores_dir resolves this and the archive's
                # own data/my_dat/, so one reader serves both. None means the
                # cohort directory, which only --in-place asks for.
                out_dir = (None if args.in_place else
                           os.path.join(args.output_root, model_config.key,
                                        f"seed_{seed}", "scores", "ctr_db", cohort))
                evaluate_cohort(cohort, COHORT_SPECS[cohort], cohort_dir,
                                checkpoint_root, args.n_classifiers, device,
                                inputs_root=args.cohort_inputs,
                                summary_name=summary,
                                output_dir=out_dir)


if __name__ == "__main__":
    main()
