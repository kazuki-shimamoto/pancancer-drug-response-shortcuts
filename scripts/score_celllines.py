#!/usr/bin/env python3
"""Score trained classifiers on cell lines, per cancer type.

DERIVED FROM the study's `my_calculate_predicted_score.py`, which existed as

These scores are in-sample, not a held-out evaluation;
`evaluate_patients.py` is. Writes per (classifier, cancer type) AUROC and
per-sample scores under `<out>/prediction_results_<drug>/`.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

# Exclude Blood's matrix has its own gene count, which `input_dim` below reads,
# so the data root has to be chosen before `paths` resolves it at import time.
from shortcut_mitigation.feature_matrix import select_from_argv  # noqa: E402
select_from_argv()

from shortcut_mitigation import paths as data_config
from shortcut_mitigation.model_registry import DRUGS, MODELS, SEEDS, get

# Cancer types as named by CCLE `primary_disease`, after filename sanitisation.
ALL_CANCER_TYPES = [
    "Lung_Cancer", "Leukemia", "Breast_Cancer", "Colon_Colorectal_Cancer", "Lymphoma",
    "Brain_Cancer", "Skin_Cancer", "Ovarian_Cancer", "Esophageal_Cancer",
    "Pancreatic_Cancer", "Gastric_Cancer", "Head_and_Neck_Cancer", "Bladder_Cancer",
    "Kidney_Cancer", "Myeloma", "Bone_Cancer", "Liver_Cancer",
    "Endometrial_Uterine_Cancer", "Neuroblastoma", "Cervical_Cancer",
]

# The TCGA-preprocessed drugs reuse the cell-line split of their base drug.
DRUG_DATA_ALIAS = {"tfu": "fu", "tgem": "gem"}


class TargetClassifier(nn.Module):
    """Inference-only rebuild of CODE-AE's shared encoder + classifier head.

    The checkpoints saved by `fine_tuning.fine_tune_encoder` are
    `EncoderDecoder(DSNAE_shared_encoder, MLP)` state dicts. Reconstructing the
    same module tree here lets us load them without the training machinery.
    Layer sizes must match `train_params`: encoder_hidden_dims [512, 256],
    latent_dim 128, classifier_hidden_dims [64, 32].

    The forward pass below leaves the embedding un-normalised, matching the
    study's scoring scripts. Training normalised it -- `EncoderDecoder.forward`
    applies `nn.functional.normalize(..., p=2, dim=1)` whenever `normalize_flag`
    is set, and every run set it (the checkpoints live under
    `model_save/code_adv_norm/`). Scoring the way training ran was measured and
    did not help: it improves cell lines by 0.014 but costs 0.047 on patient
    cohorts, because off distribution the embedding's norm carries most of the
    signal and normalising discards it.
    """

    def __init__(self, input_dim, shared_dim=128, classifier_dims=(64, 32)):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.module = nn.Sequential(
            nn.Sequential(nn.Linear(input_dim, 512), nn.ReLU()),
            nn.Sequential(nn.Linear(512, 256), nn.ReLU()),
        )
        self.encoder.output_layer = nn.Sequential(nn.Linear(256, shared_dim), nn.ReLU())

        self.decoder = nn.Module()
        self.decoder.module = nn.Sequential(
            nn.Sequential(nn.Linear(shared_dim, classifier_dims[0]), nn.ReLU()),
            nn.Sequential(nn.Linear(classifier_dims[0], classifier_dims[1]), nn.ReLU()),
        )
        self.decoder.output_layer = nn.Sequential(nn.Linear(classifier_dims[1], 1))

    def forward(self, x):
        z = self.encoder.output_layer(self.encoder.module(x))
        return torch.sigmoid(self.decoder.output_layer(self.decoder.module(z)))


def load_cancer_type(data_dir, cancer_type):
    """Return (features, labels, sample_ids, n_sensitive, n_resistant)."""
    frames, labels, sample_ids = [], [], []
    counts = {"Sensitive": 0, "Resistant": 0}
    for response, label in (("Sensitive", 1), ("Resistant", 0)):
        path = os.path.join(data_dir, f"{cancer_type}_{response}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, index_col=0)
        frames.append(df)
        counts[response] = len(df)
        labels.extend([label] * len(df))
        sample_ids.extend(df.index.tolist())
    if not frames:
        return None
    return (pd.concat(frames), np.array(labels), sample_ids,
            counts["Sensitive"], counts["Resistant"])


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

def evaluate_run(model_config, seed, args):
    """Score all five classifiers of one run across drugs and cancer types."""
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_root = os.path.join(args.runs_root, model_config.key, f"seed_{seed}")
    checkpoint_root = _find_checkpoint_root(run_root, args.measurement)
    output_root = os.path.join(run_root, "scores")
    eval_data_root = args.eval_data_root or data_config.extra_data_folder

    print(f"\n{'='*70}\n{model_config.display_name} | seed={seed} | device={device}\n{'='*70}")
    if not os.path.isdir(checkpoint_root):
        print(f"  no checkpoints under {checkpoint_root}; skipping")
        return

    input_dim = pd.read_csv(data_config.gex_feature_file, index_col=0, nrows=1).shape[1]

    for drug in (DRUGS if args.drug == "all" else [args.drug]):
        data_dir = os.path.join(
            eval_data_root, f"gene_expr_{DRUG_DATA_ALIAS.get(drug, drug)}_each_cancer")
        if not os.path.isdir(data_dir):
            print(f"  {drug}: no eval data at {data_dir} "
                  f"(run prepare_cellline_groups.py first); skipping")
            continue

        output_dir = os.path.join(output_root, f"prediction_results_{drug}")
        os.makedirs(output_dir, exist_ok=True)
        rows = []

        for classifier_num in range(args.n_classifiers):
            checkpoint = os.path.join(checkpoint_root, drug,
                                      f"target_classifier_{classifier_num}.pt")
            if not os.path.exists(checkpoint):
                print(f"  {drug} clf{classifier_num}: missing {checkpoint}; skipping")
                continue

            model = TargetClassifier(input_dim=input_dim,
)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            model.to(device).eval()

            pooled_labels, pooled_scores = [], []

            for cancer_type in ALL_CANCER_TYPES:
                loaded = load_cancer_type(data_dir, cancer_type)
                if loaded is None:
                    continue
                features, y_true, sample_ids, n_sen, n_res = loaded

                with torch.no_grad():
                    scores = model(
                        torch.FloatTensor(features.values).to(device)
                    ).cpu().numpy().squeeze()
                scores = np.atleast_1d(scores)

                pd.DataFrame({
                    "Sample_ID": sample_ids,
                    "Drug": drug,
                    "Tissue": cancer_type,
                    "True_Label": y_true,
                    "Predicted_Score": scores,
                }).to_csv(
                    os.path.join(output_dir,
                                 f"prediction_results_{cancer_type}_{classifier_num}.csv"),
                    index=False)

                pooled_labels.extend(y_true)
                pooled_scores.extend(scores)

                total = len(y_true)
                auc, note = None, ""
                if len(set(y_true)) >= 2:
                    try:
                        auc = roc_auc_score(y_true, scores)
                    except ValueError as exc:
                        note = str(exc)
                else:
                    # e.g. myeloma is 100% responder for 5-FU: AUROC undefined.
                    note = "Only one class"

                rows.append({
                    "Drug": drug, "Classifier": classifier_num, "Cancer_Type": cancer_type,
                    "AUC": auc, "N_Total": total, "N_Sensitive": n_sen, "N_Resistant": n_res,
                    "Ratio_Sensitive": n_sen / total if total else 0,
                    "Ratio_Resistant": n_res / total if total else 0,
                    "Note": note,
                })

            # Pooled row: this is the "pan-cancer" figure Table 3 contrasts
            # against the mean of the per-cancer-type AUROCs above.
            if len(set(pooled_labels)) >= 2:
                total = len(pooled_labels)
                n_sen = int(sum(pooled_labels))
                rows.append({
                    "Drug": drug, "Classifier": classifier_num, "Cancer_Type": "Pan-Cancer",
                    "AUC": roc_auc_score(pooled_labels, pooled_scores),
                    "N_Total": total, "N_Sensitive": n_sen, "N_Resistant": total - n_sen,
                    "Ratio_Sensitive": n_sen / total,
                    "Ratio_Resistant": (total - n_sen) / total,
                    "Note": "Aggregated",
                })

        if rows:
            summary_path = os.path.join(
                output_dir, f"auc_summary_all_cancers_{drug}.csv")
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            print(f"  {drug}: wrote {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help=f"model key, or 'all'. one of: {sorted(MODELS)}")
    parser.add_argument("--seed", default="all")
    parser.add_argument("--drug", default="all")
    parser.add_argument("--runs-root", default="runs",
                        help="root passed to train_model.py --output-root")
    parser.add_argument("--eval-data-root", default=None,
                        help="where gene_expr_<drug>_each_cancer/ live "
                             "(default: the extra-data root). The archived tree "
                             "keeps them under <run>/data/my_dat, so pass that "
                             "to score against it.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--measurement", default="AUC")
    parser.add_argument("--n-classifiers", type=int, default=5)
    args = parser.parse_args()

    models = sorted(MODELS) if args.model == "all" else [args.model]
    # resolve every key before scoring, so a typo fails now
    model_configs = [get(key) for key in models]
    seeds = list(SEEDS) if args.seed == "all" else [int(args.seed)]
    for model_config in model_configs:
        for seed in seeds:
            evaluate_run(model_config, seed, args)


if __name__ == "__main__":
    main()
