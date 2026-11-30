#!/usr/bin/env python3
"""Train one or more (model, drug, seed) combinations.

DERIVED FROM CODE-AE `drug_ft_hyper_main.py`.

Defaults to the study's 60-point hyper-parameter grid; pass one value to a
flag for a single point. Every setting overwrites the same
`target_classifier_<fold>.pt`, so re-run the chosen setting alone before
scoring.
"""

import argparse
import itertools
import json
import os
import pickle
import random
import sys
from collections import defaultdict
from copy import deepcopy

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

# Exclude Blood trains on its own re-standardised matrix. `paths` resolves the
# data root at import time and `dataloaders` imports it, so the choice has to be
# made before either -- hence this sitting above every other project import.
from shortcut_mitigation.feature_matrix import select_from_argv  # noqa: E402
select_from_argv()

from shortcut_mitigation import dataloaders, fine_tuning  # noqa: E402
from shortcut_mitigation.upstream import train_code_adv  # noqa: E402
from shortcut_mitigation import paths as data_config
from shortcut_mitigation.model_registry import (DRUGS, MANUSCRIPT_DRUGS,  # noqa: E402
                                                  MODELS, SEEDS, get)

# The grid the study searched: 3 x 10 x 2 = 60 settings per (model, drug, seed).
HYPERPARAM_GRID = {
    "pretrain_num_epochs": [0, 100, 300],
    "train_num_epochs": [100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000],
    "dop": [0.0, 0.1],
}

DEFAULT_TRAINING_PARAMS = {
    "unlabeled": {
        "batch_size": 64, "lr": 1e-4, "pretrain_num_epochs": 500,
        "train_num_epochs": 1000, "alpha": 1.0, "classifier_hidden_dims": [64, 32],
    },
    "labeled": {
        "classifier_hidden_dims": [64, 32], "batch_size": 64, "lr": 1e-4,
        "train_num_epochs": 2000, "decay_coefficient": 0.1,
    },
    "encoder_hidden_dims": [512, 256],
    "latent_dim": 128,
    "dop": 0.1,
}


def wrap_training_params(training_params, type="unlabeled"):
    """Flatten the nested params dict for one training stage (upstream helper)."""
    aux_dict = {k: v for k, v in training_params.items() if k not in ["unlabeled", "labeled"]}
    aux_dict.update(**training_params[type])
    return aux_dict


def dict_to_str(d):
    return "_".join([f"{k}_{v}" for k, v in d.items()])


def safe_make_dir(new_folder_name):
    os.makedirs(new_folder_name, exist_ok=True)


def hyperparam_settings(args):
    """Every (pretrain, train, dop) to run, in a fixed order.

    `dop` reaches the DSNAE encoder only -- the classifier head in
    fine_tuning.py is built without it -- but the encoder stays in train() mode
    during fine-tuning, so its dropout does affect the result.
    """
    return [{"pretrain_num_epochs": pre, "train_num_epochs": tr, "dop": dop}
            for pre, tr, dop in itertools.product(
                args.pretrain_epochs, args.train_epochs, args.dop)]


def train_one(model_config, drug, seed, args):
    """Run every hyper-parameter setting for one (model, drug, seed)."""
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gex_features_df = pd.read_csv(data_config.gex_feature_file, index_col=0)

    settings = hyperparam_settings(args)
    if len(settings) > 1:
        print(f"\n{len(settings)} hyper-parameter settings for "
              f"{model_config.key} / {drug} / seed {seed}.\n"
              "Each writes its own result json; the fold classifiers are shared,\n"
              "so re-run the chosen setting alone before scoring.\n")
    for index, hyperparams in enumerate(settings, start=1):
        if len(settings) > 1:
            print(f"--- setting {index}/{len(settings)}: {hyperparams} ---")
        train_setting(model_config, drug, seed, args,
                      gex_features_df, device, hyperparams)


def train_setting(model_config, drug, seed, args, gex_features_df, device,
                  hyperparams):
    """Pre-train the CODE-AE encoder, then fine-tune and evaluate over CV folds."""
    training_params = json.loads(json.dumps(DEFAULT_TRAINING_PARAMS))
    training_params["unlabeled"].update(hyperparams)
    if args.finetune_epochs is not None:
        training_params["labeled"]["train_num_epochs"] = args.finetune_epochs
    param_str = dict_to_str(hyperparams)

    run_root = os.path.join(args.output_root, model_config.key, f"seed_{seed}")
    # Upstream names the folder after the method, suffixed when the embedding is
    # L2-normalised. The published runs all used normalisation -- the original
    # entry point defaulted --norm to True and only `model_save/code_adv_norm/`
    # exists in the archived runs -- so this must follow the flag.
    method_name = "code_adv_norm" if args.norm_flag else "code_adv"
    method_save_folder = os.path.join(run_root, "model_save", method_name)
    training_params.update({
        "device": device,
        "input_dim": gex_features_df.shape[-1],
        "model_save_folder": os.path.join(method_save_folder, param_str),
        "es_flag": False,
        "retrain_flag": args.retrain_flag,  # refined below
        "norm_flag": args.norm_flag,
    })
    task_save_folder = os.path.join(method_save_folder, args.measurement, drug)
    safe_make_dir(training_params["model_save_folder"])
    safe_make_dir(task_save_folder)

    # Upstream `train_code_adv` only trains the domain-adaptation encoder when
    # retrain_flag is set; otherwise it loads `a_t_dsnae.pt` and raises if that
    # file is absent. The original entry point defaulted the flag to False, so a
    # first run had to be launched with --train or it would fail. Here the flag
    # is decided by whether a pre-trained encoder actually exists, so a fresh run
    # trains one and later runs reuse it -- same semantics, no footgun.
    pretrained_encoder = os.path.join(training_params["model_save_folder"], "a_t_dsnae.pt")
    retrain = args.retrain_flag or not os.path.exists(pretrained_encoder)
    training_params["retrain_flag"] = retrain
    print("pre-training encoder" if retrain
          else f"reusing pre-trained encoder: {pretrained_encoder}")

    print(f"\n{'='*70}\n{model_config.display_name}  |  drug={drug}  seed={seed}"
          f"  |  device={device}\n{'='*70}")

    random.seed(seed)

    # --- Stage 1: unsupervised domain-adaptation pre-training -----------------
    s_dataloaders, t_dataloaders = dataloaders.get_unlabeled_dataloaders(
        gex_features_df=gex_features_df,
        seed=seed,
        batch_size=training_params["unlabeled"]["batch_size"],
        ccle_only=True,
        exclude_hematologic=model_config.exclude_hematologic,  # [study]
    )
    encoder, histories = train_code_adv.train_code_adv(
        s_dataloaders=s_dataloaders, t_dataloaders=t_dataloaders,
        **wrap_training_params(training_params, type="unlabeled"))

    if retrain:
        with open(os.path.join(training_params["model_save_folder"],
                               "unlabel_train_history.pickle"), "wb") as f:
            for history in histories:
                pickle.dump(dict(history), f)

    # --- Stage 2: supervised fine-tuning over cell-line CV folds -------------
    ft_evaluation_metrics = defaultdict(list)
    generator = dataloaders.get_labeled_dataloader_generator(
        gex_features_df=gex_features_df,
        seed=seed,
        batch_size=training_params["labeled"]["batch_size"],
        drug=drug,
        ccle_measurement=args.measurement,
        threshold=args.a_thres,
        days_threshold=args.days_thres,
        n_splits=args.n_splits,
        model_config=model_config,  # [study] drives composition + weighting
    )

    for fold_count, (train_loader, val_loader, patient_loader) in enumerate(generator):
        _, ft_histories = fine_tuning.fine_tune_encoder(
            encoder=deepcopy(encoder),
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            test_dataloader=patient_loader,
            seed=fold_count,
            normalize_flag=args.norm_flag,
            metric_name=args.metric,
            task_save_folder=task_save_folder,
            **wrap_training_params(training_params, type="labeled"))

        best_index = ft_histories[-2]["best_index"]
        ft_evaluation_metrics["best_index"].append(best_index)
        for metric in ["auroc", "acc", "aps", "f1", "auprc"]:
            ft_evaluation_metrics[metric].append(ft_histories[-1][metric][best_index])

    results_path = os.path.join(task_save_folder, f"{param_str}_ft_evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(ft_evaluation_metrics, f)
    print(f"-> wrote {results_path}")
    return ft_evaluation_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train a CODE-AE variant under one training-data composition strategy.")
    parser.add_argument("--model", required=True,
                        help=f"model key, or 'all'. one of: {sorted(MODELS)}")
    parser.add_argument("--drug", default="all", nargs="+",
                        help=f"one or more drug ids, or 'all' for every one of: "
                             f"{list(DRUGS)}. The manuscript uses "
                             f"{list(MANUSCRIPT_DRUGS)}")
    parser.add_argument("--seed", default="all",
                        help=f"random seed, or 'all'. the study used: {list(SEEDS)}")
    parser.add_argument("--output-root", default="runs",
                        help="where checkpoints and result json are written")
    parser.add_argument("--device", default=None, help="e.g. cuda:0 (default: auto)")
    parser.add_argument("--measurement", default="AUC", choices=["AUC", "LN_IC50"])
    parser.add_argument("--metric", default="auroc", choices=["auroc", "auprc"])
    parser.add_argument("--n-splits", type=int, default=5,
                        help="cross-validation folds (5 in the manuscript)")
    parser.add_argument("--a-thres", dest="a_thres", type=float, default=None)
    parser.add_argument("--days-thres", dest="days_thres", type=float, default=None)
    parser.add_argument("--retrain-flag", action="store_true",
                        help="force re-training the encoder even if one is cached")
    # L2-normalise the shared embedding before the classifier head. The published
    # runs used this (upstream's own default); --no-norm turns it off.
    norm_group = parser.add_mutually_exclusive_group()
    norm_group.add_argument("--norm", dest="norm_flag", action="store_true")
    norm_group.add_argument("--no-norm", dest="norm_flag", action="store_false")
    parser.set_defaults(norm_flag=True)
    # Overrides, mainly for smoke tests. Leaving these unset reproduces the
    # manuscript's settings; setting them does not.
    # One or more values each; the run covers their product. Giving one value
    # to all three runs a single setting.
    parser.add_argument("--pretrain-epochs", type=int, nargs="+",
                        default=HYPERPARAM_GRID["pretrain_num_epochs"],
                        help=f"pretraining epochs "
                             f"(default: {HYPERPARAM_GRID['pretrain_num_epochs']})")
    parser.add_argument("--train-epochs", type=int, nargs="+",
                        default=HYPERPARAM_GRID["train_num_epochs"],
                        help=f"adversarial training epochs "
                             f"(default: {HYPERPARAM_GRID['train_num_epochs']})")
    parser.add_argument("--dop", type=float, nargs="+",
                        default=HYPERPARAM_GRID["dop"],
                        help=f"encoder dropout "
                             f"(default: {HYPERPARAM_GRID['dop']})")
    parser.add_argument("--finetune-epochs", type=int, default=None,
                        help=f"override fine-tuning epochs "
                             f"(manuscript: {DEFAULT_TRAINING_PARAMS['labeled']['train_num_epochs']})")
    args = parser.parse_args()

    models = sorted(MODELS) if args.model == "all" else [args.model]
    drugs = (list(DRUGS) if args.drug in ("all", ["all"])
             else list(args.drug) if isinstance(args.drug, list) else [args.drug])
    seeds = list(SEEDS) if args.seed == "all" else [int(args.seed)]
    # resolve every key before training, so a typo fails now and not in an hour
    model_configs = [get(key) for key in models]

    n_settings = len(hyperparam_settings(args))
    n_runs = len(models) * len(drugs) * len(seeds)
    print(f"{n_runs} (model, drug, seed) combination{'' if n_runs == 1 else 's'}"
          f" x {n_settings} hyper-parameter setting"
          f"{'' if n_settings == 1 else 's'} = {n_runs * n_settings} training "
          f"run{'' if n_runs * n_settings == 1 else 's'}.\n")

    print(data_config.describe())
    data_config.require_data()

    # models outermost, then seeds: the domain-adaptation encoder is shared by
    # every drug within one (model, seed), so only the first drug of each pays
    # the pre-training cost.
    for model_config in model_configs:
        for seed in seeds:
            for drug in drugs:
                train_one(model_config, drug, seed, args)


if __name__ == "__main__":
    main()
