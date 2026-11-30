#!/usr/bin/env python3
"""Loading CODE-AE's trained autoencoders and reading the shared code out.
"""
import glob
import gzip
import json
import os

import numpy as np
import pandas as pd
import torch

SEEDS = [1, 2, 3, 4, 2020]


def domain_split(frame, data_config):
    """CCLE and TCGA rows, split the way get_unlabeled_dataloaders splits them."""
    with gzip.open(data_config.xena_sample_file) as handle:
        xena = pd.read_csv(handle, sep="\t", index_col=0)
    tcga = xena.index.intersection(frame.index)
    ccle = frame.index.difference(tcga)
    return frame.loc[ccle], frame.loc[tcga]


def best_setting(model_dir, seed, per_drug=False):
    """The upstream setting whose fine-tuning JSON records the best mean AUROC.

    A seed trains several settings and the fine-tuning writes one evaluation
    JSON per (seed, drug) naming the setting it used. `per_drug` keeps every
    (seed, drug) pair instead of the single best.
    """
    pattern = os.path.join(model_dir, f"seed_{seed}", "model_save",
                           "code_adv_norm", "AUC", "*",
                           "*_ft_evaluation_results.json")
    found = []
    for path in glob.glob(pattern):
        param = os.path.basename(path).replace("_ft_evaluation_results.json", "")
        drug = os.path.basename(os.path.dirname(path))
        auroc = json.load(open(path)).get("auroc")
        if auroc:
            found.append((param, drug, float(np.mean(auroc))))
    if not found:
        return []
    return found if per_drug else [max(found, key=lambda r: r[2])]


def load_pair(model_dir, seed, param):
    """The two autoencoders of one setting, rebuilt and loaded.

    `code_adv_norm` is the method trained with --norm, so `norm_flag` is True
    and `s_encode` returns the code L2-normalised. That is kept because it is
    what the trained model applies.
    """
    from dsn_ae import DSNAE
    from mlp import MLP

    base = os.path.join(model_dir, f"seed_{seed}", "model_save",
                        "code_adv_norm", param)
    dop = float(param.rsplit("dop_", 1)[1]) if "dop_" in param else 0.1

    out = []
    for name in ("a_s_dsnae.pt", "a_t_dsnae.pt"):
        state = torch.load(os.path.join(base, name), map_location="cpu",
                           weights_only=False)
        if not isinstance(state, dict):
            state.eval()
            out.append(state)
            continue
        input_dim = state["shared_encoder.module.0.0.weight"].shape[1]
        latent_dim = state["shared_encoder.output_layer.0.weight"].shape[0]
        hidden = []
        i = 0
        while f"shared_encoder.module.{i}.0.weight" in state:
            hidden.append(state[f"shared_encoder.module.{i}.0.weight"].shape[0])
            i += 1
        shared_encoder = MLP(input_dim=input_dim, output_dim=latent_dim,
                             hidden_dims=hidden, dop=dop)
        decoder = MLP(input_dim=2 * latent_dim, output_dim=input_dim,
                      hidden_dims=hidden[::-1], dop=dop)
        module = DSNAE(shared_encoder=shared_encoder, decoder=decoder,
                       input_dim=input_dim, latent_dim=latent_dim,
                       hidden_dims=hidden, dop=dop, norm_flag=True)
        missing, unexpected = module.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise SystemExit(f"{name}: missing {missing}, unexpected {unexpected}")
        module.eval()
        out.append(module)
    return out


def shared_code(module, matrix):
    """The shared half of the code. The private half is left out on purpose."""
    with torch.no_grad():
        return module.s_encode(
            torch.tensor(np.asarray(matrix), dtype=torch.float32)).cpu().numpy()
