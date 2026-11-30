"""Class weighting (Approach 2b of the manuscript).

NEW CODE (not part of CODE-AE).
"""

import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from .cancer_types import HEMATOLOGIC_PRIMARY_DISEASES_CCLE, original_sample_id


def _balanced_weights(n_positive, n_negative, smoothing, min_weight, max_weight):
    """Smoothed, clipped inverse-frequency weights for one binary group."""
    pos = n_positive + smoothing
    neg = n_negative + smoothing
    total = pos + neg
    return (
        float(np.clip(total / (2 * pos), min_weight, max_weight)),
        float(np.clip(total / (2 * neg), min_weight, max_weight)),
    )


def compute_sample_weights(
    labels,
    ccle_sample_info,
    sample_index,
    scope="hematologic",
    smoothing=2.0,
    min_weight=0.33,
    max_weight=3.0,
    verbose=True,
):
    """Per-sample loss weights correcting within-cancer-type class imbalance.

    :param labels: Series of 0/1 labels indexed by sample id.
    :param ccle_sample_info: CCLE sample_info frame (DepMap_ID index or column).
    :param sample_index: the training-set index, in the order the model sees it.
    :param scope: ``"hematologic"`` weights only Leukemia/Lymphoma/Myeloma
        samples and leaves every solid-cancer sample at 1.0 (the manuscript's
        "Blood ... + Class Weight" and "Blood Class Weight Only" models).
        ``"per_cancer_type"`` weights every cancer type independently (its
        "All 30% Duplication + Class Weight").
    :returns: ``(sample_weights, weight_info)`` -- a float array aligned with
        `sample_index`, and a dict of diagnostics for logging.
    """
    if "DepMap_ID" in ccle_sample_info.columns:
        ccle_sample_info = ccle_sample_info.set_index("DepMap_ID")

    sample_index = list(sample_index)
    weights = np.ones(len(sample_index), dtype=float)

    cancer_type_of = {}
    for sample_id in sample_index:
        source = original_sample_id(sample_id)
        cancer_type_of[sample_id] = (
            ccle_sample_info.loc[source, "primary_disease"]
            if source in ccle_sample_info.index
            else "Unknown"
        )

    if scope == "hematologic":
        # One pooled group; solid cancers keep weight 1.0.
        members = {
            "Hematologic": [
                s for s in sample_index
                if cancer_type_of[s] in HEMATOLOGIC_PRIMARY_DISEASES_CCLE
            ]
        }
    elif scope == "per_cancer_type":
        members = {}
        for sample_id in sample_index:
            members.setdefault(cancer_type_of[sample_id], []).append(sample_id)
        members.pop("Unknown", None)
    else:
        raise ValueError(f"unknown scope: {scope!r}")

    position = {sample_id: i for i, sample_id in enumerate(sample_index)}
    group_info = {}

    for name, group_samples in members.items():
        if not group_samples:
            continue
        group_labels = labels.loc[group_samples]
        n_responders = int((group_labels == 1).sum())
        n_non_responders = int((group_labels == 0).sum())
        if n_responders == 0 or n_non_responders == 0:
            # Undefined ratio; leave this group unweighted.
            continue

        weight_r, weight_nr = _balanced_weights(
            n_responders, n_non_responders, smoothing, min_weight, max_weight
        )
        for sample_id in group_samples:
            weights[position[sample_id]] = (
                weight_r if labels.loc[sample_id] == 1 else weight_nr
            )

        group_info[name] = {
            "n_r": n_responders,
            "n_nr": n_non_responders,
            "ratio_r": n_responders / (n_responders + n_non_responders),
            "weight_r": weight_r,
            "weight_nr": weight_nr,
        }

    # Rescale to mean 1.0 so total loss magnitude matches the unweighted run.
    mean_weight = weights.mean()
    if mean_weight > 0:
        weights = weights / mean_weight

    weight_info = {
        "scope": scope,
        "smoothing": smoothing,
        "min_weight": min_weight,
        "max_weight": max_weight,
        "n_samples": len(sample_index),
        "groups": group_info,
    }

    if verbose:
        print(f"\n=== Class weighting (scope={scope}) ===")
        for name, info in sorted(group_info.items()):
            print(f"  {name}: R={info['n_r']}, NR={info['n_nr']} "
                  f"({info['ratio_r']:.1%} R) -> w_R={info['weight_r']:.3f}, "
                  f"w_NR={info['weight_nr']:.3f}")
        print(f"  weights after normalisation: "
              f"[{weights.min():.3f}, {weights.max():.3f}], mean={weights.mean():.3f}\n")

    return weights, weight_info


class WeightedBCEWithLogitsLoss(nn.Module):
    """BCE-with-logits accepting an optional per-sample weight vector.

    `nn.BCEWithLogitsLoss` supports a per-*class* `pos_weight`, but the weights
    here vary per sample (they depend on the sample's cancer type as well as its
    label), so the reduction is done manually.
    """

    def forward(self, logits, targets, sample_weights=None):
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        if sample_weights is None:
            return loss.mean()
        return (loss * sample_weights.unsqueeze(1)).mean()
