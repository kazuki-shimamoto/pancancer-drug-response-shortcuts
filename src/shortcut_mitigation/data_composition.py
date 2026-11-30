"""Training-data composition strategies (Approach 1 and 2 of the manuscript).

NEW CODE (not part of CODE-AE).
"""

import numpy as np
import pandas as pd

from .cancer_types import (
    HEMATOLOGIC_PRIMARY_DISEASES_CCLE,
    HEMATOLOGIC_PRIMARY_DISEASES_TCGA,
    HEMATOLOGIC_PROJECTS_TCGA,
    is_hematologic_ccle,
    original_sample_id,
)


def exclude_hematologic_cell_lines(ccle_sample_info, candidate_samples):
    """Drop hematological cell lines from a candidate CCLE sample index.

    Returns `(kept_samples, dropped_samples)`.
    """
    info = ccle_sample_info.loc[
        candidate_samples.intersection(ccle_sample_info.index)
    ]
    dropped = info[is_hematologic_ccle(info, use_lineage=True)].index
    return candidate_samples.difference(dropped), dropped


def exclude_hematologic_tcga_samples(xena_sample_info, candidate_samples):
    """Drop hematological patient samples from a candidate Xena/TCGA index.

    Returns `(kept_samples, dropped_samples)`.
    """
    info = xena_sample_info.loc[
        candidate_samples.intersection(xena_sample_info.index)
    ]
    dropped = info[
        info["_primary_disease"].isin(HEMATOLOGIC_PRIMARY_DISEASES_TCGA)
    ].index
    return candidate_samples.difference(dropped), dropped


def exclude_hematologic_tcga_patients(treatment_df, barcodes, faithful_to_original=True):
    """Drop hematological patients from a TCGA labelled-cohort barcode index.

    The original implementation tested the `tcga_project` column (which holds
    project *codes* such as `DLBC`) against a list of disease *names*, so it
    never matched and the filter was a no-op. The reported results are
    unaffected -- the evaluated TCGA cohorts are LGG, PAAD and BLCA, none of
    them hematological -- but the intent clearly was to filter.

    :param faithful_to_original: True reproduces the original no-op, so runs
        remain bit-comparable with the published numbers. Set False to apply the
        filter the original code meant to apply (matching on project codes).
    """
    if "tcga_project" not in treatment_df.columns:
        return barcodes, barcodes[:0]

    vocabulary = (
        HEMATOLOGIC_PRIMARY_DISEASES_TCGA  # original (never matches a code)
        if faithful_to_original
        else HEMATOLOGIC_PROJECTS_TCGA     # corrected
    )
    dropped = treatment_df[treatment_df["tcga_project"].isin(vocabulary)].index
    return barcodes.difference(dropped), dropped


def _cancer_type_of_each_sample(sample_index, ccle_sample_info):
    """Map every sample id (duplicates included) to its CCLE primary_disease."""
    if "DepMap_ID" in ccle_sample_info.columns:
        ccle_sample_info = ccle_sample_info.set_index("DepMap_ID")
    diseases = {}
    for sample_id in sample_index:
        source = original_sample_id(sample_id)
        diseases[sample_id] = (
            ccle_sample_info.loc[source, "primary_disease"]
            if source in ccle_sample_info.index
            else "Unknown"
        )
    return pd.Series(diseases, dtype=object)


def _n_duplicates_needed(n_minority, n_majority, target_minority_ratio, round_up):
    """How many minority rows to add so the minority reaches the target share.

        target = n_new / (n_new + n_majority)
      => n_new  = target * n_majority / (1 - target)

    :param round_up: the hematological strategies used `ceil`, the all-cancer
        strategies used `int()` truncation. Kept configurable so both reproduce
        exactly.
    """
    if target_minority_ratio >= 1.0:
        raise ValueError("target_minority_ratio must be < 1.0")
    exact = target_minority_ratio * n_majority / (1 - target_minority_ratio)
    n_target = int(np.ceil(exact)) if round_up else int(exact)
    if not round_up:
        # all-cancer strategies additionally capped the minority at the majority
        n_target = min(n_target, n_majority)
    return n_target - n_minority


def _duplicate_rows(feature_df, labels, sample_ids, start_counter):
    """Duplicate the given rows under fresh `<id>_dup_<n>` indices."""
    features = feature_df.loc[sample_ids].copy()
    label_rows = labels.loc[sample_ids].copy()
    new_index = [
        f"{sample_id}_dup_{start_counter + i}"
        for i, sample_id in enumerate(sample_ids)
    ]
    features.index = new_index
    label_rows.index = new_index
    return features, label_rows


def oversample_minority_class(
    feature_df,
    labels,
    ccle_sample_info,
    seed=None,
    scope="hematologic",
    target_minority_ratio=0.50,
    imbalance_threshold=None,
    min_samples=None,
    verbose=True,
):
    """Duplicate minority-class samples until they reach a target share.

    This one function replaces the five near-identical variants that were spread
    across the original experiment folders.

    :param scope: ``"hematologic"`` pools Leukemia/Lymphoma/Myeloma and balances
        that pool as a single group (the manuscript's "Blood ..." models).
        ``"per_cancer_type"`` balances every primary_disease independently
        (the "All ..." models).
    :param target_minority_ratio: desired minority share *within the balanced
        group*. 0.50 fully equalises the two classes.
    :param imbalance_threshold: if set, a group is only touched when its
        minority share is at or below this value. ``None`` means always act
        (subject to the target already being met).
    :param min_samples: if set, groups smaller than this are left alone.
        Only the all-cancer strategies used this.
    :returns: ``(balanced_feature_df, balanced_labels)``
    """
    if seed is not None:
        np.random.seed(seed)

    diseases = _cancer_type_of_each_sample(feature_df.index, ccle_sample_info)

    if scope == "hematologic":
        groups = {
            "Hematologic": feature_df.index[
                diseases.isin(HEMATOLOGIC_PRIMARY_DISEASES_CCLE)
            ]
        }
        round_up = True
    elif scope == "per_cancer_type":
        # Samples absent from sample_info have no cancer type to balance within,
        # so they are left untouched -- matching the original implementations,
        # which only iterated over diseases seen in sample_info.
        groups = {
            disease: diseases[diseases == disease].index
            for disease in sorted(diseases.unique())
            if disease != "Unknown"
        }
        round_up = False
    else:
        raise ValueError(f"unknown scope: {scope!r}")

    if verbose:
        print(f"\n=== Oversampling (scope={scope}, target={target_minority_ratio:.0%}) ===")
        print(f"Before: {len(feature_df)} samples "
              f"(R={int((labels == 1).sum())}, NR={int((labels == 0).sum())})")

    duplicated_features, duplicated_labels = [], []
    counter = 0

    for name, group_index in groups.items():
        group_labels = labels.loc[group_index]
        n_responders = int((group_labels == 1).sum())
        n_non_responders = int((group_labels == 0).sum())
        n_total = n_responders + n_non_responders

        if n_responders == 0 or n_non_responders == 0:
            continue
        if min_samples is not None and n_total < min_samples:
            continue

        minority_class = 0 if n_non_responders < n_responders else 1
        n_minority = min(n_responders, n_non_responders)
        n_majority = max(n_responders, n_non_responders)
        minority_ratio = n_minority / n_total

        if imbalance_threshold is not None and minority_ratio > imbalance_threshold:
            continue
        if minority_ratio >= target_minority_ratio:
            continue

        n_to_duplicate = _n_duplicates_needed(
            n_minority, n_majority, target_minority_ratio, round_up
        )
        if n_to_duplicate <= 0:
            continue

        minority_samples = group_labels[group_labels == minority_class].index.tolist()
        chosen = np.random.choice(minority_samples, size=n_to_duplicate, replace=True)

        features, label_rows = _duplicate_rows(feature_df, labels, chosen, counter)
        counter += len(chosen)
        duplicated_features.append(features)
        duplicated_labels.append(label_rows)

        if verbose:
            new_ratio = (n_minority + n_to_duplicate) / (n_total + n_to_duplicate)
            label = "NR" if minority_class == 0 else "R"
            print(f"  {name}: R={n_responders}, NR={n_non_responders} "
                  f"({minority_ratio:.1%}) -> +{n_to_duplicate} {label} ({new_ratio:.1%})")

    if not duplicated_features:
        if verbose:
            print("After: unchanged (nothing to oversample)\n")
        return feature_df, labels

    balanced_feature_df = pd.concat([feature_df] + duplicated_features)
    balanced_labels = pd.concat([labels] + duplicated_labels)

    if verbose:
        print(f"After: {len(balanced_feature_df)} samples (+{counter})\n")

    return balanced_feature_df, balanced_labels
