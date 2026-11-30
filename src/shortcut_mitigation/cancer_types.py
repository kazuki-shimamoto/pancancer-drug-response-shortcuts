"""Cancer-type vocabulary shared by every training-data composition strategy.

NEW CODE (not part of CODE-AE).
"""

# --- CCLE cell lines -------------------------------------------------------
# `sample_info.csv` -> `primary_disease`.
# This is the definition used by the oversampling and class-weighting
# strategies: they must act on exactly these three labels, because the
# manuscript defines hematological cancers as leukemia/lymphoma/myeloma.
HEMATOLOGIC_PRIMARY_DISEASES_CCLE = ["Leukemia", "Lymphoma", "Myeloma"]

# `sample_info.csv` -> `lineage`.
# Consulted *only* by the exclusion strategy, which deliberately casts a wider
# net: for exclusion, a false positive merely drops a borderline cell line,
# whereas a miss would leave the shortcut intact.
HEMATOLOGIC_LINEAGES_CCLE = ["blood", "lymphocyte", "plasma_cell"]

# --- TCGA / Xena patients --------------------------------------------------
# `TCGA_phenotype_denseDataOnlyDownload.tsv.gz` -> `_primary_disease`.
HEMATOLOGIC_PRIMARY_DISEASES_TCGA = [
    "acute myeloid leukemia",
    "diffuse large B-cell lymphoma",
]

# `tcga_drug_first_treatment.csv` -> `tcga_project` holds *project codes*, not
# disease names, so it needs its own vocabulary.
#
# NOTE: the original code filtered `tcga_project` against
# HEMATOLOGIC_PRIMARY_DISEASES_TCGA (disease names). Codes never equal names, so
# that filter silently matched nothing. See `exclude_hematologic_tcga_patients`
# in data_composition.py for how this repo handles the discrepancy.
HEMATOLOGIC_PROJECTS_TCGA = ["LAML", "DLBC"]


def is_hematologic_ccle(sample_info, use_lineage):
    """Boolean mask over a CCLE sample_info frame marking hematological lines.

    :param sample_info: CCLE sample_info DataFrame indexed by DepMap_ID.
    :param use_lineage: whether to also match the `lineage` column. Exclusion
        passes True; oversampling and class weighting pass False.
    """
    mask = sample_info["primary_disease"].isin(HEMATOLOGIC_PRIMARY_DISEASES_CCLE)
    if use_lineage and "lineage" in sample_info.columns:
        mask = mask | sample_info["lineage"].isin(HEMATOLOGIC_LINEAGES_CCLE)
    return mask


def original_sample_id(sample_id):
    """Strip the `_dup_<n>` suffix that oversampling appends to duplicated rows.

    A duplicated row must still resolve to its source cell line when we look up
    a cancer type, so every metadata lookup goes through this helper.
    """
    sample_id = str(sample_id)
    return sample_id.split("_dup_")[0] if "_dup_" in sample_id else sample_id
