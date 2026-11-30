"""Compatibility shim: satisfies upstream's `import data_config`.

NEW CODE (not part of CODE-AE).
"""

from shortcut_mitigation.paths import *  # noqa: F401,F403
from shortcut_mitigation.paths import (  # noqa: F401  (explicit, for linters)
    ccle_folder,
    ccle_gex_file,
    ccle_preprocessed_gex_file,
    ccle_sample_file,
    gdsc_folder,
    gdsc_preprocessed_target_file,
    gdsc_raw_target_file,
    gdsc_sample_file,
    gdsc_target_file1,
    gdsc_target_file2,
    gdsc_tcga_mapping_file,
    gene_feature_file,
    gex_feature_file,
    preprocessed_data_folder,
    raw_data_folder,
    root_data_folder,
    tcga_first_response_file,
    tcga_first_treatment_file,
    tcga_folder,
    xena_folder,
    xena_gex_file,
    xena_id_mapping_file,
    xena_preprocessed_gex_file,
    xena_sample_file,
)
