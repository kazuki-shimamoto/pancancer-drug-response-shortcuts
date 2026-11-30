"""Dataset locations.

DERIVED FROM CODE-AE `data_config.py`. The file layout and every relative path
"""

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))


def _resolve_root(env_var, pointer_name, default):
    env = os.environ.get(env_var)
    if env:
        return os.path.abspath(os.path.expanduser(env))
    pointer = os.path.join(REPO_ROOT, "configs", pointer_name)
    if os.path.exists(pointer):
        with open(pointer) as handle:
            for line in handle:
                line = line.split("#", 1)[0].strip()
                if line:
                    # A relative path resolves against the repository, so a
                    # checkout that keeps its data under data/ is portable.
                    expanded = os.path.expanduser(line)
                    return os.path.abspath(expanded if os.path.isabs(expanded)
                                           else os.path.join(REPO_ROOT, expanded))
    return os.path.join(REPO_ROOT, "data", default)


root_data_folder = _resolve_root(
    "CODEAE_DATA_ROOT", "data_root.txt", "codeae")

# What this study adds to the CODE-AE side, kept in its own tree because
# root_data_folder is CODE-AE's -- normally a symlink to its deposit, which may
# be read-only or shared, and which nothing here should write into.
#
#   ctr_db/                        the eleven CTR-DB patient cohorts, downloaded
#   gene_expr_<drug>_each_cancer/  CCLE expression grouped by cancer type,
#                                  written by scripts/prepare_cellline_groups.py
#
# The archived runs kept both under <run>/data/my_dat/; pass --ctr-db-root or
# --eval-data-root to read those instead.
extra_data_folder = _resolve_root(
    "CODEAE_EXTRA_DATA_ROOT", "codeae_extra_root.txt", "codeae_extra")

ctr_db_folder = os.path.join(extra_data_folder, 'ctr_db')

raw_data_folder = os.path.join(root_data_folder, 'raw_dat')
preprocessed_data_folder = os.path.join(root_data_folder, 'preprocessed_dat')
gene_feature_file = os.path.join(preprocessed_data_folder, 'CosmicHGNC_list.tsv')
gdsc_tcga_mapping_file = os.path.join(root_data_folder, 'tcga_gdsc_drug_mapping.csv')

# TCGA
tcga_folder = os.path.join(root_data_folder, 'tcga')
tcga_clinical_folder = os.path.join(tcga_folder, 'Clinical')
tcga_drug_name_mapping_file = os.path.join(tcga_folder, 'drug_name_mapping.csv')
tcga_first_treatment_file = os.path.join(tcga_folder, 'tcga_drug_first_treatment.csv')
tcga_first_response_file = os.path.join(tcga_folder, 'tcga_drug_first_response.csv')

# Xena
xena_folder = os.path.join(raw_data_folder, 'Xena')
xena_id_mapping_file = os.path.join(xena_folder, 'gencode.v23.annotation.gene.probemap')
xena_gex_file = os.path.join(xena_folder, 'tcga_RSEM_gene_tpm.gz')
xena_preprocessed_gex_file = os.path.join(preprocessed_data_folder, 'xena_gex')
xena_sample_file = os.path.join(xena_folder, 'TCGA_phenotype_denseDataOnlyDownload.tsv.gz')

# CCLE
ccle_folder = os.path.join(raw_data_folder, 'CCLE')
ccle_gex_file = os.path.join(ccle_folder, 'CCLE_expression.csv')
ccle_preprocessed_gex_file = os.path.join(preprocessed_data_folder, 'ccle_gex')
ccle_sample_file = os.path.join(ccle_folder, 'sample_info.csv')

# Gene-expression features (uq1000)
gex_feature_file = os.path.join(preprocessed_data_folder, 'uq1000_feature.csv')

# GDSC
gdsc_folder = os.path.join(raw_data_folder, 'GDSC')
gdsc_target_file1 = os.path.join(gdsc_folder, 'GDSC1_fitted_dose_response_25Feb20.csv')
gdsc_target_file2 = os.path.join(gdsc_folder, 'GDSC2_fitted_dose_response_25Feb20.csv')
gdsc_raw_target_file = os.path.join(gdsc_folder, 'gdsc_ic50flag.csv')
gdsc_sample_file = os.path.join(gdsc_folder, 'gdsc_cell_line_annotation.csv')
gdsc_preprocessed_target_file = os.path.join(preprocessed_data_folder, 'gdsc_ic50flag.csv')

# PDTC (unused by this study; retained for upstream compatibility)
pdtc_folder = os.path.join(root_data_folder, 'PDTC')
gdsc_pdtc_drug_name_mapping_file = os.path.join(root_data_folder, 'pdtc_gdsc_drug_mapping.csv')
pdtc_gex_file = os.path.join(preprocessed_data_folder, 'pdtc_uq1000_feature.csv')
pdtc_target_file = os.path.join(pdtc_folder, 'DrugResponsesAUCModels.txt')


def require_data():
    """Stop with an actionable message when the data tree is not in place.

    Scripts call this before their first read so a missing `data/` produces an
    explanation rather than a FileNotFoundError from somewhere inside pandas.
    """
    if os.path.exists(gex_feature_file):
        return
    raise SystemExit(
        f"{describe()}\n\n"
        "The CODE-AE data tree is not where this expects it. Either link it\n"
        "into place:\n"
        "    mkdir -p data && ln -s /path/to/CODE-AE/data data/codeae\n"
        "or point configs/data_root.txt (copy data_root.txt.example) or the\n"
        "CODEAE_DATA_ROOT environment variable at it. See README.md.")


def describe():
    """Human-readable summary, used by scripts to fail loudly on misconfiguration."""
    return (f"data root: {root_data_folder}\n"
            f"  exists: {os.path.isdir(root_data_folder)}\n"
            f"  gex features: {gex_feature_file} "
            f"({'found' if os.path.exists(gex_feature_file) else 'MISSING'})")
