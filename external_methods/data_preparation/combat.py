"""ComBat-correct each GEO cohort against TCGA, and write the gene-filtered

NEW CODE (not part of CODE-AE). Last step of the TRANSACT and VAEN data
"""
import pandas as pd
import numpy as np

# --- workaround ---
# neuroCombat still references np.int, which NumPy 1.24 removed.
if not hasattr(np, 'int'):
    np.int = int

import os
import glob
import sys as _sys_es
_sys_es.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neuroCombat import neuroCombat

# --- Paths ---
# The absolute paths this was written with are replaced by arguments, so the
# script can run from a checkout. Nothing else is changed.
import argparse

_parser = argparse.ArgumentParser(
    description="Restrict CCLE/TCGA to genes shared with every GEO cohort, "
                "then ComBat-correct each cohort against TCGA.")
_parser.add_argument("--geo-dir", default="data/external_methods/GEO_for_test",
                     help="holds <drug>/<cohort>/matrix_.csv")
_parser.add_argument("--combined", default="data/external_methods/unified_expr/combined_expression.csv",
                     help="CCLE and TCGA merged, before gene filtering")
_parser.add_argument("--drugs", nargs="+",
                     default=["5-Fluorouracil", "Cisplatin", "Sorafenib"])
_parser.add_argument("--output-dir", default=None,
                     help="where to write the filtered reference matrix. "
                          "Defaults to the directory holding --combined, which "
                          "is where the original wrote it -- and which means a "
                          "run over a subset of cohorts replaces the full "
                          "matrix with a narrower one. Point this elsewhere "
                          "when experimenting.")
_parser.add_argument("--force", action="store_true",
                     help="replace an existing reference matrix. Without it the "
                          "script stops rather than overwrite one.")
from evaluation_set import cohorts_for  # noqa: E402

_args = _parser.parse_args()

base_dir = _args.geo_dir
combined_path = _args.combined
drugs = _args.drugs

# 1. Load the CCLE/TCGA reference data
print("Loading CCLE/TCGA data...")
df_combined_raw = pd.read_csv(combined_path)

# keep the rows whose source column is TCGA or CCLE
is_ref = df_combined_raw.iloc[:, 1].isin(['TCGA', 'CCLE'])
df_ref = df_combined_raw[is_ref].copy()

# first column becomes the index (sample id); drop the second (source) to leave expression only
expr_ref = df_ref.set_index(df_ref.columns[0]).iloc[:, 1:]

# TCGA alone, which serves as the reference batch
is_tcga = df_combined_raw.iloc[:, 1] == 'TCGA'
df_tcga = df_combined_raw[is_tcga].copy()
expr_tcga = df_tcga.set_index(df_tcga.columns[0]).iloc[:, 1:]

# 2. Collect every cohort's gene set and intersect them
print("Collecting all GEO gene sets...")
all_geo_genes = set()
geo_files_info = []

for drug in drugs:
    drug_path = os.path.join(base_dir, drug)
    if not os.path.exists(drug_path): continue
    
    cohort_dirs = glob.glob(os.path.join(drug_path, "CTR_Microarray_*"))
    # GEO_for_test holds more cohorts than the study evaluates; correcting the
    # rest would write matrices nothing reads.
    wanted = cohorts_for(drug)
    if wanted is not None:
        cohort_dirs = [d for d in cohort_dirs if os.path.basename(d) in wanted]

    for c_dir in cohort_dirs:
        cohort_name = os.path.basename(c_dir)
        geo_file = os.path.join(c_dir, "matrix_.csv")
        if not os.path.exists(geo_file): continue
        
        # this cohort's genes
        df_geo = pd.read_csv(geo_file, index_col=0)
        geo_genes = set(df_geo.index)
        
        if len(all_geo_genes) == 0:
            all_geo_genes = geo_genes
        else:
            all_geo_genes = all_geo_genes.intersection(geo_genes)
        
        geo_files_info.append((drug, cohort_name, c_dir, geo_file))

# 3. Genes shared by CCLE/TCGA and every cohort
ref_genes = set(expr_ref.columns)
common_genes = list(ref_genes.intersection(all_geo_genes))
common_genes.sort()  # fix the order

print(f"Common genes across all datasets: {len(common_genes)}")
print(f"  from {len(geo_files_info)} cohort(s) under {base_dir}")
print(f"  the reference matrix will be written to {_args.output_dir or os.path.dirname(combined_path)}")

if len(common_genes) < 100:
    print(f"Warning: Only {len(common_genes)} common genes found.")

# 4. Restrict the reference matrix to those genes and write it
expr_ref_common = expr_ref[common_genes]
output_ref_dir = _args.output_dir or os.path.dirname(combined_path)
os.makedirs(output_ref_dir, exist_ok=True)
output_ref_file = os.path.join(output_ref_dir, "combined_expression_common_genes_with_geo.csv")

# The gene set is the intersection over whichever cohorts --geo-dir holds, so a
# run over a subset writes a different matrix to the same name. That has
# happened, so an existing file is not overwritten without being asked.
if os.path.exists(output_ref_file) and not _args.force:
    _sys_es.exit(
        f"{output_ref_file} already exists.\n"
        f"This run saw {len(geo_files_info)} cohort(s) and {len(common_genes)} common "
        f"genes; a different cohort set gives a different matrix under the same "
        f"name. Pass --force to replace it, or --output-dir to write elsewhere.")

# put the source column back
df_ref_common = expr_ref_common.copy()
# taken from the original df_ref, in the same row order
source_col = df_combined_raw[is_ref].iloc[:, 1].values
df_ref_common.insert(0, 'source', source_col)
df_ref_common.to_csv(output_ref_file)
print(f"Saved CCLE/TCGA common genes data to {output_ref_file}")

# the TCGA side too
expr_tcga_common = expr_tcga[common_genes]

# 5. ComBat-correct each cohort
for drug, cohort_name, c_dir, geo_file in geo_files_info:
    print(f"--- Processing: {drug} / {cohort_name} (Ref: TCGA) ---")
    
    # read the cohort and transpose to samples x genes
    df_geo = pd.read_csv(geo_file, index_col=0)
    expr_geo = df_geo.T
    
    # keep the common genes
    expr_geo_common = expr_geo[common_genes]
    
    # 6. Stack TCGA and the cohort, transposed to genes x samples for neuroCombat
    full_expr = pd.concat([expr_tcga_common, expr_geo_common], axis=0).T
    
    # batch labels, TCGA as the reference batch
    batches = ['TCGA'] * len(expr_tcga_common) + ['GEO'] * len(expr_geo_common)
    batch_df = pd.DataFrame({'batch': batches})
    
    # 7. Run ComBat with TCGA as the reference
    try:
        combat_out = neuroCombat(dat=full_expr,
                                 covars=batch_df,
                                 batch_col='batch',
                                 ref_batch='TCGA')
        
        # back to a DataFrame, samples x genes
        corrected_data = pd.DataFrame(combat_out['data'], 
                                      index=common_genes, 
                                      columns=full_expr.columns).T
        
        # 8. Keep the corrected cohort rows only
        corrected_geo = corrected_data.iloc[len(expr_tcga_common):, :]
        
        # next to the cohort's own matrix_.csv
        output_file = os.path.join(c_dir, "matrix_corrected.csv")
        
        # transposed back to genes x samples, as the input was
        corrected_geo.T.to_csv(output_file)
        
        print(f"Saved {len(common_genes)} genes to {output_file}")

    except Exception as e:
        print(f"Error in {cohort_name}: {e}")

print("\nProcessing complete.")