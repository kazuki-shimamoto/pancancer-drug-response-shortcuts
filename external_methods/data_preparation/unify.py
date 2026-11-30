#!/usr/bin/env python3
"""Merge CCLE and TCGA expression onto one gene-symbol axis.

NEW CODE (not part of CODE-AE). This is the first step of the TRANSACT and VAEN
"""

import os
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# DepMap's per-profile columns. Dropped before the gene columns are renamed.
META_COLS = ['SequencingID', 'ModelID', 'IsDefaultEntryForModel',
             'ModelConditionID', 'IsDefaultEntryForMC']


def extract_gene_symbol_from_ccle(col_name):
    """`TSPAN6 (7105)` -> `TSPAN6`. Metadata columns give None."""
    if col_name in META_COLS + ['']:
        return None
    match = re.match(r'^([A-Za-z0-9\-\.]+)\s*\(', str(col_name))
    if match:
        return match.group(1)
    return col_name


def extract_ensembl_id(ensembl_with_version):
    """`ENSG00000242268.2` -> `ENSG00000242268`."""
    if pd.isna(ensembl_with_version):
        return None
    return str(ensembl_with_version).split('.')[0]


def create_ensembl_to_symbol_mapping(ensembl_ids):
    """ENSEMBL gene ID to symbol, queried from mygene.info in batches of 1000.

    Needs network access, and the answer depends on when it is asked.
    """
    import mygene

    mg = mygene.MyGeneInfo()
    clean_ids = [extract_ensembl_id(e) for e in ensembl_ids
                 if e and str(e).startswith('ENSG')]
    clean_ids = sorted({x for x in clean_ids if x})
    print(f"  converting {len(clean_ids)} ENSEMBL IDs...")

    mapping = {}
    batch_size = 1000
    for i in range(0, len(clean_ids), batch_size):
        batch = clean_ids[i:i + batch_size]
        results = mg.querymany(batch, scopes='ensembl.gene', fields='symbol',
                               species='human', verbose=False)
        for r in results:
            if 'symbol' in r and 'query' in r:
                mapping[r['query']] = r['symbol']
        print(f"    {min(i + batch_size, len(clean_ids))}/{len(clean_ids)}")

    print(f"  mapped: {len(mapping)}")
    return mapping


def process_ccle_data(filepath):
    """Read the CCLE matrix and put its columns on gene symbols.

    Duplicate symbols are averaged. Duplicate ModelIDs are not touched: see the
    module docstring.
    """
    print("\n[CCLE]")
    print(f"  reading {filepath}")

    df = pd.read_csv(filepath, index_col=0)
    print(f"  input shape: {df.shape}")

    meta_cols_present = [c for c in META_COLS if c in df.columns]

    # Keyed by sequencing profile in the file the published data used, so the
    # ModelID column becomes the index. Absent in CODE-AE's copy, whose index
    # is already the model.
    model_ids = df['ModelID'] if 'ModelID' in df.columns else None

    gene_cols = [c for c in df.columns if c not in meta_cols_present]
    new_col_names = {}
    for col in gene_cols:
        symbol = extract_gene_symbol_from_ccle(col)
        if symbol:
            new_col_names[col] = symbol

    gene_df = df[gene_cols].rename(columns=new_col_names)

    if model_ids is not None:
        gene_df.index = model_ids
        gene_df.index.name = 'ModelID'

    # average columns that collapsed onto the same symbol
    gene_df = gene_df.T.groupby(level=0).mean().T

    print(f"  output shape: {gene_df.shape}")
    return gene_df, df[meta_cols_present] if meta_cols_present else None


def process_tcga_data(filepath):
    """Read the Xena matrix, rebase the values, map to symbols, transpose.

    Xena ships log2(TPM + 0.001); CCLE is log2(TPM + 1), so the values are
    taken back to TPM and re-logged on the CCLE convention.
    """
    print("\n[TCGA]")
    print(f"  reading {filepath}")

    df = pd.read_csv(filepath, index_col=0, sep='\t')
    print(f"  input shape: {df.shape}")

    print("  log2(TPM + 0.001) -> log2(TPM + 1)")
    tpm = np.power(2, df) - 0.001
    tpm = tpm.clip(lower=0)
    df = np.log2(tpm + 1)

    ensembl_ids = df.index.tolist()
    print("  ENSEMBL -> symbol")
    mapping = create_ensembl_to_symbol_mapping(ensembl_ids)

    new_index, valid_rows = [], []
    for idx in ensembl_ids:
        base_id = extract_ensembl_id(idx)
        if base_id in mapping:
            new_index.append(mapping[base_id])
            valid_rows.append(idx)
    print(f"  mapped rows: {len(valid_rows)}")

    df_valid = df.loc[valid_rows].copy()
    df_valid.index = new_index
    df_valid = df_valid.groupby(level=0).mean()

    df_transposed = df_valid.T
    print(f"  output shape: {df_transposed.shape}")
    return df_transposed


def find_common_genes(ccle_df, tcga_df):
    ccle_genes = set(ccle_df.columns)
    tcga_genes = set(tcga_df.columns)
    common_genes = ccle_genes & tcga_genes

    print("\n[common genes]")
    print(f"  CCLE: {len(ccle_genes)}")
    print(f"  TCGA: {len(tcga_genes)}")
    print(f"  shared: {len(common_genes)}")

    return sorted(common_genes)


def main(ccle_path, tcga_path, output_dir="./output"):
    if not os.path.exists(ccle_path):
        print(f"error: no CCLE file at {ccle_path}")
        return
    if not os.path.exists(tcga_path):
        for ext in ['.csv', '.txt', '.tsv']:
            if os.path.exists(tcga_path + ext):
                tcga_path = tcga_path + ext
                break
        else:
            print(f"error: no TCGA file at {tcga_path}")
            return

    ccle_df, _ = process_ccle_data(ccle_path)
    tcga_df = process_tcga_data(tcga_path)

    common_genes = find_common_genes(ccle_df, tcga_df)

    ccle_unified = ccle_df[common_genes]
    tcga_unified = tcga_df[common_genes]
    ccle_unified.insert(0, 'source', 'CCLE')
    tcga_unified.insert(0, 'source', 'TCGA')

    os.makedirs(output_dir, exist_ok=True)
    ccle_output = os.path.join(output_dir, "ccle_unified.csv")
    tcga_output = os.path.join(output_dir, "tcga_unified.csv")
    ccle_unified.to_csv(ccle_output)
    tcga_unified.to_csv(tcga_output)

    print("\n[written]")
    print(f"  {ccle_output}  {ccle_unified.shape}")
    print(f"  {tcga_output}  {tcga_unified.shape}")

    # Plain concatenation. The CCLE frame carries index.name 'ModelID' and the
    # TCGA frame carries None, so the combined file's first header field is
    # empty where ccle_unified.csv's is 'ModelID'. That one character is the
    # only difference between this file and the two above joined with `cat`.
    combined = pd.concat([ccle_unified, tcga_unified], axis=0)
    combined_output = os.path.join(output_dir, "combined_expression.csv")
    combined.to_csv(combined_output)
    print(f"  {combined_output}  {combined.shape}")

    return ccle_unified, tcga_unified, combined


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Put CCLE and TCGA expression on one gene-symbol axis.")
    parser.add_argument(
        "--ccle", required=True,
        help="DepMap OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv")
    parser.add_argument(
        "--tcga", required=True,
        help="UCSC Xena tcga_RSEM_gene_tpm")
    parser.add_argument(
        "--output", default="./output",
        help="where the three CSVs go (default: ./output)")

    args = parser.parse_args()
    main(args.ccle, args.tcga, args.output)
