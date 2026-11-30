#!/usr/bin/env python3
"""Reshape a GEO cohort to match the training data (CCLE/TCGA).
"""

import pandas as pd
import numpy as np
import argparse
import os


def load_geo_expression(filepath, sep=','):
    """
    Read the GEO expression matrix.
    Layout: rows = genes, columns = samples, gene name in the first column.
    """
    print(f"\n[GEO expression]")
    print(f"  file: {filepath}")
    
    df = pd.read_csv(filepath, sep=sep, index_col=0)
    print(f"  genes: {df.shape[0]}")
    print(f"  samples: {df.shape[1]}")
    
    # name the index
    df.index.name = 'GeneSymbol'
    
    return df


def load_clinical_info(filepath, sep=','):
    """
    Read the clinical file (drug response labels).
    """
    print(f"\n[clinical]")
    print(f"  file: {filepath}")
    
    df = pd.read_csv(filepath, sep=sep)
    print(f"  samples: {len(df)}")
    print(f"  columns: {list(df.columns)}")
    
    return df


def load_reference_genes(filepath):
    """
    Read the training data's gene list.
    Layout: one gene per line, or the first column of a CSV.
    """
    print(f"\n[reference gene list]")
    print(f"  file: {filepath}")
    
    # CSV or plain text
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
        # first column holds the gene names
        genes = df.iloc[:, 0].tolist()
    else:
        with open(filepath, 'r') as f:
            genes = [line.strip() for line in f if line.strip()]
    
    print(f"  genes: {len(genes)}")
    
    return genes


def extract_genes_from_training_data(filepath, sep=','):
    """
    Gene list from the unified training matrix (CCLE/TCGA).
    Layout: genes in the columns, as CCLE has them.
    """
    print(f"\n[gene list from the training data]")
    print(f"  file: {filepath}")
    
    # the header is enough
    df = pd.read_csv(filepath, sep=sep, nrows=0)
    
    # drop the metadata columns
    meta_cols = ['ModelID', 'source', 'sample', 'Unnamed: 0', '']
    genes = [col for col in df.columns if col not in meta_cols and not col.startswith('Unnamed')]
    
    print(f"  genes: {len(genes)}")
    
    return genes


def extract_common_genes(geo_df, reference_genes):
    """
    Genes shared by the GEO data and the reference list.
    """
    print(f"\n[shared genes]")
    
    geo_genes = set(geo_df.index)
    ref_genes = set(reference_genes)
    
    common_genes = geo_genes & ref_genes
    
    print(f"  genes in the GEO data: {len(geo_genes)}")
    print(f"  genes in the reference: {len(ref_genes)}")
    print(f"  shared: {len(common_genes)}")
    print(f"  coverage: {len(common_genes)/len(ref_genes)*100:.1f}%")
    
    # report the missing genes (first ten)
    missing_genes = ref_genes - geo_genes
    if missing_genes:
        print(f"  missing: {len(missing_genes)}")
        print(f"  for example: {list(missing_genes)[:10]}")
    
    return sorted(list(common_genes))


def rank_transform(df):
    """
    Rank-based transformation (not recommended).
    Ranks the genes within each sample and rescales to 0-1.
    
    Note: not recommended for log(TPM + 1) data. It discards the absolute
    expression level, so leaving --rank-transform off -- the default, and what
    the published data used -- is preferred.
    """
    print(f"\n[Rank-based transformation]")
    print(f"  warning: for log(TPM+1) data, omitting --rank-transform is preferred")
    
    # rank within each column (sample)
    ranked = df.rank(axis=0, method='average')
    
    # rescale to 0-1 (percentile)
    n_genes = df.shape[0]
    normalized = (ranked - 1) / (n_genes - 1)
    
    print(f"  done")
    print(f"  value range: {normalized.min().min():.4f} - {normalized.max().max():.4f}")
    
    return normalized


def transpose_to_sample_rows(df):
    """
    Transpose to rows = samples, columns = genes,
    which is how the training data (CCLE) is laid out.
    """
    df_t = df.T
    df_t.index.name = 'SampleID'
    return df_t


def process_geo_data(
    geo_expression_path,
    reference_path,
    output_path,
    clinical_path=None,
    sample_col=None,
    label_col=None,
    apply_rank_transform=False,  # default: no rescaling
    sep=','
):
    """
    Reshape one GEO cohort.
    
    Args:
        geo_expression_path: GEO expression matrix
        reference_path: reference gene list, or the training matrix
        output_path: where to write the result
        clinical_path: clinical file (optional)
        sample_col: sample-ID column in the clinical file
        label_col: label column in the clinical file
        apply_rank_transform: apply the rank transform (default: False)
        sep: field separator
    """
    # read the GEO expression data
    geo_df = load_geo_expression(geo_expression_path, sep=sep)
    
    # get the reference gene list
    if reference_path.endswith('.txt'):
        reference_genes = load_reference_genes(reference_path)
    else:
        reference_genes = extract_genes_from_training_data(reference_path, sep=sep)
    
    # find the shared genes
    common_genes = extract_common_genes(geo_df, reference_genes)
    
    # keep them
    geo_filtered = geo_df.loc[common_genes]
    
    # fill the missing genes with zeros (optional)
    missing_genes = set(reference_genes) - set(common_genes)
    if missing_genes:
        print(f"\n[filling missing genes]")
        print(f"  {len(missing_genes)} genes filled with 0")
        
        # build the frame of missing genes
        missing_df = pd.DataFrame(
            0,
            index=sorted(list(missing_genes)),
            columns=geo_filtered.columns
        )
        
        # join it on
        geo_filtered = pd.concat([geo_filtered, missing_df])
        
        # reorder to the reference gene list
        geo_filtered = geo_filtered.loc[reference_genes]
    
    # rank transform (optional; off by default)
    if apply_rank_transform:
        geo_filtered = rank_transform(geo_filtered)
    else:
        print(f"\n[scaling]")
        print(f"  none - kept as log(TPM+1)")
        print(f"  value range: {geo_filtered.min().min():.4f} - {geo_filtered.max().max():.4f}")
    
    # transpose to rows = samples, columns = genes
    geo_final = transpose_to_sample_rows(geo_filtered)
    
    # join the clinical file (optional)
    if clinical_path and sample_col and label_col:
        clinical_df = load_clinical_info(clinical_path)
        
        # merge on the sample ID
        clinical_df = clinical_df.set_index(sample_col)
        
        # add the label column
        if label_col in clinical_df.columns:
            geo_final['label'] = geo_final.index.map(
                lambda x: clinical_df.loc[x, label_col] if x in clinical_df.index else None
            )
            
            print(f"\n[labels]")
            print(f"  label distribution:")
            print(geo_final['label'].value_counts())
    
    # write it out
    print(f"\n[output]")
    print(f"  file: {output_path}")
    print(f"  shape: {geo_final.shape}")
    
    geo_final.to_csv(output_path)
    
    return geo_final


def main():
    parser = argparse.ArgumentParser(
        description="Reshape a GEO cohort to match the training data"
    )
    parser.add_argument(
        "--geo",
        required=True,
        help="GEO expression matrix (rows: genes, columns: samples)"
    )
    parser.add_argument(
        "--reference",
        required=True,
        help="reference gene list (.txt) or training matrix (.csv)"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="output file path"
    )
    parser.add_argument(
        "--clinical",
        default=None,
        help="clinical file (optional)"
    )
    parser.add_argument(
        "--sample-col",
        default=None,
        help="sample-ID column in the clinical file"
    )
    parser.add_argument(
        "--label-col",
        default=None,
        help="label column in the clinical file (e.g. response, pCR)"
    )
    parser.add_argument(
        "--rank-transform",
        action="store_true",
        help="apply the rank transform (default: do not)"
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="field separator (default: comma)"
    )
    
    args = parser.parse_args()
    
    process_geo_data(
        geo_expression_path=args.geo,
        reference_path=args.reference,
        output_path=args.output,
        clinical_path=args.clinical,
        sample_col=args.sample_col,
        label_col=args.label_col,
        apply_rank_transform=args.rank_transform,  # False by default
        sep=args.sep
    )


if __name__ == "__main__":
    main()