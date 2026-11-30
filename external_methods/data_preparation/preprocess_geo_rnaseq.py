#!/usr/bin/env python3
"""Reshape an RNA-seq cohort to match the training data (CCLE/TCGA).
"""

import pandas as pd
import numpy as np
import argparse
import os


def load_expression_data(filepath, sep=','):
    """
    Read the expression matrix.
    Layout: rows = genes, columns = samples, gene name in the first column.
    """
    print(f"\n[expression]")
    print(f"  file: {filepath}")
    
    df = pd.read_csv(filepath, sep=sep, index_col=0)
    print(f"  genes: {df.shape[0]}")
    print(f"  samples: {df.shape[1]}")
    print(f"  value range: {df.min().min():.2f} - {df.max().max():.2f}")
    
    # name the index
    df.index.name = 'GeneSymbol'
    
    return df


def load_gene_lengths(filepath, sep=','):
    """
    Read the gene length table.
    Layout: gene name in a Gene column, length in a Length_bp column.
    """
    print(f"\n[gene lengths]")
    print(f"  file: {filepath}")
    
    df = pd.read_csv(filepath, sep=sep)
    
    # check and adjust the column names
    if 'Gene' in df.columns and 'Length_bp' in df.columns:
        gene_lengths = df.set_index('Gene')['Length_bp']
    elif 'gene' in df.columns and 'length_bp' in df.columns:
        gene_lengths = df.set_index('gene')['length_bp']
    elif 'gene' in df.columns and 'Length_bp' in df.columns:
        gene_lengths = df.set_index('gene')['Length_bp']
    elif 'Gene' in df.columns and 'length_bp' in df.columns:
        gene_lengths = df.set_index('Gene')['length_bp']
    else:
        # fall back to the first column as the name and the second as the length
        gene_lengths = df.set_index(df.columns[0])[df.columns[1]]
    
    print(f"  genes: {len(gene_lengths)}")
    print(f"  length range: {gene_lengths.min():.0f} - {gene_lengths.max():.0f} bp")
    
    return gene_lengths


def counts_to_tpm(counts_df, gene_lengths):
    """
    Raw counts to TPM.
    
    TPM = (counts / gene_length) / sum(counts / gene_length) * 1e6
    
    Args:
        counts_df: count matrix (rows: genes, columns: samples)
        gene_lengths: gene lengths (Series indexed by gene name)
    
    Returns:
        a DataFrame of TPM values
    """
    print(f"\n[TPM]")
    
    # only the genes both sides have
    common_genes = counts_df.index.intersection(gene_lengths.index)
    print(f"  genes in the counts: {len(counts_df)}")
    print(f"  genes with a length: {len(gene_lengths)}")
    print(f"  shared: {len(common_genes)}")
    
    if len(common_genes) == 0:
        raise ValueError("the counts and the gene lengths share no genes")
    
    # filter to the shared genes
    counts_filtered = counts_df.loc[common_genes]
    lengths_filtered = gene_lengths.loc[common_genes]
    
    # RPK (Reads Per Kilobase) = counts / (gene_length / 1000)
    rpk = counts_filtered.div(lengths_filtered / 1000, axis=0)
    
    # TPM = RPK / sum(RPK) * 1e6
    tpm = rpk.div(rpk.sum(axis=0), axis=1) * 1e6
    
    print(f"  done")
    print(f"  TPM range: {tpm.min().min():.4f} - {tpm.max().max():.2f}")
    
    return tpm


def log2_transform(tpm_df):
    """
    log2(TPM + 1).
    """
    print(f"\n[log2(TPM + 1)]")
    
    log_tpm = np.log2(tpm_df + 1)
    
    print(f"  done")
    print(f"  value range: {log_tpm.min().min():.4f} - {log_tpm.max().max():.4f}")
    
    return log_tpm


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


def load_reference_genes(filepath):
    """
    Read a reference gene list.
    """
    print(f"\n[reference gene list]")
    print(f"  file: {filepath}")
    
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
        genes = df.iloc[:, 0].tolist()
    else:
        with open(filepath, 'r') as f:
            genes = [line.strip() for line in f if line.strip()]
    
    print(f"  genes: {len(genes)}")
    
    return genes


def extract_common_genes(expression_df, reference_genes):
    """
    Genes shared by the expression data and the reference list.
    """
    print(f"\n[shared genes]")
    
    expr_genes = set(expression_df.index)
    ref_genes = set(reference_genes)
    
    common_genes = expr_genes & ref_genes
    
    print(f"  genes in the expression data: {len(expr_genes)}")
    print(f"  genes in the reference: {len(ref_genes)}")
    print(f"  shared: {len(common_genes)}")
    print(f"  coverage: {len(common_genes)/len(ref_genes)*100:.1f}%")
    
    # report the missing genes (first ten)
    missing_genes = ref_genes - expr_genes
    if missing_genes:
        print(f"  missing: {len(missing_genes)}")
        print(f"  for example: {list(missing_genes)[:10]}")
    
    return sorted(list(common_genes))


def transpose_to_sample_rows(df):
    """
    Transpose to rows = samples, columns = genes,
    which is how the training data (CCLE) is laid out.
    """
    df_t = df.T
    df_t.index.name = 'SampleID'
    return df_t


def process_rnaseq_data(
    expression_path,
    gene_lengths_path,
    reference_path,
    output_path,
    sep=','
):
    """
    Reshape one RNA-seq cohort.
    
    Args:
        expression_path: expression matrix (raw counts)
        gene_lengths_path: gene length table
        reference_path: reference gene list, or the training matrix
        output_path: where to write the result
        sep: field separator
    """
    # read the expression data
    counts_df = load_expression_data(expression_path, sep=sep)
    
    # read the gene lengths
    gene_lengths = load_gene_lengths(gene_lengths_path, sep=sep)
    
    # counts to TPM
    tpm_df = counts_to_tpm(counts_df, gene_lengths)
    
    # log2(TPM + 1)
    log_tpm_df = log2_transform(tpm_df)
    
    # get the reference gene list
    if reference_path.endswith('.txt'):
        reference_genes = load_reference_genes(reference_path)
    else:
        reference_genes = extract_genes_from_training_data(reference_path, sep=sep)
    
    # find the shared genes
    common_genes = extract_common_genes(log_tpm_df, reference_genes)
    
    # keep them
    expression_filtered = log_tpm_df.loc[common_genes]
    
    # fill the missing genes with zeros
    missing_genes = set(reference_genes) - set(common_genes)
    if missing_genes:
        print(f"\n[filling missing genes]")
        print(f"  {len(missing_genes)} genes filled with 0")
        
        missing_df = pd.DataFrame(
            0,
            index=sorted(list(missing_genes)),
            columns=expression_filtered.columns
        )
        
        expression_filtered = pd.concat([expression_filtered, missing_df])
        expression_filtered = expression_filtered.loc[reference_genes]
    
    # transpose to rows = samples, columns = genes
    expression_final = transpose_to_sample_rows(expression_filtered)
    
    # write it out
    print(f"\n[output]")
    print(f"  file: {output_path}")
    print(f"  shape: {expression_final.shape}")
    print(f"  value range: {expression_final.min().min():.4f} - {expression_final.max().max():.4f}")
    
    expression_final.to_csv(output_path)
    
    return expression_final


def main():
    parser = argparse.ArgumentParser(
        description="Reshape an RNA-seq cohort to the training data (TPM + log2)"
    )
    parser.add_argument(
        "--expression",
        required=True,
        help="expression matrix (raw counts; rows: genes, columns: samples)"
    )
    parser.add_argument(
        "--gene-lengths",
        required=True,
        help="gene length table (Gene, Length_bp columns)"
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
        "--sep",
        default=",",
        help="field separator (default: comma)"
    )
    
    args = parser.parse_args()
    
    process_rnaseq_data(
        expression_path=args.expression,
        gene_lengths_path=args.gene_lengths,
        reference_path=args.reference,
        output_path=args.output,
        sep=args.sep
    )


if __name__ == "__main__":
    main()