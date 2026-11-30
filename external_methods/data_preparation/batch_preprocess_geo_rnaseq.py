#!/usr/bin/env python3
"""Run preprocess_geo_rnaseq.py over every RNA-seq cohort directory.
"""

import os
import glob
import argparse
import subprocess
import sys


def find_rnaseq_folders(base_dir):
    """
    Directories under base_dir whose name contains "RNAseq".
    """
    folders = []
    
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path) and 'RNAseq' in item:
            folders.append(item_path)
    
    return sorted(folders)


def find_matrix_file(folder):
    """
    The matrix_.csv in a cohort directory.
    """
    pattern = os.path.join(folder, 'matrix_*.csv')
    files = glob.glob(pattern)
    
    if files:
        return files[0]
    
    # fall back to matrix.csv
    matrix_csv = os.path.join(folder, 'matrix.csv')
    if os.path.exists(matrix_csv):
        return matrix_csv
    
    return None


def run_preprocess(
    expression_path,
    gene_lengths_path,
    reference_path,
    output_path,
    sep=','
):
    """
    Run preprocess_geo_rnaseq.py as a subprocess.
    """
    # the sibling script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    preprocess_script = os.path.join(script_dir, 'preprocess_geo_rnaseq.py')
    
    # build the command
    cmd = [
        sys.executable,
        preprocess_script,
        '--expression', expression_path,
        '--gene-lengths', gene_lengths_path,
        '--reference', reference_path,
        '--output', output_path,
        '--sep', sep
    ]
    
    # run it
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    return result


def batch_preprocess(
    base_dir,
    reference_path,
    gene_lengths_path,
    output_dir=None,
    sep=','
):
    """
    Process every cohort directory found under base_dir.
    
    Args:
        base_dir: directory to search
        reference_path: reference gene list, or the training matrix
        gene_lengths_path: gene length table
        output_dir: where results go (None: into each cohort directory)
        sep: field separator
    """
    print("=" * 60)
    print("RNA-seq batch preprocessing")
    print("  - counts to TPM")
    print("  - log2(TPM + 1)")
    print("=" * 60)
    
    # the gene length table has to be there
    if not os.path.exists(gene_lengths_path):
        print(f"\nerror: no gene length file at {gene_lengths_path}")
        return
    
    # find the cohort directories
    folders = find_rnaseq_folders(base_dir)
    
    print(f"\n[found]")
    print(f"  base directory: {base_dir}")
    print(f"  RNAseq directories: {len(folders)}")
    print(f"  gene lengths: {gene_lengths_path}")
    
    if not folders:
        print("  warning: no RNAseq directory found")
        return
    
    for folder in folders:
        print(f"    - {os.path.basename(folder)}")
    
    # create the output directory
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # process each one
    results = []
    
    for folder in folders:
        folder_name = os.path.basename(folder)
        print(f"\n{'=' * 60}")
        print(f"processing: {folder_name}")
        print('=' * 60)
        
        # locate matrix_.csv
        matrix_file = find_matrix_file(folder)
        
        if not matrix_file:
            print(f"  skipped: no matrix_.csv")
            results.append({
                'folder': folder_name,
                'status': 'skipped',
                'reason': 'matrix file not found'
            })
            continue
        
        print(f"  input: {os.path.basename(matrix_file)}")
        
        # decide the output path
        if output_dir:
            output_path = os.path.join(output_dir, f"{folder_name}_processed.csv")
        else:
            output_path = os.path.join(folder, 'processed_expression.csv')
        
        # run preprocess_geo_rnaseq.py
        try:
            result = run_preprocess(
                expression_path=matrix_file,
                gene_lengths_path=gene_lengths_path,
                reference_path=reference_path,
                output_path=output_path,
                sep=sep
            )
            
            if result.returncode == 0:
                print(result.stdout)
                results.append({
                    'folder': folder_name,
                    'status': 'success',
                    'output': output_path
                })
            else:
                print(f"  error: {result.stderr}")
                results.append({
                    'folder': folder_name,
                    'status': 'error',
                    'reason': result.stderr
                })
                
        except Exception as e:
            print(f"  exception: {str(e)}")
            results.append({
                'folder': folder_name,
                'status': 'error',
                'reason': str(e)
            })
    
    # summary
    print(f"\n{'=' * 60}")
    print("Summary")
    print('=' * 60)
    
    success = [r for r in results if r['status'] == 'success']
    skipped = [r for r in results if r['status'] == 'skipped']
    errors = [r for r in results if r['status'] == 'error']
    
    print(f"  succeeded: {len(success)}")
    print(f"  skipped:   {len(skipped)}")
    print(f"  errored:   {len(errors)}")
    
    if success:
        print(f"\n[succeeded]")
        for r in success:
            print(f"  - {r['folder']}")
            print(f"    output: {r['output']}")
    
    if skipped:
        print(f"\n[skipped]")
        for r in skipped:
            print(f"  - {r['folder']}: {r['reason']}")
    
    if errors:
        print(f"\n[errored]")
        for r in errors:
            print(f"  - {r['folder']}: {r['reason'][:100]}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run preprocess_geo_rnaseq.py over every RNA-seq cohort directory"
    )
    parser.add_argument(
        "--base-dir",
        default=".",
        help="directory to search (default: the current one)"
    )
    parser.add_argument(
        "--reference",
        required=True,
        help="reference gene list (.txt) or training matrix (.csv)"
    )
    parser.add_argument(
        "--gene-lengths",
        required=True,
        help="gene length table (Gene, Length_bp columns)"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="output directory (default: into each cohort directory)"
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="field separator (default: comma)"
    )
    
    args = parser.parse_args()
    
    batch_preprocess(
        base_dir=args.base_dir,
        reference_path=args.reference,
        gene_lengths_path=args.gene_lengths,
        output_dir=args.output_dir,
        sep=args.sep
    )


if __name__ == "__main__":
    main()