#!/usr/bin/env python3
"""Run preprocess_geo_microarray.py over every microarray cohort directory.
"""

import os
import glob
import argparse
import subprocess
import sys


def find_microarray_folders(base_dir):
    """
    Directories under base_dir whose name contains "Microarray".
    """
    folders = []
    
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path) and 'Microarray' in item:
            folders.append(item_path)
    
    return sorted(folders)


def find_matrix_file(folder):
    """
    The matrix_.csv in a cohort directory.
    """
    pattern = os.path.join(folder, 'matrix_*.csv')
    files = glob.glob(pattern)
    
    if files:
        return files[0]  # the first match
    
    # fall back to matrix.csv
    matrix_csv = os.path.join(folder, 'matrix.csv')
    if os.path.exists(matrix_csv):
        return matrix_csv
    
    return None


def run_preprocess(
    geo_path,
    reference_path,
    output_path,
    clinical_path=None,
    sample_col=None,
    label_col=None,
    rank_transform=False,  # default: no rescaling
    sep=','
):
    """
    Run preprocess_geo_microarray.py as a subprocess.
    """
    # the sibling script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    preprocess_script = os.path.join(script_dir, 'preprocess_geo_microarray.py')
    
    # build the command
    cmd = [
        sys.executable,
        preprocess_script,
        '--geo', geo_path,
        '--reference', reference_path,
        '--output', output_path,
        '--sep', sep
    ]
    
    if clinical_path:
        cmd.extend(['--clinical', clinical_path])
    if sample_col:
        cmd.extend(['--sample-col', sample_col])
    if label_col:
        cmd.extend(['--label-col', label_col])
    if rank_transform:
        cmd.append('--rank-transform')
    
    # run it
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    return result


def batch_preprocess(
    base_dir,
    reference_path,
    output_dir=None,
    clinical_filename=None,
    sample_col=None,
    label_col=None,
    rank_transform=False,  # default: no rescaling
    sep=','
):
    """
    Process every cohort directory found under base_dir.
    
    Args:
        base_dir: directory to search
        reference_path: reference gene list, or the training matrix
        output_dir: where results go (None: into each cohort directory)
        clinical_filename: clinical file to look for inside each directory
        sample_col: sample-ID column in the clinical file
        label_col: label column in the clinical file
        rank_transform: apply the rank transform (default: False)
        sep: field separator
    """
    print("=" * 60)
    print("GEO batch preprocessing")
    print("=" * 60)
    
    # find the cohort directories
    folders = find_microarray_folders(base_dir)
    
    print(f"\n[found]")
    print(f"  base directory: {base_dir}")
    print(f"  Microarray directories: {len(folders)}")
    
    if not folders:
        print("  warning: no Microarray directory found")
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
        
        # the clinical file, if there is one
        clinical_path = None
        if clinical_filename:
            potential_clinical = os.path.join(folder, clinical_filename)
            if os.path.exists(potential_clinical):
                clinical_path = potential_clinical
                print(f"  clinical: {clinical_filename}")
            else:
                print(f"  clinical: not found ({clinical_filename})")
        
        # run preprocess_geo_microarray.py
        try:
            result = run_preprocess(
                geo_path=matrix_file,
                reference_path=reference_path,
                output_path=output_path,
                clinical_path=clinical_path,
                sample_col=sample_col,
                label_col=label_col,
                rank_transform=rank_transform,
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
        description="Run preprocess_geo_microarray.py over every microarray cohort directory"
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
        "--output-dir",
        default=None,
        help="output directory (default: into each cohort directory)"
    )
    parser.add_argument(
        "--clinical-filename",
        default=None,
        help="clinical file to look for inside each directory"
    )
    parser.add_argument(
        "--sample-col",
        default=None,
        help="sample-ID column in the clinical file"
    )
    parser.add_argument(
        "--label-col",
        default=None,
        help="label column in the clinical file"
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
    
    batch_preprocess(
        base_dir=args.base_dir,
        reference_path=args.reference,
        output_dir=args.output_dir,
        clinical_filename=args.clinical_filename,
        sample_col=args.sample_col,
        label_col=args.label_col,
        rank_transform=args.rank_transform,  # False by default
        sep=args.sep
    )


if __name__ == "__main__":
    main()