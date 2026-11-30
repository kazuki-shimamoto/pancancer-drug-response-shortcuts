#!/usr/bin/env python3
"""Build the feature matrix for the Exclude Blood model.

DERIVED FROM the three scripts found only in `a1/data/preprocessed_dat/`
"""

import argparse
import gzip
import os
import sys

import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.dont_write_bytecode = True

from shortcut_mitigation import paths as data_config  # noqa: E402
from shortcut_mitigation.cancer_types import (  # noqa: E402
    HEMATOLOGIC_PRIMARY_DISEASES_CCLE,
    HEMATOLOGIC_PRIMARY_DISEASES_TCGA,
)


def build(source_path, ccle_sample_file, xena_sample_file):
    matrix = pd.read_csv(source_path, index_col=0)
    start = len(matrix)

    # --- cell lines: drop by CCLE primary_disease ---
    sample_info = pd.read_csv(ccle_sample_file)
    drop_cells = set(sample_info[sample_info["primary_disease"]
                                 .isin(HEMATOLOGIC_PRIMARY_DISEASES_CCLE)]["DepMap_ID"])
    matrix = matrix[~matrix.index.isin(drop_cells)]
    after_cells = len(matrix)

    # --- patients: drop by Xena _primary_disease (corrected; see docstring) ---
    with gzip.open(xena_sample_file) as handle:
        phenotype = pd.read_csv(handle, sep="\t", index_col=0)
    drop_patients = set(
        phenotype.index[phenotype["_primary_disease"].isin(HEMATOLOGIC_PRIMARY_DISEASES_TCGA)]
    )
    matrix = matrix[~matrix.index.isin(drop_patients)]
    after_patients = len(matrix)

    # --- re-standardise, each domain on its own ---
    is_cell_line = matrix.index.str.startswith("ACH-")
    is_patient = matrix.index.str.startswith("TCGA-")
    cells = pd.DataFrame(StandardScaler().fit_transform(matrix[is_cell_line]),
                         index=matrix[is_cell_line].index, columns=matrix.columns)
    patients = pd.DataFrame(StandardScaler().fit_transform(matrix[is_patient]),
                            index=matrix[is_patient].index, columns=matrix.columns)
    rest = matrix[~is_cell_line & ~is_patient]
    result = pd.concat([patients, cells, rest])

    return result, start, after_cells, after_patients


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=data_config.gex_feature_file)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-link-data-root", action="store_true",
                        help="write only the matrix, without completing the data "
                             "tree around it")
    args = parser.parse_args()

    if args.source == data_config.gex_feature_file:
        data_config.require_data()

    result, start, after_cells, after_patients = build(
        args.source, data_config.ccle_sample_file, data_config.xena_sample_file)

    print(f"  source              {start:6d}")
    print(f"  after cell lines    {after_cells:6d}  (-{start - after_cells})")
    print(f"  after patients      {after_patients:6d}  (-{after_cells - after_patients})")

    for name, subset in (("cell lines", result[result.index.str.startswith("ACH-")]),
                         ("patients", result[result.index.str.startswith("TCGA-")])):
        print(f"  {name:12s} n={len(subset):5d}  per-gene mean |max|="
              f"{subset.mean(axis=0).abs().max():.2e}  sd={subset.std(axis=0).mean():.4f}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    result.to_csv(args.output)
    print(f"\n  wrote {args.output}")

    if args.no_link_data_root:
        return

    # Training needs more than the matrix -- raw_dat/CCLE/sample_info.csv, the
    # Xena phenotype table, the GDSC targets. Link the rest of the source tree
    # in beside the new matrix so the output is a usable data root on its own.
    # `--output .../<root>/preprocessed_dat/uq1000_feature.csv` makes <root> it.
    pre = os.path.dirname(os.path.abspath(args.output))
    link_root = os.path.dirname(pre)
    if os.path.basename(pre) != "preprocessed_dat":
        print("  --output is not inside a preprocessed_dat/ directory; "
              "not completing the tree")
        return

    source_root = data_config.root_data_folder
    if os.path.abspath(link_root) == os.path.abspath(source_root):
        return  # writing back into the source tree; nothing to mirror

    for entry in sorted(os.listdir(source_root)):
        if entry == "preprocessed_dat":
            continue
        target = os.path.join(link_root, entry)
        if not os.path.lexists(target):
            os.symlink(os.path.join(source_root, entry), target)
    for entry in sorted(os.listdir(os.path.join(source_root, "preprocessed_dat"))):
        if entry == "uq1000_feature.csv":
            continue  # the one file this script replaces
        target = os.path.join(pre, entry)
        if not os.path.lexists(target):
            os.symlink(os.path.join(source_root, "preprocessed_dat", entry), target)
    print(f"  data tree ready at {link_root}")


if __name__ == "__main__":
    main()
