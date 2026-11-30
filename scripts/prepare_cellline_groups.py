#!/usr/bin/env python3
"""Group CCLE expression into per-(cancer type, response) files.

DERIVED FROM the study's `my_extract_gene_expr_each_cancer.py`.
"""

import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from shortcut_mitigation import paths as data_config
from shortcut_mitigation.model_registry import DRUG_FULL_NAMES

# Only the five cell-line drugs have GDSC labels to split on.
GDSC_DRUG_NAMES = {
    "fu": "5-Fluorouracil",
    "cis": "Cisplatin",
    "gem": "Gemcitabine",
    "sor": "Sorafenib",
    "tem": "Temozolomide",
}


def normalize_cell_line_name(name):
    """CCLE and GDSC spell cell-line names differently; strip dashes and case."""
    if pd.isna(name):
        return ""
    return str(name).replace("-", "").upper()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", default=None,
                        help="where to write gene_expr_<drug>_each_cancer/ "
                             "(default: the extra-data root, see "
                             "shortcut_mitigation.paths). Point this at an "
                             "archived run's data/my_dat to rebuild its copy.")
    args = parser.parse_args()

    output_root = args.output_root or data_config.extra_data_folder
    os.makedirs(output_root, exist_ok=True)

    print(data_config.describe())
    data_config.require_data()
    gene_df = pd.read_csv(data_config.gex_feature_file, index_col=0)
    gdsc = pd.concat([pd.read_csv(data_config.gdsc_target_file1),
                      pd.read_csv(data_config.gdsc_target_file2)], ignore_index=True)
    sample_info = pd.read_csv(data_config.ccle_sample_file)

    sample_info["merge_key"] = sample_info["stripped_cell_line_name"].apply(normalize_cell_line_name)
    sample_info_subset = sample_info[["merge_key", "DepMap_ID", "primary_disease"]] \
        .drop_duplicates(subset="merge_key")

    for drug_abbr, gdsc_name in GDSC_DRUG_NAMES.items():
        print(f"\n=== {DRUG_FULL_NAMES[drug_abbr]} ({drug_abbr}) ===")
        output_dir = os.path.join(output_root, f"gene_expr_{drug_abbr}_each_cancer")

        drug_df = gdsc[gdsc["DRUG_NAME"] == gdsc_name].copy()
        if drug_df.empty:
            print(f"  no GDSC rows for {gdsc_name}; skipping")
            continue

        # Same binarisation as training: Z_SCORE <= 0 -> sensitive (responder).
        drug_df["Response_Label"] = drug_df["Z_SCORE"].apply(
            lambda z: "Sensitive" if z <= 0 else "Resistant")
        drug_df["merge_key"] = drug_df["CELL_LINE_NAME"].apply(normalize_cell_line_name)

        merged = pd.merge(drug_df, sample_info_subset, on="merge_key", how="inner")
        valid_ids = set(merged["DepMap_ID"]) & set(gene_df.index)
        if not valid_ids:
            print("  no cell lines shared with the expression matrix; skipping")
            continue
        print(f"  {len(valid_ids)} cell lines")

        meta = merged[["DepMap_ID", "primary_disease", "Response_Label"]] \
            .drop_duplicates(subset="DepMap_ID").set_index("DepMap_ID")
        combined = meta.join(gene_df.loc[list(valid_ids)], how="inner")

        os.makedirs(output_dir, exist_ok=True)
        written = 0
        for (disease, response), group in combined.groupby(["primary_disease", "Response_Label"]):
            safe_disease = re.sub(r"[^\w\-_.]", "_", str(disease))
            path = os.path.join(output_dir, f"{safe_disease}_{response}.csv")
            group.drop(columns=["primary_disease", "Response_Label"]).to_csv(path)
            written += 1
        print(f"  wrote {written} files to {output_dir}")


if __name__ == "__main__":
    main()
