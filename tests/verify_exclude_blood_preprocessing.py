#!/usr/bin/env python3
"""Reproduce the feature matrix the Exclude Blood runs were trained on.

NEW CODE (not part of CODE-AE).
"""

import gzip
import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from shortcut_mitigation import archive  # noqa: E402

ARCHIVE = archive.require()
HEMATOLOGIC_DISEASES = ["Leukemia", "Lymphoma", "Myeloma"]
# Tissue Source Site codes the original script used to spot hematological
# patients. These identify the collecting institution, not the cancer type.
TSS_CODES = ["AB", "GS", "GZ", "FF", "FM", "G8", "FR", "FA", "RQ", "VB"]
HEMATOLOGIC_TCGA = ["acute myeloid leukemia", "diffuse large B-cell lymphoma"]


def rebuild(source_matrix, sample_info):
    """The three preprocessing steps, in order."""
    dropped = set(sample_info[sample_info["primary_disease"]
                              .isin(HEMATOLOGIC_DISEASES)]["DepMap_ID"])
    step1 = source_matrix[~source_matrix.index.isin(dropped)]

    keep = [not (str(i).startswith("TCGA-") and str(i)[5:7] in TSS_CODES)
            for i in step1.index]
    step2 = step1[keep]

    is_cell_line = step2.index.str.startswith("ACH-")
    is_patient = step2.index.str.startswith("TCGA-")
    scaler = StandardScaler()
    cells = pd.DataFrame(scaler.fit_transform(step2[is_cell_line]),
                         index=step2[is_cell_line].index, columns=step2.columns)
    patients = pd.DataFrame(scaler.fit_transform(step2[is_patient]),
                            index=step2[is_patient].index, columns=step2.columns)
    # The original concatenates patients first, then cell lines, then the rest.
    rest = step2[~is_cell_line & ~is_patient]
    return len(step1), len(step2), pd.concat([patients, cells, rest])


def main():
    source = pd.read_csv(f"{ARCHIVE}/b1/data/preprocessed_dat/uq1000_feature.csv",
                         index_col=0)
    sample_info = pd.read_csv(f"{ARCHIVE}/b1/data/raw_dat/CCLE/sample_info.csv")
    archived = pd.read_csv(f"{ARCHIVE}/a1/data/preprocessed_dat/uq1000_feature.csv",
                           index_col=0)

    n1, n2, rebuilt = rebuild(source, sample_info)
    print("=== rebuilding a1's feature matrix from b1's ===")
    print(f"  source            {source.shape[0]:6d}")
    print(f"  after step 1      {n1:6d}  (-{source.shape[0]-n1} cell lines)")
    print(f"  after step 2      {n2:6d}  (-{n1-n2} patients)")
    print(f"  archived a1       {archived.shape[0]:6d}")

    same_set = set(rebuilt.index) == set(archived.index)
    same_order = list(rebuilt.index) == list(archived.index)
    worst = (float(np.abs(rebuilt.loc[archived.index].values - archived.values).max())
             if same_set else float("nan"))
    print(f"\n  index set matches   : {same_set}")
    print(f"  index order matches : {same_order}")
    print(f"  max |difference|    : {worst:.2e}")
    ok = same_set and same_order and worst < 1e-6

    print("\n=== what the TSS-code filter actually removes ===")
    with gzip.open(f"{ARCHIVE}/b1/data/raw_dat/Xena/"
                   "TCGA_phenotype_denseDataOnlyDownload.tsv.gz") as handle:
        phenotype = pd.read_csv(handle, sep="\t", index_col=0)
    tcga = source.index[source.index.str.startswith("TCGA")]
    by_code = [s for s in tcga if str(s)[5:7] in TSS_CODES]
    matched = phenotype.loc[phenotype.index.intersection(by_code)]
    for disease, count in matched["_primary_disease"].value_counts().items():
        flag = "" if disease in HEMATOLOGIC_TCGA else "   <- not hematological"
        print(f"  {count:4d}  {disease}{flag}")
    by_diagnosis = phenotype.loc[phenotype.index.intersection(tcga)]
    print(f"\n  removed by TSS code : {len(by_code)}")
    print(f"  hematological by diagnosis: "
          f"{int(by_diagnosis['_primary_disease'].isin(HEMATOLOGIC_TCGA).sum())}")

    print("\nRESULT:", "preprocessing reproduced exactly" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
