#!/usr/bin/env python3
"""
Data consistency check
Looks for duplicates and inconsistencies in the drug response data
"""

import pandas as pd
import sys

# Paths resolve inside the repository, so a checkout is self-contained;
# data/external_methods/ is populated by the user (README, Data). This block is
# the only change from the original working copy.
import os as _os
_DATA = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))),
    "data", "external_methods")

GDSC_DIR = _os.path.join(_DATA, 'gdsc_union')
# Pooled per drug by scripts/build_gdsc_union.py, not one GDSC drug ID; the
# per-ID names are kept beside them for reference.
LEGACY_DRUG_FILES = {
    '5-Fluorouracil': '1073_5-Fluorouracil.csv',
    'Cisplatin': '1005_Cisplatin.csv',
    'Sorafenib': '30_Sorafenib.csv',
}
DRUG_FILES = {drug: f'{drug}.csv' for drug in LEGACY_DRUG_FILES}

print("=" * 60)
print("Drug Response Data Integrity Check")
print("=" * 60)

for drug_name, drug_file in DRUG_FILES.items():
    filepath = f"{GDSC_DIR}/{drug_file}"
    
    try:
        df = pd.read_csv(filepath)
        
        print(f"\n{drug_name}:")
        print(f"  File: {drug_file}")
        print(f"  Total rows: {len(df)}")
        print(f"  Columns: {list(df.columns)}")
        
        if 'ModelID' in df.columns:
            n_unique = df['ModelID'].nunique()
            n_total = len(df)
            n_duplicates = n_total - n_unique
            
            print(f"  Unique ModelIDs: {n_unique}")
            print(f"  Total ModelIDs: {n_total}")
            print(f"  Duplicates: {n_duplicates}")
            
            if n_duplicates > 0:
                print(f"  ⚠ WARNING: {n_duplicates} duplicate ModelIDs found!")
                
                # show the duplicated samples
                duplicates = df[df.duplicated(subset=['ModelID'], keep=False)]
                duplicate_ids = duplicates['ModelID'].unique()[:5]
                print(f"  Example duplicate IDs: {duplicate_ids.tolist()}")
            else:
                print(f"  ✓ No duplicates")
        
        if 'AUC' in df.columns:
            auc_stats = df['AUC'].describe()
            print(f"  AUC range: [{auc_stats['min']:.3f}, {auc_stats['max']:.3f}]")
            print(f"  AUC mean: {auc_stats['mean']:.3f}")
            n_missing = df['AUC'].isna().sum()
            if n_missing > 0:
                print(f"  ⚠ WARNING: {n_missing} missing AUC values")
            else:
                print(f"  ✓ No missing AUC values")
                
    except FileNotFoundError:
        print(f"\n{drug_name}:")
        print(f"  ✗ File not found: {filepath}")
    except Exception as e:
        print(f"\n{drug_name}:")
        print(f"  ✗ Error reading file: {e}")

print("\n" + "=" * 60)
print("Check complete")
print("=" * 60)
