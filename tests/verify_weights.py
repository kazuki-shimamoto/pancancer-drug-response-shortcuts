#!/usr/bin/env python3
"""Check class weights and hematological exclusion against the originals.

NEW CODE (not part of CODE-AE).
"""

import sys

# These tests import modules from the original working tree. Keep Python from
# dropping __pycache__ directories into it -- that tree must stay untouched.
sys.dont_write_bytecode = True
import sys, os, importlib.util, io, contextlib
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from shortcut_mitigation import archive
from shortcut_mitigation import paths as data_config
from shortcut_mitigation.dataloaders import _load_ccle_labels
from shortcut_mitigation.class_weighting import compute_sample_weights
from shortcut_mitigation.data_composition import (
    oversample_minority_class, exclude_hematologic_cell_lines)

LEGACY = archive.require()
gex = pd.read_csv(data_config.gex_feature_file, index_col=0)
ccle_info = pd.read_csv(data_config.ccle_sample_file, index_col=0)
feat, labels = _load_ccle_labels(gex, "temozolomide")

def load_legacy(folder):
    code_dir = os.path.join(LEGACY, folder, "code")
    saved_path, saved_mods = sys.path[:], dict(sys.modules)
    sys.path.insert(0, code_dir)
    for m in ["data", "data_config", "data_preprocessing"]:
        sys.modules.pop(m, None)
    try:
        spec = importlib.util.spec_from_file_location("legacy_data", os.path.join(code_dir, "data.py"))
        mod = importlib.util.module_from_spec(spec); sys.modules["legacy_data"] = mod
        spec.loader.exec_module(mod); return mod
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("legacy_data", None)
        for m in ["data", "data_config", "data_preprocessing"]: sys.modules.pop(m, None)
        sys.modules.update(saved_mods)

print("=== CLASS WEIGHTS ===")
# m = blood CW only (no duplication)
leg = load_legacy("m1")
with contextlib.redirect_stdout(io.StringIO()):
    lw, _ = leg.compute_sample_weights_for_hematologic(
        labels=labels, sample_info=ccle_info.copy(), feature_df_index=feat.index)
    nw, _ = compute_sample_weights(labels=labels, ccle_sample_info=ccle_info.copy(),
                                   sample_index=feat.index, scope="hematologic", verbose=False)
weights_ok = bool(np.allclose(lw, nw))
print(f"blood_cw_only (m1): max|diff| = {np.abs(lw-nw).max():.2e}  "
      f"{'OK' if weights_ok else 'MISMATCH'}")

# p = all-cancer CW, applied after all_dup30 oversampling
leg = load_legacy("p1")
with contextlib.redirect_stdout(io.StringIO()):
    bf, bl = oversample_minority_class(
        feature_df=feat.copy(), labels=labels.copy(), ccle_sample_info=ccle_info.copy(),
        seed=1, scope="per_cancer_type", target_minority_ratio=0.30,
        imbalance_threshold=0.20, min_samples=10, verbose=False)
    lw, _ = leg.compute_sample_weights_for_all_cancers(
        labels=bl, sample_info=ccle_info.copy(), feature_df_index=bf.index)
    nw, _ = compute_sample_weights(labels=bl, ccle_sample_info=ccle_info.copy(),
                                   sample_index=bf.index, scope="per_cancer_type", verbose=False)
weights_ok &= bool(np.allclose(lw, nw))
print(f"all_dup30_cw  (p1): max|diff| = {np.abs(lw-nw).max():.2e}  "
      f"{'OK' if np.allclose(lw, nw) else 'MISMATCH'}")

print("\n=== BLOOD EXCLUSION (model a) ===")
leg = load_legacy("a1")
mask = ccle_info['lineage'].isin(leg.BLOOD_CANCER_LINEAGES_CCLE)
mask |= ccle_info['primary_disease'].isin(leg.BLOOD_CANCER_DISEASES_CCLE)
legacy_dropped = set(ccle_info[mask].index) & set(feat.index)
kept, dropped = exclude_hematologic_cell_lines(ccle_info, feat.index)
exclusion_ok = set(dropped) == legacy_dropped
print(f"legacy would drop {len(legacy_dropped)} labelled cell lines; new drops {len(dropped)}  "
      f"{'OK' if exclusion_ok else 'MISMATCH'}")
print(f"kept {len(kept)} of {len(feat)}")

all_ok = weights_ok and exclusion_ok
print("\nRESULT:", "weights and exclusion reproduce the originals"
      if all_ok else "MISMATCHES PRESENT")
sys.exit(0 if all_ok else 1)
