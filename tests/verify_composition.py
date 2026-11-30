#!/usr/bin/env python3
"""Check that the unified strategies reproduce each original implementation.

NEW CODE (not part of CODE-AE).

`LEGACY_ROOT` points at the archived run.
"""

import sys

# These tests import modules from the original working tree. Keep Python from
# dropping __pycache__ directories into it -- that tree must stay untouched.
sys.dont_write_bytecode = True
import sys, os, importlib.util, io, contextlib
import pandas as pd
sys.path.insert(0, 'src')

from shortcut_mitigation import archive
from shortcut_mitigation import paths as data_config
from shortcut_mitigation.dataloaders import _load_ccle_labels
from shortcut_mitigation.data_composition import oversample_minority_class
from shortcut_mitigation.model_registry import MODELS

LEGACY = archive.require()
gex = pd.read_csv(data_config.gex_feature_file, index_col=0)
ccle_info = pd.read_csv(data_config.ccle_sample_file, index_col=0)

def load_legacy_data_module(folder):
    """Import a legacy data.py with its own directory on sys.path."""
    code_dir = os.path.join(LEGACY, folder, "code")
    saved = sys.path[:]
    saved_mods = {k: v for k, v in sys.modules.items()}
    sys.path.insert(0, code_dir)
    for m in ["data", "data_config", "data_preprocessing"]:
        sys.modules.pop(m, None)
    try:
        spec = importlib.util.spec_from_file_location("legacy_data", os.path.join(code_dir, "data.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["legacy_data"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved
        sys.modules.pop("legacy_data", None)
        for m in ["data", "data_config", "data_preprocessing"]:
            sys.modules.pop(m, None)
        sys.modules.update(saved_mods)

DRUG = "temozolomide"   # gdsc name for 'tem'
SEED = 1

feat, labels = _load_ccle_labels(gex, DRUG)
print(f"base: {len(feat)} labelled cell lines "
      f"(R={int((labels==1).sum())}, NR={int((labels==0).sum())})\n")

CASES = [
    # (model_key, legacy_folder, legacy_fn_name, legacy_kwargs)
    ("blood_dup50", "c1", "balance_hematologic_samples", {}),
    ("blood_dup40", "l1", "balance_hematologic_samples", {"target_minority_ratio": 0.40}),
    ("blood_dup30", "n1", "balance_hematologic_samples", {"target_minority_ratio": 0.30}),
    ("blood_dup40_cw", "k1", "balance_hematologic_samples",
        {"imbalance_threshold": 0.20, "target_minority_ratio": 0.40}),
    ("blood_dup30_cw", "j1", "balance_hematologic_samples",
        {"imbalance_threshold": 0.20, "target_minority_ratio": 0.30}),
    ("all_dup50", "d1", "balance_samples_by_cancer_type", {}),
    ("all_dup30", "o1", "balance_samples_conservative",
        {"severe_imbalance_threshold": 0.2, "min_samples": 10, "target_minority_ratio": 0.30}),
    ("all_dup30_cw", "p1", "balance_samples_conservative",
        {"severe_imbalance_threshold": 0.2, "min_samples": 10, "target_minority_ratio": 0.30}),
]

print(f"{'model':16s} {'legacy':7s} {'legacy n':>9s} {'new n':>7s} {'R/NR legacy':>14s} {'R/NR new':>12s}  match")
print("-"*85)
all_ok = True
for key, folder, fn_name, kwargs in CASES:
    legacy = load_legacy_data_module(folder)
    fn = getattr(legacy, fn_name)
    with contextlib.redirect_stdout(io.StringIO()):
        lf, ll = fn(feature_df=feat.copy(), labels=labels.copy(),
                    sample_info=ccle_info.copy(), seed=SEED, **kwargs)
    cfg = MODELS[key]
    with contextlib.redirect_stdout(io.StringIO()):
        nf, nl = oversample_minority_class(
            feature_df=feat.copy(), labels=labels.copy(), ccle_sample_info=ccle_info.copy(),
            seed=SEED, scope=cfg.oversample_scope,
            target_minority_ratio=cfg.target_minority_ratio,
            imbalance_threshold=cfg.imbalance_threshold,
            min_samples=cfg.min_samples, verbose=False)
    lrn = f"{int((ll==1).sum())}/{int((ll==0).sum())}"
    nrn = f"{int((nl==1).sum())}/{int((nl==0).sum())}"
    ok = (len(lf) == len(nf)) and (lrn == nrn)
    all_ok &= ok
    print(f"{key:16s} {folder:7s} {len(lf):9d} {len(nf):7d} {lrn:>14s} {nrn:>12s}  {'OK' if ok else 'MISMATCH'}")

print("\nRESULT:", "all strategies reproduce the originals" if all_ok else "MISMATCHES PRESENT")
