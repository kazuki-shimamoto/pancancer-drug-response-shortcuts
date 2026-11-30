"""Import shim for the vendored, unmodified CODE-AE modules.

NEW CODE (not part of CODE-AE).
"""

import os
import sys

_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
UPSTREAM_DIR = os.path.join(_SRC_DIR, "codeae_upstream")
# Supplies `data_config`, which upstream imports by that name; see the shim's docstring.
COMPAT_DIR = os.path.join(_SRC_DIR, "upstream_compat")

for _path in (COMPAT_DIR, UPSTREAM_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# ruff: noqa: E402  (imports must follow the sys.path setup above)
# Must run before any upstream module is imported: upstream calls
# precision_recall_curve with a keyword scikit-learn 1.7 removed.
import sklearn_legacy                                     # noqa: E402

sklearn_legacy.apply()

import train_code_adv                                     # noqa: F401
from data_preprocessing import align_feature              # noqa: F401
from encoder_decoder import EncoderDecoder                # noqa: F401
from evaluation_utils import (                            # noqa: F401
    evaluate_target_classification_epoch,
    model_save_check,
    predict_target_classification,
)
from mlp import MLP                                       # noqa: F401

__all__ = [
    "UPSTREAM_DIR",
    "COMPAT_DIR",
    "train_code_adv",
    "align_feature",
    "EncoderDecoder",
    "evaluate_target_classification_epoch",
    "model_save_check",
    "predict_target_classification",
    "MLP",
]
