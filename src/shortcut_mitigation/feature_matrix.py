"""Point the data root at the feature matrix a given model trains on.

NEW CODE (not part of CODE-AE).

`CODEAE_DATA_ROOT` overrides the data root.
"""

import os
import sys

from .model_registry import MODELS

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))


def select(model_key):
    """Set CODEAE_DATA_ROOT for `model_key`; return the root, or None.

    Does nothing when the model shares the common matrix, or when the caller
    has already set CODEAE_DATA_ROOT explicitly.
    """
    if os.environ.get("CODEAE_DATA_ROOT"):
        return None
    model = MODELS.get(model_key)
    if model is None or not model.feature_root:
        return None
    root = os.path.join(REPO_ROOT, model.feature_root)
    if not os.path.isdir(root):
        raise SystemExit(
            f"{model.key} trains on {model.feature_root}, which is missing.\n"
            f"Build it with:\n"
            f"  python scripts/prepare_exclude_blood_features.py --output "
            f"{os.path.join(root, 'preprocessed_dat', 'uq1000_feature.csv')}")
    os.environ["CODEAE_DATA_ROOT"] = root
    return root


def select_from_argv(argv=None):
    """`select()` for the `--model` value on the command line."""
    argv = sys.argv if argv is None else argv
    for i, token in enumerate(argv):
        if token == "--model" and i + 1 < len(argv):
            return select(argv[i + 1])
        if token.startswith("--model="):
            return select(token.split("=", 1)[1])
    return None
