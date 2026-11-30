"""Keep the vendored CODE-AE code working on modern scikit-learn.

NEW CODE (not part of CODE-AE).
"""

import inspect

import sklearn.metrics


def _needs_probas_pred_shim():
    try:
        signature = inspect.signature(sklearn.metrics.precision_recall_curve)
    except (TypeError, ValueError):
        return False
    return "probas_pred" not in signature.parameters


def apply():
    """Install the shim if the installed scikit-learn needs it. Idempotent."""
    if getattr(sklearn.metrics.precision_recall_curve, "_codeae_shimmed", False):
        return False
    if not _needs_probas_pred_shim():
        return False

    original = sklearn.metrics.precision_recall_curve

    def precision_recall_curve(*args, **kwargs):
        if "probas_pred" in kwargs:
            kwargs["y_score"] = kwargs.pop("probas_pred")
        return original(*args, **kwargs)

    precision_recall_curve.__doc__ = original.__doc__
    precision_recall_curve._codeae_shimmed = True
    precision_recall_curve._codeae_original = original
    sklearn.metrics.precision_recall_curve = precision_recall_curve
    return True
