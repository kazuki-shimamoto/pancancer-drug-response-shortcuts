#!/usr/bin/env python3
"""Where these scripts look for the repository and for the saved runs.

`SHORTCUT_REPO` overrides the repository root and `SHORTCUT_REPLICATE_ROOTS`
the run roots, colon-separated, replicate 1 first.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get(
    "SHORTCUT_REPO", os.path.dirname(os.path.dirname(HERE)))

CCLE_WIDE = os.path.join(REPO, "data", "external_methods", "unified_expr",
                         "ccle_unified.csv")


def replicate_roots(n=5):
    """{1: root, 2: root, ...} for as many roots as are configured."""
    configured = os.environ.get("SHORTCUT_REPLICATE_ROOTS", "").strip()
    roots = ([p for p in configured.split(os.pathsep) if p] if configured
             else [os.path.join(REPO, "external_runs")])
    return {i + 1: root for i, root in enumerate(roots[:n])}


def add_sys_path():
    """Make the repository's own modules importable.

    external_methods/transact is needed because transact_model.pkl was written
    by module name and unpickling looks it up.
    """
    for part in (("analysis",), ("src",), ("external_methods", "vaen"),
                 ("external_methods", "transact")):
        path = os.path.join(REPO, *part)
        if path not in sys.path:
            sys.path.insert(0, path)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
