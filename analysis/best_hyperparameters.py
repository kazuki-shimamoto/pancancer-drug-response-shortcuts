#!/usr/bin/env python3
"""Recover the per-condition best hyper-parameters from the archived grid search.

NEW CODE (not part of CODE-AE).
"""

import argparse
import glob
import json
import os
import re
import statistics
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.dont_write_bytecode = True

from shortcut_mitigation import archive
from shortcut_mitigation.model_registry import MANUSCRIPT_DRUGS, MODELS, SEEDS  # noqa: E402

ARCHIVE = archive.require()
PATTERN = re.compile(
    r"pretrain_num_epochs_(\d+)_train_num_epochs_(\d+)_dop_([\d.]+)"
    r"_ft_evaluation_results\.json"
)


def grid_results(directory):
    """[(mean_auroc, pretrain, train, dop, folds)] for one (model, seed, drug)."""
    rows = []
    for path in glob.glob(os.path.join(directory, "*_ft_evaluation_results.json")):
        match = PATTERN.match(os.path.basename(path))
        if not match:
            continue
        try:
            with open(path) as handle:
                data = json.load(handle)
        except (json.JSONDecodeError, OSError):
            continue
        if not data.get("auroc"):
            continue
        rows.append({
            "mean_auroc": statistics.mean(data["auroc"]),
            "pretrain_num_epochs": int(match.group(1)),
            "train_num_epochs": int(match.group(2)),
            "dop": float(match.group(3)),
            "best_index": tuple(data.get("best_index", [])),
        })
    return rows


def pick_best(rows):
    """Highest mean AUROC; ties broken by (pretrain, train, dop) ascending."""
    if not rows:
        return None, 0
    best_score = max(r["mean_auroc"] for r in rows)
    tied = [r for r in rows if r["mean_auroc"] == best_score]
    tied.sort(key=lambda r: (r["pretrain_num_epochs"], r["train_num_epochs"], r["dop"]))
    return tied[0], len(tied)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", default=ARCHIVE)
    parser.add_argument("--output", default="configs/best_hyperparameters.csv")
    args = parser.parse_args()

    records = []
    for key, model in MODELS.items():
        for index, seed in enumerate(SEEDS, start=1):
            for drug in MANUSCRIPT_DRUGS:
                directory = (f"{args.archive}/{model.legacy_folder}{index}"
                             f"/code/model_save/code_adv_norm/AUC/{drug}")
                if not os.path.isdir(directory):
                    continue
                rows = grid_results(directory)
                best, n_tied = pick_best(rows)
                if best is None:
                    print(f"  warning: no grid results in {directory}")
                    continue
                records.append({
                    "model": key,
                    "legacy_folder": f"{model.legacy_folder}{index}",
                    "seed": seed,
                    "drug": drug,
                    "pretrain_num_epochs": best["pretrain_num_epochs"],
                    "train_num_epochs": best["train_num_epochs"],
                    "dop": best["dop"],
                    "archived_mean_auroc": best["mean_auroc"],
                    "n_settings": len(rows),
                    "n_tied_at_best": n_tied,
                })

    table = pd.DataFrame(records)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    table.to_csv(args.output, index=False)

    print(f"wrote {args.output}  ({len(table)} conditions)")
    print(f"\n  grid points per condition: "
          f"{table.n_settings.min()}-{table.n_settings.max()}")
    print(f"  conditions with a tie at the best score: "
          f"{(table.n_tied_at_best > 1).sum()} / {len(table)}")
    print("\n  selected train_num_epochs:")
    for value, count in sorted(table.train_num_epochs.value_counts().items()):
        print(f"    {value:5d}: {count:3d}")
    print("\n  selected dop:")
    for value, count in sorted(table.dop.value_counts().items()):
        print(f"    {value}: {count}")
    print(f"\n  distinct encoder settings per (model, seed): "
          f"{table.groupby(['model','seed']).apply(lambda g: len(set(zip(g.pretrain_num_epochs, g.train_num_epochs, g.dop))), include_groups=False).mean():.2f} on average")


if __name__ == "__main__":
    main()
