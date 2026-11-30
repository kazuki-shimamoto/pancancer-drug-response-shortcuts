#!/usr/bin/env python3
"""Compare a freshly trained run against the archived original.

NEW CODE (not part of CODE-AE).
"""

import argparse
import glob
import json
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.dont_write_bytecode = True

from shortcut_mitigation import archive
from shortcut_mitigation.model_registry import get  # noqa: E402

ARCHIVE = archive.require()
SELECTED = "pretrain_num_epochs_100_train_num_epochs_3000_dop_0.0"


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def setting_of(path):
    """The hyper-parameter string a result file is named for."""
    return os.path.basename(path).replace("_ft_evaluation_results.json", "")


def archived_result(model, drug, seed_index, setting=SELECTED):
    """The published run's fine-tuning metrics at one hyper-parameter setting."""
    folder = f"{model.legacy_folder}{seed_index}"
    path = (f"{ARCHIVE}/{folder}/code/model_save/code_adv_norm/AUC/{drug}/"
            f"{setting}_ft_evaluation_results.json")
    return load_json(path) if os.path.exists(path) else None


def fresh_result(runs_root, model, seed, drug):
    """The fresh run's metrics, with the setting it was trained at.

    Returns (metrics, setting) so the archived side can be read at the same
    point of the grid -- comparing across settings would measure the grid, not
    the reproduction.
    """
    pattern = (f"{runs_root}/{model.key}/seed_{seed}/model_save/code_adv_norm/"
               f"AUC/{drug}/*_ft_evaluation_results.json")
    hits = sorted(glob.glob(pattern))
    if not hits:
        return None, None
    return load_json(hits[0]), setting_of(hits[0])


def describe(name, values):
    return (f"  {name:22s} n={len(values)}  mean={statistics.mean(values):.4f}  "
            f"sd={statistics.stdev(values):.4f}  "
            f"range=[{min(values):.4f}, {max(values):.4f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="original")
    parser.add_argument("--drug", default="tem")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seed-index", type=int, default=None,
                        help="archived folder number (defaults to 1 for seed 1, ...)")
    parser.add_argument("--runs-root", default=os.path.join(REPO, "runs"))
    args = parser.parse_args()

    model = get(args.model)
    seed_index = args.seed_index or {1: 1, 2: 2, 3: 3, 4: 4, 2020: 5}[args.seed]

    fresh, setting = fresh_result(args.runs_root, model, args.seed, args.drug)
    if fresh is None:
        raise SystemExit(f"no fresh result under {args.runs_root}")

    # Read the archive at whatever setting the fresh run used, so the two sides
    # are the same point of the grid.
    archived = archived_result(model, args.drug, seed_index, setting)

    print(f"model={model.display_name}  drug={args.drug}  seed={args.seed}")
    print(f"archived folder: {model.legacy_folder}{seed_index}")
    print(f"setting: {setting}\n")

    if archived is None:
        raise SystemExit(
            f"the archive has no result at {setting} for "
            f"{model.legacy_folder}{seed_index}/{args.drug}.\n"
            f"Train at a setting the archive also ran, or pass --seed-index.")

    print("=== AUROC over the 5 cross-validation folds ===")
    print(describe("archived (original)", archived["auroc"]))
    print(describe("fresh (this repo)", fresh["auroc"]))
    print(f"\n  archived folds: {[f'{v:.4f}' for v in archived['auroc']]}")
    print(f"  fresh folds   : {[f'{v:.4f}' for v in fresh['auroc']]}")

    delta = statistics.mean(fresh["auroc"]) - statistics.mean(archived["auroc"])
    print(f"\n  mean difference (fresh - archived): {delta:+.4f}")

    print("\n=== other metrics (mean over folds) ===")
    print(f"  {'metric':10s} {'archived':>10s} {'fresh':>10s} {'diff':>10s}")
    for metric in ["acc", "aps", "f1", "auprc"]:
        if metric in archived and metric in fresh:
            a, f = statistics.mean(archived[metric]), statistics.mean(fresh[metric])
            print(f"  {metric:10s} {a:10.4f} {f:10.4f} {f - a:+10.4f}")

    print("\n=== structural checks ===")
    checks = [
        ("fold count is 5", len(fresh["auroc"]) == 5),
        ("same fold count as archive", len(fresh["auroc"]) == len(archived["auroc"])),
        ("all AUROC in [0, 1]", all(0 <= v <= 1 for v in fresh["auroc"])),
        ("metrics present", all(k in fresh for k in ["auroc", "acc", "aps", "f1", "auprc"])),
    ]
    for label, passed in checks:
        print(f"  {'OK  ' if passed else 'FAIL'} {label}")

    print("\nNote: GPU non-determinism means the fold values will not match exactly.")
    return 0 if all(p for _, p in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
