#!/usr/bin/env python3
"""Re-run the refactored pipeline and check it lands on the stored results.

NEW CODE (not part of CODE-AE).
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "analysis"))

from results_io import scores_dir  # noqa: E402
from shortcut_mitigation import archive
from shortcut_mitigation.model_registry import MODELS, SEEDS  # noqa: E402

ARCHIVE = archive.require()
RUNS = REPO / "runs_best"
PATIENTS = REPO / "runs_best_patient"
TOLERANCE = 1e-12


def container(*command, env=None):
    """Run inside the codeae image, returning (ok, output)."""
    full = [str(REPO / "scripts" / "run_in_container.sh")] + [str(c) for c in command]
    result = subprocess.run(full, capture_output=True, text=True,
                            env={**os.environ, **(env or {})})
    return result.returncode == 0, result.stdout + result.stderr


def compare_frames(old_path, new_path, key, value):
    """Largest absolute disagreement on `value`, joined on `key`.

    `key` may be a list; cell-line summaries need (Classifier, Cancer_Type)
    because each classifier contributes a row per cancer type.
    """
    old = pd.read_csv(old_path).set_index(key)[value]
    new = pd.read_csv(new_path).set_index(key)[value]
    shared = old.index.intersection(new.index)
    if len(shared) == 0:
        return None, 0
    return float((new.loc[shared] - old.loc[shared]).abs().max()), len(shared)


def check_cellline(samples, scratch):
    """Re-score stored checkpoints; AUROC must land on the stored numbers."""
    print("\n[cellline] re-scoring stored checkpoints")
    worst, checked, failures = 0.0, 0, []
    for model_key, seed in samples:
        ok, output = container(
            "python", REPO / "scripts" / "score_celllines.py",
            "--model", model_key, "--seed", seed, "--drug", "all",
            "--runs-root", scratch,
            "--eval-data-root", ARCHIVE / "b1" / "data" / "my_dat",
            "--device", "cuda:0")
        if not ok:
            failures.append(f"{model_key}/seed_{seed}: evaluation failed\n{output[-400:]}")
            continue
        for drug in ("fu", "cis", "gem", "sor", "tem"):
            name = f"auc_summary_all_cancers_{drug}.csv"
            stored = scores_dir(RUNS / model_key / f"seed_{seed}") / f"prediction_results_{drug}" / name
            fresh = scores_dir(Path(scratch) / model_key / f"seed_{seed}") / f"prediction_results_{drug}" / name
            if not (stored.exists() and fresh.exists()):
                failures.append(f"{model_key}/seed_{seed}/{drug}: missing ({stored.exists()}, {fresh.exists()})")
                continue
            difference, n = compare_frames(stored, fresh,
                                           ["Classifier", "Cancer_Type"], "AUC")
            if difference is None:
                failures.append(f"{model_key}/seed_{seed}/{drug}: no shared cancer types")
                continue
            worst = max(worst, difference)
            checked += n
        print(f"  {model_key} seed={seed}: max diff so far {worst:.3g}")
    return worst, checked, failures


def check_patient(samples, scratch, cohort="CTR_Microarray_48-I"):
    """Re-score stored checkpoints on one cohort."""
    print(f"\n[patient] re-scoring stored checkpoints on {cohort}")
    worst, checked, failures = 0.0, 0, []
    for model_key, seed in samples:
        ok, output = container(
            "python", REPO / "scripts" / "evaluate_patients.py",
            "--model", model_key, "--seed", seed, "--cohort", cohort,
            "--checkpoint-root", RUNS / model_key / f"seed_{seed}" / "model_save" / "code_adv_norm" / "AUC",
            "--ctr-db-root", ARCHIVE / "b1" / "data" / "my_dat" / "ctr_db",
            "--output-root", scratch, "--device", "cuda:0")
        if not ok:
            failures.append(f"{model_key}/seed_{seed}: evaluation failed\n{output[-400:]}")
            continue
        name = "auroc_summary.csv"
        stored = scores_dir(PATIENTS / model_key / f"seed_{seed}") / "ctr_db" / cohort / name
        fresh = scores_dir(Path(scratch) / model_key / f"seed_{seed}") / "ctr_db" / cohort / name
        if not (stored.exists() and fresh.exists()):
            failures.append(f"{model_key}/seed_{seed}: missing ({stored.exists()}, {fresh.exists()})")
            continue
        difference, n = compare_frames(stored, fresh, "Classifier", "AUROC")
        worst = max(worst, difference or 0.0)
        checked += n
        print(f"  {model_key} seed={seed}: max diff {difference:.3g}")
    return worst, checked, failures


def check_train(samples, scratch):
    """Re-train a condition and diff the checkpoint tensors."""
    import torch
    print("\n[train] re-training conditions and diffing checkpoints")
    worst, checked, failures = 0.0, 0, []
    best = pd.read_csv(REPO / "configs" / "best_hyperparameters.csv")
    for model_key, seed in samples:
        row = best[(best.model == model_key) & (best.seed == int(seed))
                   & (best.drug == "fu")]
        if row.empty:
            failures.append(f"{model_key}/seed_{seed}: no stored hyperparameters")
            continue
        row = row.iloc[0]
        ok, output = container(
            "python", REPO / "scripts" / "train_model.py",
            "--model", model_key, "--drug", "fu", "--seed", seed,
            "--pretrain-epochs", int(row.pretrain_num_epochs),
            "--train-epochs", int(row.train_num_epochs),
            "--dop", row.dop, "--output-root", scratch,
            "--retrain-flag", "--device", "cuda:0")
        if not ok:
            failures.append(f"{model_key}/seed_{seed}: training failed\n{output[-400:]}")
            continue
        for i in range(5):
            name = f"target_classifier_{i}.pt"
            stored = RUNS / model_key / f"seed_{seed}" / "model_save" / "code_adv_norm" / "AUC" / "fu" / name
            fresh = Path(scratch) / model_key / f"seed_{seed}" / "model_save" / "code_adv_norm" / "AUC" / "fu" / name
            if not (stored.exists() and fresh.exists()):
                failures.append(f"{model_key}/seed_{seed}/{name}: missing")
                continue
            a = torch.load(stored, map_location="cpu")
            b = torch.load(fresh, map_location="cpu")
            for key in a:
                difference = float((a[key].float() - b[key].float()).abs().max())
                worst = max(worst, difference)
                checked += 1
        print(f"  {model_key} seed={seed}: max weight diff {worst:.3g}")
    return worst, checked, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="cellline",
                        choices=["cellline", "patient", "train", "all"])
    parser.add_argument("--samples", type=int, default=3,
                        help="how many (model, seed) pairs to re-run per stage")
    parser.add_argument("--full", action="store_true",
                        help="every model and seed, not a sample")
    parser.add_argument("--keep", action="store_true", help="keep the scratch tree")
    args = parser.parse_args()

    keys = [k for k in MODELS]
    if args.full:
        samples = [(k, str(s)) for k in keys for s in SEEDS]
    else:
        # spread the sample over different models and seeds
        samples = [(keys[i % len(keys)], str(SEEDS[i % len(SEEDS)]))
                   for i in range(args.samples)]

    stages = ["cellline", "patient", "train"] if args.stage == "all" else [args.stage]
    scratch = tempfile.mkdtemp(prefix="rerun_", dir=str(REPO))
    print(f"re-running {len(samples)} condition(s) per stage into {scratch}")

    results, all_failures = {}, []
    try:
        for stage in stages:
            if stage == "cellline":
                # evaluation reads checkpoints from --runs-root, so point it at
                # a tree whose model_save/ mirrors the stored one
                for model_key, seed in samples:
                    source = RUNS / model_key / f"seed_{seed}" / "model_save"
                    target = Path(scratch) / model_key / f"seed_{seed}" / "model_save"
                    if source.is_dir() and not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.symlink(source, target)
                worst, checked, failures = check_cellline(samples, scratch)
            elif stage == "patient":
                worst, checked, failures = check_patient(samples, scratch)
            else:
                worst, checked, failures = check_train(samples, scratch)
            results[stage] = (worst, checked)
            all_failures.extend(failures)
    finally:
        if not args.keep:
            shutil.rmtree(scratch, ignore_errors=True)

    print("\n" + "=" * 62)
    for stage, (worst, checked) in results.items():
        verdict = "PASS" if worst <= TOLERANCE else "FAIL"
        print(f"  {stage:<10} {checked:>6} values compared, max diff {worst:.3g}  {verdict}")
    if all_failures:
        print(f"\n  {len(all_failures)} problem(s):")
        for failure in all_failures[:10]:
            print(f"    - {failure}")
    ok = all(w <= TOLERANCE for w, _ in results.values()) and not all_failures
    print("=" * 62)
    print("  RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
