#!/usr/bin/env python3
"""Compare imbalance strategies under TRANSACT and VAEN (manuscript 3.3, Fig 4/5).

NEW CODE (not part of CODE-AE).

TRANSACT's archived baseline ran at `--similarity-threshold 0.6` where the
strategies used 0.5; `--baseline` picks which anchors the table.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from shortcut_mitigation import archive  # noqa: E402

# Directory name -> label from Table 2 of the manuscript. The archive and this
# repository name their runs differently, so each method carries both maps.
ARCHIVE_ROOTS = {
    "transact": lambda: archive.require("TRANSACT_ARCHIVE"),
    "vaen": lambda: archive.require("VAEN_ARCHIVE"),
}
ARCHIVE_RUNS = {
    "transact": {
        "": "Original",
        "_exclude": "Exclude Blood",
        "_oversample_r50": "Blood 50%",
        "_oversample_weight_r30": "Blood 30% Dup + CW",
        "_oversample_weight_r40": "Blood 40% Dup + CW",
        "_weight": "Blood Class Weight Only",
    },
    "vaen": {
        "": "Original",
        "_exclude": "Exclude Blood",
        "_oversample_r50": "Blood 50%",
        "_combined_r30": "Blood 30% Dup + CW",
        "_combined_r40": "Blood 40% Dup + CW",
        "_weight": "Blood Class Weight Only",
    },
}
ARCHIVE_PREFIX = {
    "transact": "transact_output_tuned_c100_n1000",
    "vaen": "vaen_output_epochs200",
}
RERUN_RUNS = {
    "transact": {
        "baseline_thr06": "Original (thr 0.6)",
        "baseline_thr05": "Original (thr 0.5)",
        "exclude": "Exclude Blood",
        "oversample_r50": "Blood 50%",
        "oswt_r30": "Blood 30% Dup + CW",
        "oswt_r40": "Blood 40% Dup + CW",
        "weight": "Blood Class Weight Only",
    },
    "vaen": {
        "baseline": "Original",
        "exclude": "Exclude Blood",
        "oversample_r50": "Blood 50%",
        "combined_r30": "Blood 30% Dup + CW",
        "combined_r40": "Blood 40% Dup + CW",
        "weight": "Blood Class Weight Only",
    },
}
# SMOTE variants exist in both implementations but the manuscript does not use
# them, so they are left out here for the same reason the CODE-AE exploratory
# runs are.


def runs_root(given=None):
    """Where the re-runs live: --runs-root, then EXTERNAL_RUNS_ROOT, then the
    default `external_runs/`.

    `scripts/run_external_replicates.sh` puts each replicate in its own
    subdirectory, so after a replicate sweep the arms are in
    `external_runs/rep1/transact_weight`, not `external_runs/transact_weight`.
    Point this at one replicate to compare within it; `aggregate_replicates.py`
    is what reads all five at once.
    """
    root = given or os.environ.get("EXTERNAL_RUNS_ROOT") or REPO / "external_runs"
    return Path(root)


def find_results(directory):
    """`all_eval_results.csv` under `directory`, at either nesting depth.

    A re-run directory holds the output folder the script creates for itself
    (external_runs/transact_weight/transact_output_.../all_eval_results.csv),
    whereas an archived run is that folder.
    """
    direct = directory / "all_eval_results.csv"
    if direct.exists():
        return direct
    nested = sorted(directory.glob("*/all_eval_results.csv"))
    return nested[0] if nested else None


def load_runs(method, use_archive, root=None):
    """{label: DataFrame indexed by (drug, cohort)} for one method."""
    if use_archive:
        root, prefix = ARCHIVE_ROOTS[method](), ARCHIVE_PREFIX[method]
        entries = [(root / f"{prefix}{suffix}", label)
                   for suffix, label in ARCHIVE_RUNS[method].items()]
    else:
        base = runs_root(root)
        entries = [(base / f"{method}_{name}", label)
                   for name, label in RERUN_RUNS[method].items()]

    runs = {}
    for directory, label in entries:
        path = find_results(directory) if directory.is_dir() else None
        if path is None:
            print(f"  missing: {directory}")
            continue
        df = pd.read_csv(path)
        runs[label] = df.set_index(["drug", "cohort"])["auc_roc"]
    return runs


def verify_against_archive(method, root=None):
    """Re-run vs archive, strategy by strategy.

    Reproduction here is not all-or-nothing. TRANSACT picks its kernel
    bandwidth by grid search, and when the top two candidates are close the
    ranking can flip on floating-point differences between environments,
    which changes the consensus feature count and everything downstream.
    So the table reports the chosen gamma and feature count next to the AUROC,
    because a gamma that matches is what makes an AUROC comparison meaningful.
    """
    archive = load_runs(method, use_archive=True)
    rerun = load_runs(method, use_archive=False, root=root)

    rows = []
    for label, new in rerun.items():
        # The TRANSACT re-run splits Original into two thresholds; both are
        # compared against the single archived baseline.
        key = "Original" if label.startswith("Original") else label
        if key not in archive:
            continue
        old = archive[key]
        shared = old.index.intersection(new.index)
        row = {"strategy": label, "n": len(shared),
               "archive_auroc": old.loc[shared].mean(),
               "rerun_auroc": new.loc[shared].mean()}
        row["difference"] = row["rerun_auroc"] - row["archive_auroc"]
        row["max_abs_pair"] = (new.loc[shared] - old.loc[shared]).abs().max()
        rows.append(row)
    return pd.DataFrame(rows)


def run_settings(method, root=None):
    """gamma and consensus-feature count per run, archive beside re-run."""
    out = []
    for source, use_archive in (("archive", True), ("rerun", False)):
        if use_archive:
            root, prefix = ARCHIVE_ROOTS[method](), ARCHIVE_PREFIX[method]
            entries = [(root / f"{prefix}{suffix}", label)
                       for suffix, label in ARCHIVE_RUNS[method].items()]
        else:
            entries = [(runs_root(root) / f"{method}_{name}", label)
                       for name, label in RERUN_RUNS[method].items()]
        for directory, label in entries:
            found = sorted(directory.glob("**/run_config.csv")) if directory.is_dir() else []
            if not found:
                continue
            config = pd.read_csv(found[0]).iloc[0]
            out.append({"source": source, "strategy": label,
                        "sim_thr": config.get("similarity_threshold"),
                        "gamma": config.get("gamma_used"),
                        "n_features": config.get("n_consensus_features")})
    return pd.DataFrame(out)


def compare(runs, baseline_label):
    """One row per strategy: mean AUROC and the paired shift from the baseline."""
    baseline = runs[baseline_label]
    rows = []
    for label, series in runs.items():
        shared = baseline.index.intersection(series.index)
        paired_old, paired_new = baseline.loc[shared], series.loc[shared]
        difference = (paired_new - paired_old)
        row = {"strategy": label, "n": len(shared),
               "mean_auroc": series.mean(),
               "delta_vs_baseline": difference.mean(),
               "improved_pct": 100.0 * (difference > 0).mean()}
        if label != baseline_label and difference.abs().sum() > 0:
            row["wilcoxon_p"] = wilcoxon(paired_old, paired_new).pvalue
        rows.append(row)
    return pd.DataFrame(rows)


def plot(table, method, baseline_label, output_dir):
    """Fig 4 / Fig 5: mean AUROC per strategy, baseline marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = table.sort_values("mean_auroc")
    colors = ["#4C79B0" if s == baseline_label else
              ("#2E8B57" if d > 0 else "#C0392B")
              for s, d in zip(table["strategy"], table["delta_vs_baseline"])]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(range(len(table)), table["mean_auroc"], color=colors)
    ax.axvline(table.loc[table.strategy == baseline_label, "mean_auroc"].iloc[0],
               color="black", linestyle="--", linewidth=0.9, label="baseline")
    ax.axvline(0.5, color="grey", linestyle=":", linewidth=0.8)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table["strategy"])
    ax.set_xlabel("Mean AUROC over (drug, cohort) pairs")
    ax.set_xlim(0.4, max(0.65, table["mean_auroc"].max() + 0.03))
    ax.set_title(f"{method.upper()}: training-set composition strategies")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = output_dir / f"{method}_strategies.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=["transact", "vaen"], required=True)
    parser.add_argument("--archive", action="store_true",
                        help="read the original working directories instead of "
                             "this repository's re-runs")
    parser.add_argument("--baseline", default=None,
                        help="label to anchor the comparison (default: the "
                             "Original run; for a TRANSACT re-run, the 0.5 "
                             "baseline, which shares its threshold with the "
                             "strategies)")
    parser.add_argument("--runs-root", default=None,
                        help="directory holding the re-run arms (default: "
                             "$EXTERNAL_RUNS_ROOT, else external_runs/). After "
                             "a replicate sweep the arms are one level down, "
                             "so pass e.g. external_runs/rep1")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="compare this repository's re-runs against the "
                             "archived ones instead of comparing strategies")
    args = parser.parse_args()

    if args.verify:
        settings = run_settings(args.method, args.runs_root)
        if not settings.empty:
            print(f"\nrun settings ({args.method})\n")
            print(settings.to_string(index=False,
                                     float_format=lambda v: f"{v:.3g}"))
        table = verify_against_archive(args.method, args.runs_root)
        print(f"\nre-run vs archive ({args.method})\n")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}")
              if not table.empty else "  nothing to compare yet")
        return

    runs = load_runs(args.method, args.archive, args.runs_root)
    if not runs:
        base = runs_root(args.runs_root)
        reps = sorted(base.glob("rep*")) if base.is_dir() else []
        raise SystemExit(
            f"no results found under {base}" +
            (f"\nthe arms are one level down, in {', '.join(p.name for p in reps)}"
             f"; pass --runs-root {base}/{reps[0].name} for a single replicate, "
             f"or use analysis/aggregate_replicates.py for all of them"
             if reps and not args.archive else ""))

    baseline = args.baseline
    if baseline is None:
        for candidate in ("Original (thr 0.5)", "Original"):
            if candidate in runs:
                baseline = candidate
                break
    if baseline not in runs:
        raise SystemExit(f"baseline {baseline!r} not among {sorted(runs)}")

    table = compare(runs, baseline)
    source = "archive" if args.archive else "re-run"
    output_dir = Path(args.output_dir or
                      REPO / "analysis_output" / f"external_{args.method}_{source}")
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "strategy_summary.csv", index=False)

    print(f"\n{args.method.upper()} ({source}), baseline = {baseline}\n")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if not args.no_plots:
        plot(table, args.method, baseline, output_dir)
    print(f"\nwritten to {output_dir}/")


if __name__ == "__main__":
    main()
