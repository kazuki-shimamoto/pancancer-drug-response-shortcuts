#!/usr/bin/env python3
"""Collect the independent replicates of the TRANSACT and VAEN comparisons.

NEW CODE (not part of CODE-AE).

`REPLICATE_SERIES` overrides the run roots, colon-separated, replicate 1 first.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "external_methods"))
from evaluation_set import EVALUATED_PAIRS  # noqa: E402

_configured = os.environ.get("REPLICATE_SERIES", "").strip()
SERIES = ([p for p in _configured.split(os.pathsep) if p] if _configured
          else [os.path.join(REPO, "external_runs", f"rep{i}") for i in range(1, 6)])

# condition directory suffix -> the manuscript's name for it
CONDITIONS = {
    "transact": [
        ("baseline_thr05", "Original"),
        ("exclude", "Exclude Blood"),
        ("oversample_r50", "Blood 50% Dup"),
        ("oswt_r30", "Blood 30% Dup + CW"),
        ("oswt_r40", "Blood 40% Dup + CW"),
        ("weight", "Blood CW Only"),
    ],
    "vaen": [
        ("baseline", "Original"),
        ("exclude", "Exclude Blood"),
        ("oversample_r50", "Blood 50% Dup"),
        ("combined_r30", "Blood 30% Dup + CW"),
        ("combined_r40", "Blood 40% Dup + CW"),
        ("weight", "Blood CW Only"),
    ],
}


def read_aurocs(condition_dir):
    """(drug, cohort) -> AUROC, or None if the condition has not finished."""
    hits = []
    for root, _, files in os.walk(condition_dir):
        if "all_eval_results.csv" in files:
            hits.append(os.path.join(root, "all_eval_results.csv"))
    if len(hits) != 1:
        return None
    out = {}
    with open(hits[0]) as fh:
        for row in csv.DictReader(fh):
            auc = row.get("auc_roc")
            if auc in (None, "", "nan"):
                continue
            out[(row["drug"], row["cohort"])] = float(auc)
    return out or None


def collect(method):
    """{condition label: {replicate index: {(drug, cohort): auroc}}}"""
    table = defaultdict(dict)
    for i, root in enumerate(SERIES, start=1):
        for suffix, label in CONDITIONS[method]:
            got = read_aurocs(os.path.join(root, f"{method}_{suffix}"))
            if got is not None:
                table[label][i] = got
    return table


def common_pairs(table, restrict_to_evaluated=True):
    """The pairs every condition of every replicate scored.

    Runs made before external_methods/evaluation_set.py was applied scored more
    pairs than the study reports, so the intersection is taken with that set as
    well unless asked otherwise.
    """
    sets = [set(d) for reps in table.values() for d in reps.values()]
    if not sets:
        return []
    pairs = set.intersection(*sets)
    if restrict_to_evaluated:
        pairs &= EVALUATED_PAIRS
    return sorted(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["transact", "vaen"], required=True)
    ap.add_argument("--out", help="write the per-replicate means here as CSV")
    ap.add_argument("--pairs", choices=["evaluated", "method"], default="evaluated",
                    help="'evaluated' intersects with evaluation_set.py, the "
                         "eight pairs the study reports; 'method' takes "
                         "whatever the runs have in common")
    args = ap.parse_args()

    table = collect(args.method)
    if not table:
        raise SystemExit(f"no finished {args.method} conditions under:\n  "
                         + "\n  ".join(SERIES))
    pairs = common_pairs(table, args.pairs == "evaluated")
    labels = [lab for _, lab in CONDITIONS[args.method] if lab in table]
    reps = sorted({i for reps in table.values() for i in reps})

    print(f"{args.method}: {len(pairs)} common (drug, cohort) pairs, "
          f"replicates {reps}")
    missing = [(lab, i) for lab in labels for i in reps if i not in table[lab]]
    if missing:
        print("  still running: " + ", ".join(f"{lab} rep{i}" for lab, i in missing))

    rows = []
    width = max(len(l) for l in labels)
    print()
    print("  " + " " * width + "  " + "".join(f"  rep{i} " for i in reps)
          + "   mean    sd    n")
    for lab in labels:
        means = {i: sum(table[lab][i][p] for p in pairs) / len(pairs)
                 for i in reps if i in table[lab]}
        vals = list(means.values())
        n = len(vals)
        mean = sum(vals) / n
        sd = (sum((v - mean) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else float("nan")
        cells = "".join(f" {means[i]:.4f}" if i in means else "      -" for i in reps)
        print(f"  {lab:<{width}}  {cells}  {mean:.4f} {sd:.4f} {n:>4}")
        for i, v in means.items():
            rows.append({"method": args.method, "condition": lab,
                         "replicate": i, "mean_auroc": f"{v:.6f}",
                         "n_pairs": len(pairs)})

    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, ["method", "condition", "replicate",
                                    "mean_auroc", "n_pairs"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
