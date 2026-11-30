#!/usr/bin/env python3
"""Figure 4 (TRANSACT): five independent replicates of each arm.

NEW CODE (not part of CODE-AE).
"""
import argparse
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
# embed the text as TrueType rather than Type 3, which many journals reject
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["Original", "Exclude Blood", "Blood 50% Dup",
         "Blood 30% Dup + CW", "Blood 40% Dup + CW", "Blood CW Only"]
SHORT = {"Original": "Original", "Exclude Blood": "Exclude\nBlood",
         "Blood 50% Dup": "Blood 50%\nDup",
         "Blood 30% Dup + CW": "Blood 30%\nDup + CW",
         "Blood 40% Dup + CW": "Blood 40%\nDup + CW",
         "Blood CW Only": "Blood Class\nWeight Only"}
TITLE = {"transact": "Mean AUROC Across All Cohorts (TRANSACT)",
         "vaen": "Mean AUROC Across All Cohorts (VAEN)"}


def stem_of(out):
    """`out` without its image extension.

    The figure is written as both PNG and PDF and the numbers beside it as CSV,
    so a path given without an extension would otherwise have all three land on
    the same filename.
    """
    for ext in (".png", ".pdf"):
        if out.lower().endswith(ext):
            return out[: -len(ext)]
    return out


def draw(groups, present, title, out, n_pairs, no_title=False):
    """The shared box-and-points layout, so Figures 4 and 5 can be read together."""
    stem = stem_of(out)
    baseline = (np.mean(groups[present.index("Original")])
                if "Original" in present else None)
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    positions = np.arange(len(present))
    # The baseline is the reference the strategies are read against, so it is
    # the one arm given a different colour.
    colours = ["#b0b7c3" if n == "Original" else "#4878a8" for n in present]

    box = ax.boxplot(groups, positions=positions, widths=0.56,
                     patch_artist=True, showfliers=False,
                     medianprops=dict(color="#1b2838", lw=1.4),
                     whiskerprops=dict(color="#55606e", lw=.9),
                     capprops=dict(color="#55606e", lw=.9))
    for patch, colour in zip(box["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(.45)
        patch.set_edgecolor("#55606e")
        patch.set_linewidth(.9)

    rng = np.random.RandomState(0)
    for i, (values, colour) in enumerate(zip(groups, colours)):
        jitter = rng.uniform(-.13, .13, len(values))
        ax.scatter(positions[i] + jitter, values, s=26, zorder=3,
                   color=colour, edgecolor="white", linewidth=.6)

    ax.set_xlim(-.68, len(present) - .32)
    if baseline is not None:
        ax.axhline(baseline, color="#b0b7c3", ls="--", lw=1.0, zorder=0)
        ax.text(len(present) - .38, baseline, "baseline mean", fontsize=8,
                color="#7b838f", va="bottom", ha="right")

    ax.set_xticks(positions)
    ax.set_xticklabels([SHORT[n] for n in present], fontsize=9)
    ax.set_ylabel("Mean AUROC", fontsize=11)
    if not no_title:
        ax.set_title(title, fontsize=12.5, pad=14)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e3e6ea", lw=.7)
    ax.set_axisbelow(True)
    low = min(v.min() for v in groups)
    high = max(v.max() for v in groups)
    pad = (high - low) * .10
    ax.set_ylim(low - pad, high + pad)

    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    print(f"\nwrote {stem}.png and {stem}.pdf")

    print(f"\n{title}, n={len(groups[0])} runs, {n_pairs} pairs")
    print("  arm                   median    mean      sd      min      max")
    for name, values in zip(present, groups):
        print(f"  {name:<22}{np.median(values):.4f}  {values.mean():.4f}  "
              f"{values.std(ddof=1):.4f}  {values.min():.4f}  {values.max():.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["transact", "vaen"], default="transact")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pairs", choices=["evaluated", "method"], default="evaluated",
                    help="which (drug, cohort) pairs to average over")
    ap.add_argument("--no-title", action="store_true",
                    help="leave the title to the caption")
    args = ap.parse_args()

    csv_path = (stem_of(args.out) if args.out
                else f"fig_{args.method}_replicates") + ".csv"
    subprocess.run([sys.executable, os.path.join(HERE, "aggregate_replicates.py"),
                    "--method", args.method, "--out", csv_path,
                    "--pairs", args.pairs], check=True)
    table = pd.read_csv(csv_path)
    n_pairs = int(table.n_pairs.iloc[0])

    groups, present = [], []
    for name in ORDER:
        values = table.loc[table.condition == name, "mean_auroc"].values
        if len(values):
            groups.append(values)
            present.append(name)
    if not groups:
        raise SystemExit(f"nothing in {csv_path}")

    draw(groups, present, TITLE[args.method],
         args.out or f"fig_{args.method}_replicates.png", n_pairs, args.no_title)


if __name__ == "__main__":
    main()
