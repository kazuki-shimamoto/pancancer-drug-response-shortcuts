#!/usr/bin/env python3
"""Figure 2: predicted score distribution across cancer types.

DERIVED FROM the study's `my_plot_predicted_score_distribution.py`.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from results_io import default_results_root, run_directories, scores_dir

from shortcut_mitigation.model_registry import BASELINE_KEY, DRUG_FULL_NAMES, get

HEMATOLOGIC = {"Leukemia", "Lymphoma", "Myeloma"}
TRUE_LABEL_PALETTE = {"1": "#C0392B", "0": "#2C3E90"}
DRUGS = ["fu", "cis", "gem", "sor", "tem", "tfu", "tgem"]


def load_predictions(prediction_dir, classifier):
    """Pool every cancer type's per-sample predictions for one classifier."""
    frames = []
    for path in sorted(Path(prediction_dir).glob(f"prediction_results_*_{classifier}.csv")):
        stem = path.stem[len("prediction_results_"):]
        cancer_type = stem[: -(len(str(classifier)) + 1)]
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            continue
        if "Predicted_Score" not in df.columns:
            continue
        df["Tissue"] = df.get("Tissue", cancer_type)
        frames.append(df[["Tissue", "True_Label", "Predicted_Score"]])
    return pd.concat(frames, ignore_index=True) if frames else None


def load_auroc(prediction_dir, drug, classifier):
    """Per-cancer-type AUROC, for the annotations above each violin."""
    path = Path(prediction_dir) / f"auc_summary_all_cancers_{drug}.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[df["Classifier"] == classifier]
    return {row["Cancer_Type"]: row["AUC"]
            for _, row in df.iterrows() if pd.notna(row["AUC"])}


def plot(predictions, auroc_map, drug, classifier, model, output_path):
    # seaborn is imported here rather than at module scope: the `codeae` training
    # image does not ship it, and everything except plotting works without it.
    try:
        import seaborn as sns
    except ImportError:
        raise SystemExit(
            "This script needs seaborn, which the `codeae` training image does not "
            "include.\nRun it on the host (pip install seaborn), or install seaborn "
            "into the container.")

    predictions = predictions.copy()
    predictions["True_Label"] = predictions["True_Label"].astype(int).astype(str)

    order = predictions.groupby("Tissue")["Predicted_Score"].median().sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(18, 9))
    sns.violinplot(x="Tissue", y="Predicted_Score", data=predictions, order=order,
                   color="lightgray", inner=None, cut=0, linewidth=0, ax=ax)
    # hue_order is pinned: without it seaborn orders hue by first appearance in
    # the data, which silently swaps the legend against the palette.
    sns.stripplot(x="Tissue", y="Predicted_Score", data=predictions, order=order,
                  hue="True_Label", hue_order=["0", "1"], palette=TRUE_LABEL_PALETTE,
                  ax=ax, size=4, jitter=0.2, dodge=False, linewidth=0.5, alpha=0.8)

    top = predictions["Predicted_Score"].max()
    bottom = predictions["Predicted_Score"].min()
    span = max(top - bottom, 1e-6)

    for i, tissue in enumerate(order):
        auc = auroc_map.get(tissue)
        if auc is not None:
            ax.text(i, top + 0.06 * span, f"AUC\n{auc:.3f}", ha="center", va="bottom",
                    fontsize=8, color="#26408B")

    # Shade the hematological block so the grouping is visible without a legend.
    hematologic_positions = [i for i, t in enumerate(order) if t in HEMATOLOGIC]
    if hematologic_positions:
        ax.axvspan(min(hematologic_positions) - 0.5, max(hematologic_positions) + 0.5,
                   color="#C0392B", alpha=0.06, zorder=0)
        ax.text((min(hematologic_positions) + max(hematologic_positions)) / 2,
                bottom - 0.10 * span, "Hematological", ha="center",
                fontsize=11, color="#C0392B")
        if min(hematologic_positions) > 0:
            ax.text((min(hematologic_positions) - 1) / 2, bottom - 0.10 * span,
                    "Solid", ha="center", fontsize=11, color="#2E7D32")

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([t.replace("_", " ") for t in order], rotation=45, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("Predicted score (0-1, higher = predicted responder)")
    ax.set_ylim(bottom - 0.18 * span, top + 0.16 * span)
    ax.grid(axis="y", linestyle=":", alpha=0.7)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        readable = {"0": "No response (0: Resistant)", "1": "Response (1: Sensitive)"}
        ax.legend(handles=handles[:2], labels=[readable[l] for l in labels[:2]],
                  title="True label", loc="lower left", bbox_to_anchor=(0.0, 1.005),
                  ncol=2, framealpha=0.9)

    ax.set_title(f"Predicted score distribution across cancer types\n"
                 f"{model.display_name} | {DRUG_FULL_NAMES.get(drug, drug)}, "
                 f"classifier {classifier} (sorted by median score)", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=BASELINE_KEY)
    parser.add_argument("--drug", default="fu", help="drug id or 'all'")
    parser.add_argument("--classifier", default="4", help="0-4 or 'all'")
    parser.add_argument("--seed-index", type=int, default=0,
                        help="which of the five runs to plot (0-4)")
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--output-dir", default="analysis_output/score_distribution")
    args = parser.parse_args()

    model = get(args.model)
    results_root = Path(args.results_root or default_results_root())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dir = run_directories(model.key, results_root)[args.seed_index]
    drugs = DRUGS if args.drug == "all" else [args.drug]
    classifiers = range(5) if args.classifier == "all" else [int(args.classifier)]

    print(f"run: {run_dir}")
    for drug in drugs:
        prediction_dir = scores_dir(run_dir) / f"prediction_results_{drug}"
        if not prediction_dir.is_dir():
            print(f"  {drug}: no predictions at {prediction_dir}; skipping")
            continue
        auroc_all = {c: load_auroc(prediction_dir, drug, c) for c in classifiers}
        for classifier in classifiers:
            predictions = load_predictions(prediction_dir, classifier)
            if predictions is None or predictions.empty:
                print(f"  {drug} clf{classifier}: no data; skipping")
                continue
            out = output_dir / f"score_distribution_{model.key}_{drug}_clf{classifier}.png"
            plot(predictions, auroc_all[classifier], drug, classifier, model, out)


if __name__ == "__main__":
    main()
