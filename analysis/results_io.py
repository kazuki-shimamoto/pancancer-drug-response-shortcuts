"""Locating and loading the per-run result files produced by training.

NEW CODE (not part of CODE-AE).

The original analysis scripts hard-coded `<archive>/<letter><seed>/...`.
This module centralises that layout so a results tree can live anywhere, and so
the letter-to-model mapping is resolved through `model_registry` rather than
being spelled out in 55 files.

Expected layout of a results root (this is what the original tree looked like)::

    <results_root>/<letter><seed>/data/my_dat/
        prediction_results_<drug>/auc_summary_all_cancers_<drug>.csv   # cell lines
        ctr_db/<cohort>/auroc_summary.csv                              # patients

This repository writes the same two files under `<run>/scores/` instead; see
`scores_dir`.
"""

import os
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from shortcut_mitigation.model_registry import SEEDS, get  # noqa: E402

# Drugs evaluated on cell lines (the five chemotherapeutics of section 2.1).
CELLLINE_DRUGS = ["fu", "cis", "gem", "sor", "tem"]

# The 11 external patient cohorts of Table 6, with the cancer/drug each covers.
PATIENT_COHORTS = {
    "CTR_Microarray_48-I": "Breast_5-FU",
    "CTR_Microarray_89-I": "Breast_5-FU",
    "CTR_Microarray_91-I": "Colorectal_5-FU",
    "CTR_Microarray_119-I": "Liver_Sorafenib",
    "CTR_Microarray_150-I": "Breast_5-FU",
    "CTR_Microarray_163-I": "Esophageal_5-FU",
    "CTR_Microarray_208-I": "Lung_Cisplatin",
    "CTR_Microarray_230-II": "Stomach_5-FU",
    "CTR_RNAseq_38-I": "Lung_Temozolomide",
    "CTR_RNAseq_202-I": "Pancreatic_Gemcitabine",
    "CTR_RNAseq_213-I": "Bladder_Gemcitabine",
}


def default_results_root():
    """`CODEAE_RESULTS_ROOT`, else `configs/results_root.txt`, else the repo."""
    env = os.environ.get("CODEAE_RESULTS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    repo = Path(__file__).resolve().parents[1]
    pointer = repo / "configs" / "results_root.txt"
    if pointer.exists():
        for line in pointer.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                return Path(line).expanduser().resolve()
    return repo / "runs"


def run_directories(model_key_or_folder, results_root=None):
    """The five per-seed directories for one model, in seed order.

    Two layouts are supported, because results predate the refactoring:

      new     <root>/<model_key>/seed_<seed>/      written by train_model.py
      legacy  <root>/<letter><1..5>/              the original working tree

    The new layout wins when present, so a freshly trained model and an archived
    one can both be analysed without moving files around.
    """
    results_root = Path(results_root or default_results_root())
    model = get(model_key_or_folder)

    new_layout = [results_root / model.key / f"seed_{seed}" for seed in SEEDS]
    if any(d.is_dir() for d in new_layout):
        return new_layout

    # The original tree numbered directories 1..5; seed 2020 was the fifth.
    return [results_root / f"{model.legacy_folder}{i}" for i in range(1, len(SEEDS) + 1)]


def scores_dir(run_dir):
    """Where a run keeps its scored output.

    Two layouts again, for the same reason as `run_directories`:

      new     <run>/scores/            written by score_celllines.py and
                                       evaluate_patients.py
      legacy  <run>/data/my_dat/       the original working tree, which put
                                       scored output under its data directory

    This is the only place the two names are reconciled; everything else asks
    for the directory rather than spelling it out.
    """
    run_dir = Path(run_dir)
    new = run_dir / "scores"
    return new if new.is_dir() else run_dir / "data" / "my_dat"


def load_cellline_auc(model_key_or_folder, drug, results_root=None):
    """Per-cancer-type AUROC for one model and drug, pooled over seeds.

    :returns: DataFrame with the columns of the original
        `auc_summary_all_cancers_<drug>.csv`, plus a `Run` column.
    """
    frames = []
    for run_dir in run_directories(model_key_or_folder, results_root):
        path = (scores_dir(run_dir) / f"prediction_results_{drug}"
                / f"auc_summary_all_cancers_{drug}.csv")
        if not path.exists():
            print(f"  warning: missing {path}")
            continue
        df = pd.read_csv(path)
        df["Run"] = run_dir.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def _canonical(name):
    """Fold Unicode look-alikes so cohort names compare equal.

    Some cohort directories were created with U+2160 ROMAN NUMERAL ONE (`Ⅰ`)
    instead of ASCII `I` -- `a1`, `a3` and `a5` all spell the colorectal cohort
    `CTR_Microarray_91-Ⅰ`. A plain string match silently skips those runs, which
    quietly drops 15 of the 25 AUROC values for that cohort. NFKC maps the roman
    numerals onto their ASCII letters, so both spellings resolve to one name.
    """
    return unicodedata.normalize("NFKC", str(name))


def find_cohort_dir(ctr_db_root, cohort):
    """Locate a cohort directory, tolerating Unicode variants of its name."""
    ctr_db_root = Path(ctr_db_root)
    exact = ctr_db_root / cohort
    if exact.is_dir():
        return exact
    if not ctr_db_root.is_dir():
        return None
    target = _canonical(cohort)
    for candidate in sorted(ctr_db_root.iterdir()):
        if candidate.is_dir() and _canonical(candidate.name) == target:
            return candidate
    return None


# How this repository scores patient cohorts. Cohorts are re-standardised onto
# the scale the encoder was trained on (log2 for RNA-seq, then per-gene
# z-scoring) before they reach the model; `evaluate_patients.py` names the
# result after that choice. The published pipeline's rescaling was close to a
# no-op, which left cohorts centred near +4 to +7 against training data centred
# on 0; its output survives only in the read-only archive, under the name below.
PATIENT_SUMMARY = "auroc_summary.csv"
ARCHIVE_PATIENT_SUMMARY = "auroc_summary.csv"

ARCHIVE_SUPPLEMENT = Path(__file__).resolve().parent.parent / "archive_supplement"


def _supplement_path(run_dir, cohort_dir, filename):
    """Where a summary missing from the archive may have been recomputed.

    One archived cohort lost its `auroc_summary.csv` but kept every
    `predicted_score.csv`, so scripts/regenerate_archive_auroc.py rebuilds it
    under `archive_supplement/`, mirroring the archive layout. The archive is
    read-only, hence the separate tree rather than an in-place repair.
    """
    candidate = (ARCHIVE_SUPPLEMENT / run_dir.name / "data" / "my_dat" /
                 "ctr_db" / cohort_dir.name / filename)
    return candidate if candidate.exists() else None


def load_patient_auroc(model_key_or_folder, cohort, results_root=None,
                       filename=PATIENT_SUMMARY):
    """AUROC of each of the 25 classifiers (5 seeds x 5 folds) for one cohort.

    This repository's own runs are scored one way only -- see PATIENT_SUMMARY.
    Pass `filename=ARCHIVE_PATIENT_SUMMARY` to read the archived runs instead,
    which hold the published pipeline's output under its original name.
    """
    values = []
    for run_dir in run_directories(model_key_or_folder, results_root):
        cohort_dir = find_cohort_dir(scores_dir(run_dir) / "ctr_db", cohort)
        if cohort_dir is None:
            print(f"  warning: no {cohort} under {run_dir}")
            continue
        path = cohort_dir / filename
        if not path.exists():
            path = _supplement_path(run_dir, cohort_dir, filename)
        if path is None or not path.exists():
            print(f"  warning: missing {filename} under {run_dir}")
            continue
        df = pd.read_csv(path, index_col=0)
        for i in range(5):
            row = f"Classifier_{i}"
            if row in df.index:
                values.append(float(df.loc[row, "AUROC"]))
    return values
