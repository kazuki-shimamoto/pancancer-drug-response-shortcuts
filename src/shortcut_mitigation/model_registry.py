"""The eleven trained configurations, as one table.

NEW CODE (not part of CODE-AE).
"""

from dataclasses import dataclass
from typing import Optional

# The five random seeds used for every model. Note the fifth is 2020, CODE-AE's
# own default, not 5 -- the manuscript reports "5 random seeds" without listing
# them, and this is what was actually run.
SEEDS = (1, 2, 3, 4, 2020)

# Drug identifiers the pipeline can run.
#
# fu/cis/gem/sor/tem are the five chemotherapeutics of the manuscript
# (section 2.1) and the only ones this study evaluates.
#
# tfu/tgem are upstream CODE-AE's own TCGA cohorts for 5-FU and gemcitabine,
# read from `{fu,gem}_{non,res}_gex.csv`. Those files label patients by
# diagnosis rather than by the days-to-new-tumor-event threshold used elsewhere
# (their sample ids are cancer-type based: `stad_1`, `lusc_1`). CODE-AE reports
# them; this study does not, so they are excluded from the sweep and from every
# table and figure. Support is kept so the upstream protocol stays runnable.
DRUGS = ("fu", "cis", "gem", "sor", "tem", "tfu", "tgem")

# The subset this study actually evaluates.
MANUSCRIPT_DRUGS = ("fu", "cis", "gem", "sor", "tem")

DRUG_FULL_NAMES = {
    "fu": "5-Fluorouracil",
    "cis": "Cisplatin",
    "gem": "Gemcitabine",
    "sor": "Sorafenib",
    "tem": "Temozolomide",
    "tfu": "5-Fluorouracil (TCGA)",
    "tgem": "Gemcitabine (TCGA)",
}


@dataclass(frozen=True)
class ModelConfig:
    """One row of Table 2 of the manuscript."""

    key: str                       # short cli name, e.g. "blood_dup30_cw"
    display_name: str              # name as printed in the manuscript
    legacy_folder: str             # archived run's directory name, e.g. 'j' -> j1..j5

    exclude_hematologic: bool = False
    # Oversampling: None disables it entirely.
    oversample_scope: Optional[str] = None      # "hematologic" | "per_cancer_type"
    target_minority_ratio: Optional[float] = None
    imbalance_threshold: Optional[float] = None
    min_samples: Optional[int] = None
    # Class weighting: None disables it entirely.
    weight_scope: Optional[str] = None          # "hematologic" | "per_cancer_type"

    # Feature matrix to train on, as a path relative to the repository root.
    # None means the shared matrix that `paths.py` resolves for every other
    # model. Only Exclude Blood sets this: it is the one model that *removes*
    # samples, so the per-gene statistics baked into the shared matrix no
    # longer describe what it sees (the remaining cell lines sit up to 0.40 off
    # centre with sd 0.93). Its matrix is rebuilt by
    # scripts/prepare_exclude_blood_features.py, which drops the hematological
    # samples and re-standardises per domain. The duplication models only add
    # rows at load time and the class-weight models change no rows at all, so
    # the question does not arise for them.
    #
    # Consequence worth stating plainly: Exclude Blood therefore lives in a
    # different feature space from the other ten models, so its row of Table 6
    # is not strictly on the same footing as theirs.
    feature_root: Optional[str] = None

    notes: str = ""

    @property
    def uses_sample_weights(self):
        return self.weight_scope is not None


MODELS = {m.key: m for m in [
    ModelConfig(
        key="original",
        display_name="Original CODE-AE",
        legacy_folder="b",
        notes="Unmodified CODE-AE training protocol; the baseline every "
              "comparison is made against.",
    ),
    ModelConfig(
        key="exclude_blood",
        display_name="Exclude Blood",
        legacy_folder="a",
        exclude_hematologic=True,
        feature_root="data/exclude_blood",
        notes="Approach 1. Removes 205/1305 hematological cell lines and "
              "220/9808 hematological patient samples, then re-standardises "
              "per domain. The published run removed 229 patients instead, "
              "because it matched on the TCGA barcode's tissue-source-site "
              "field; that filter also dropped 15 cutaneous melanomas and "
              "missed 6 lymphomas. The difference is not significant "
              "(p=0.253).",
    ),
    ModelConfig(
        key="blood_dup50",
        display_name="Blood 50%",
        legacy_folder="c",
        oversample_scope="hematologic",
        target_minority_ratio=0.50,
        notes="Fully equalises responders and non-responders within the "
              "hematological pool.",
    ),
    ModelConfig(
        key="blood_dup40",
        display_name="Blood 40% Duplication",
        legacy_folder="l",
        oversample_scope="hematologic",
        target_minority_ratio=0.40,
    ),
    ModelConfig(
        key="blood_dup30",
        display_name="Blood 30% Duplication",
        legacy_folder="n",
        oversample_scope="hematologic",
        target_minority_ratio=0.30,
    ),
    ModelConfig(
        key="blood_dup40_cw",
        display_name="Blood 40% Duplication + Class Weight",
        legacy_folder="k",
        oversample_scope="hematologic",
        target_minority_ratio=0.40,
        imbalance_threshold=0.20,
        weight_scope="hematologic",
    ),
    ModelConfig(
        key="blood_dup30_cw",
        display_name="Blood 30% Duplication + Class Weight",
        legacy_folder="j",
        oversample_scope="hematologic",
        target_minority_ratio=0.30,
        imbalance_threshold=0.20,
        weight_scope="hematologic",
        notes="One of the two best-performing models: significantly improved "
              "5/11 patient datasets with no significant degradation.",
    ),
    ModelConfig(
        key="blood_cw_only",
        display_name="Blood Class Weight Only",
        legacy_folder="m",
        weight_scope="hematologic",
        notes="One of the two best-performing models. Leaves the training data "
              "untouched and only reweights the loss.",
    ),
    ModelConfig(
        key="all_dup50",
        display_name="All 50% Duplication",
        legacy_folder="d",
        oversample_scope="per_cancer_type",
        target_minority_ratio=0.50,
        notes="Equalises every cancer type independently, with no threshold "
              "gating.",
    ),
    ModelConfig(
        key="all_dup30",
        display_name="All 30% Duplication",
        legacy_folder="o",
        oversample_scope="per_cancer_type",
        target_minority_ratio=0.30,
        imbalance_threshold=0.20,
        min_samples=10,
    ),
    ModelConfig(
        key="all_dup30_cw",
        display_name="All 30% Duplication + Class Weight",
        legacy_folder="p",
        oversample_scope="per_cancer_type",
        target_minority_ratio=0.30,
        imbalance_threshold=0.20,
        min_samples=10,
        weight_scope="per_cancer_type",
    ),
]}

BASELINE_KEY = "original"


def get(key):
    """Look a model up by its key."""
    if key in MODELS:
        return MODELS[key]
    raise KeyError(f"unknown model {key!r}; choose from {sorted(MODELS)}")
