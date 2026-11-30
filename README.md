# Mitigating shortcut learning in pan-cancer drug response prediction

Code for the manuscript on training-set composition as a way to stop pan-cancer
drug response models from predicting cancer type instead of drug sensitivity.

A pan-cancer classifier trained on cell lines can reach a high pooled AUROC
while separating cancer types rather than responders from non-responders.
Hematological cell lines are both over-represented among sensitive samples and
transcriptionally distinct, so a model that learns "is this a hematological line?"
scores well on the pooled metric and transfers poorly to patients. This
repository implements ten ways of rebalancing the training set against that
shortcut, evaluates them on eleven external patient cohorts, and repeats the
comparison under two other domain-adaptation methods (TRANSACT, VAEN).

The cell-line numbers reported alongside are prediction scores on the cell lines
the models were **trained** on, broken down by cancer type. They are in-sample by
construction and are not a measure of performance: their purpose is to show how
the scores separate cancer types, which is the shortcut itself. Only the patient
cohorts are held out.

## What is here

| | |
| --- | --- |
| `src/codeae_upstream/` | CODE-AE, unmodified, with checksums |
| `src/shortcut_mitigation/` | training-set composition, class weighting, data loading |
| `scripts/` | training and scoring |
| `analysis/` | the manuscript's tables and figures |
| `analysis/vaen_representation/` | why VAEN predicts as it does: what its representation is made of, and how the other two compare |
| `external_methods/` | TRANSACT and VAEN — "external" meaning published elsewhere, not this study's; its own method is `src/shortcut_mitigation/` |
| `configs/` | data-root pointers (copy the `.example` files) and the scoring inputs CTR-DB does not supply |
| `docker/` | the training image |
| `tests/` | numerical checks, mostly against the study's original working tree, which is not distributed; `CODEAE_ARCHIVE` points at it |

`PROVENANCE.md` says which files are CODE-AE's, which are derived from it, and
which were written for this study.

## Requirements

Training runs in a CUDA container; analysis and plotting run on the host.

```bash
docker build -t codeae docker/     # Python 3.10, torch 2.3, CUDA 12.4
pip install -r requirements.txt           # host, for analysis
```

`scripts/run_in_container.sh` wraps `docker run` with the flags the image needs
(`--user`, `--ipc=host`, the ulimits) and passes the data root through, so the
training commands below are written as `scripts/run_in_container.sh python ...`.

A single GPU is enough. Training one (model, drug, seed) takes about forty
minutes on a Quadro GP100; the manuscript's 275 conditions are
11 methods * 5 drugs * 5 seeds.

## Data

No data is redistributed here. Four trees go under `data/`, as directories or
symlinks.

| Path | Contents | Source |
| --- | --- | --- |
| `data/codeae/` | CODE-AE's own tree: `preprocessed_dat/`, `raw_dat/`, `tcga/`. Nothing here writes into it | CODE-AE's deposit |
| `data/codeae_extra/` | what this study adds to that side: `ctr_db/` and `gene_expr_<drug>_each_cancer/` | CTR-DB; the second built by a script, below |
| `data/exclude_blood/` | feature matrix for the Exclude Blood model | built by a script, below |
| `data/external_methods/` | the tree TRANSACT and VAEN read: `unified_expr/`, `gdsc_union/`, `GEO_for_test/` | this study's deposit |

### Where to obtain it

`data/codeae/` is CODE-AE's own benchmark deposit:

> Zenodo, https://doi.org/10.5281/zenodo.4776448 (version 2.0)

`data/external_methods/` comes from this study's deposit, ComBat-corrected and
ready to run:

> Zenodo, https://doi.org/10.5281/zenodo.23099552

| | |
| --- | --- |
| `combined_expression_common_genes_with_geo.csv.gz` | 12,289 samples x 6,132 genes |
| `ccle_expression_common_genes_with_geo.csv.gz` | its 1,754 CCLE rows |
| `gdsc_union.tar.gz` | GDSC dose-response, pooled per drug |
| `cohorts.tar.gz` | the eight patient cohorts and their labels |

```bash
U=data/external_methods/unified_expr
mkdir -p $U
gunzip -c combined_expression_common_genes_with_geo.csv.gz > $U/combined_expression_common_genes_with_geo.csv
gunzip -c ccle_expression_common_genes_with_geo.csv.gz > $U/ccle_expression_common_genes_with_geo.csv
tar xzf gdsc_union.tar.gz -C data/external_methods
tar xzf cohorts.tar.gz    -C data/external_methods
```

The eleven patient cohorts come from CTR-DB (http://ctrdb.cloudna.cn/). The
cohort names used throughout this repository are CTR-DB's own dataset
identifiers, so each one is downloadable directly:

```bash
mkdir -p data/codeae_extra/ctr_db && cd data/codeae_extra/ctr_db
for c in CTR_Microarray_48-I CTR_Microarray_89-I CTR_Microarray_91-I \
         CTR_Microarray_119-I CTR_Microarray_150-I CTR_Microarray_163-I \
         CTR_Microarray_208-I CTR_Microarray_230-II \
         CTR_RNAseq_38-I CTR_RNAseq_202-I CTR_RNAseq_213-I; do
  # CTR-DB can serve these at a few KB/s and drop the connection part-way, so
  # resume rather than restart, and only unpack an archive that passes gzip -t.
  curl -C - --retry 10 --retry-delay 5 --retry-connrefused \
       -O "http://ctrdb.cloudna.cn/download/browse/$c/$c.tar.gz"
  if gzip -t "$c.tar.gz" 2>/dev/null; then
    # Each archive holds matrix_.csv and cli.inf_.csv with no enclosing
    # directory, so unpack into one named after the cohort -- that is the
    # layout the scoring scripts look for.
    mkdir -p "$c" && tar xzf "$c.tar.gz" -C "$c"
  else
    echo "$c: incomplete download, rerun this loop" >&2
  fi
done

# every cohort landed?
ls -d CTR_*/ | wc -l     # 11
```

### Putting it in place

```bash
# create data/ first: `ln -s X data/codeae` puts the link *inside* data/codeae
# if that directory already exists
mkdir -p data data/codeae_extra
ln -s /path/to/CODE-AE/data  data/codeae

python scripts/prepare_exclude_blood_features.py \
    --output data/exclude_blood/preprocessed_dat/uq1000_feature.csv
```

If the `data/external_methods/` tree already exists on the host, symlink its
directories in instead of extracting:

```bash
mkdir -p data/external_methods
ln -s /path/to/tree/unified_expr   data/external_methods/unified_expr
ln -s /path/to/tree/gdsc_union     data/external_methods/gdsc_union
ln -s /path/to/tree/GEO_for_test   data/external_methods/GEO_for_test
```

`scripts/run_in_container.sh` resolves these links and bind-mounts their targets,
so the data can live anywhere on the host. To keep data elsewhere entirely, copy
`configs/data_root.txt.example` to `configs/data_root.txt` and edit it, or set
`CODEAE_DATA_ROOT`.


## Models

Ten strategies plus the baseline, named as in Table 2 of the manuscript. Pass
the key to `--model`.

| `--model` | Strategy | Scope | Target minority share | Class weight |
| --- | --- | --- | --- | --- |
| `original` | Original CODE-AE | — | — | — |
| `exclude_blood` | drop hematological cell lines and patients | — | — | — |
| `blood_dup50` | Blood 50% | hematological only | 50% | no |
| `blood_dup40` | Blood 40% Duplication | hematological only | 40% | no |
| `blood_dup30` | Blood 30% Duplication | hematological only | 30% | no |
| `blood_dup40_cw` | Blood 40% Duplication + Class Weight | hematological only | 40% | yes |
| `blood_dup30_cw` | Blood 30% Duplication + Class Weight | hematological only | 30% | yes |
| `blood_cw_only` | Blood Class Weight Only | hematological only | — | yes |
| `all_dup50` | All 50% Duplication | every cancer type | 50% | no |
| `all_dup30` | All 30% Duplication | every cancer type | 30% | no |
| `all_dup30_cw` | All 30% Duplication + Class Weight | every cancer type | 30% | yes |

The definitions themselves are in `src/shortcut_mitigation/model_registry.py`,
and which samples count as hematological is in
`src/shortcut_mitigation/cancer_types.py`.

Five drugs (`fu`, `cis`, `gem`, `sor`, `tem`) and five seeds — 1, 2, 3, 4 and
2020, the last being CODE-AE's own default — each seed giving five classifiers
from five-fold cross-validation: 25 AUROC values per (model, drug).

## Reproducing the manuscript

### 1. Split the cell lines by cancer type

```bash
python scripts/prepare_cellline_groups.py
```

Groups the labelled cell lines by cancer type, which the per-cancer-type score
breakdown needs.

### 2. Train

```bash
# one condition, at one hyper-parameter setting
scripts/run_in_container.sh python scripts/train_model.py \
    --model original --drug fu --seed 1 \
    --pretrain-epochs 100 --train-epochs 3000 --dop 0.0

# `all` works for each of --model, --drug and --seed; the command prints how
# many runs it is about to do
scripts/run_in_container.sh python scripts/train_model.py \
    --model all --seed all --drug fu cis gem sor tem \
    --pretrain-epochs 100 --train-epochs 3000 --dop 0.0

# the same 275 conditions, but resumable, sharded over two GPUs and logged
# per condition (about four days)
scripts/run_full_sweep.sh
```

### 3. Score

```bash
scripts/run_in_container.sh python scripts/score_celllines.py \
    --model all --seed all --drug all
scripts/run_in_container.sh python scripts/evaluate_patients.py \
    --model all --seed all
```

### 4. Analyse

```bash
python analysis/diagnose_shortcut_learning.py     # Tables 3, 4, 5
python analysis/plot_score_distribution.py --model original --drug fu --classifier 4   # Figure 2
python analysis/compare_patient_auroc.py --model all                                   # Table 6, Figure 3
python analysis/compare_cellline_auroc.py --model all --filtered                       # cell-line comparison
```

### 5. Other methods (manuscript section 3.3)

TRANSACT needs only scikit-learn; VAEN needs TensorFlow/Keras, from
`external_methods/vaen/requirements_vaen.txt`.

Figures 4 and 5 show five independent runs of every arm, because a single run
of either method is one draw: TRANSACT picks its kernel bandwidth off a grid,
and VAEN keeps one of a hundred autoencoders.

```bash
# five replicates of each arm, into external_runs/rep1 .. rep5
scripts/run_external_replicates.sh transact                  # ~40 min per condition
scripts/run_external_replicates.sh vaen 0                    # GPU 0; 12-21 h per condition

python analysis/make_replicate_figure.py --method transact   # Figure 4

# Figure 5 scores VAEN by averaging the within-cohort rank orders of all 100
# autoencoders rather than keeping the best one. No retraining.
scripts/run_vaen_ensemble_replicates.sh                      # external_runs/rep* -> summaries
python analysis/make_vaen_ensemble_figure.py                 # Figure 5
```

The same strategy carries a different name in each implementation.
`external_methods/transact/run_transact_cb.py` and
`external_methods/vaen/run_vaen_cb.py` take these flags directly:

| Manuscript | CODE-AE (`--model`) | TRANSACT (`--imbalance-strategy`) | VAEN (`--approach`) |
| --- | --- | --- | --- |
| Original | `original` | `none` | `baseline` |
| Exclude Blood | `exclude_blood` | `exclude` | `exclude` |
| Blood 50% | `blood_dup50` | `oversample --oversample-ratio 0.5` | `oversample --oversample-ratio 0.5` |
| Blood 30% Duplication | `blood_dup30` | `oversample --oversample-ratio 0.3` | `oversample --oversample-ratio 0.3` |
| Blood 40% Dup + Class Weight | `blood_dup40_cw` | `oversample_weight --oversample-ratio 0.4` | `combined --oversample-ratio 0.4` |
| Blood 30% Dup + Class Weight | `blood_dup30_cw` | `oversample_weight --oversample-ratio 0.3` | `combined --oversample-ratio 0.3` |
| Blood Class Weight Only | `blood_cw_only` | `weight` | `weight` |

## Citation

The data this repository reads is deposited separately:

- Shimamoto, K. *Data for the TRANSACT and VAEN comparison.* Zenodo,
  https://doi.org/10.5281/zenodo.23099552 (2026).

Please also cite the methods this builds on:

- CODE-AE — He, D. *et al.* A context-aware deconfounding autoencoder for robust
  prediction of personalized clinical drug response from cell-line compound
  screening. *Nat. Mach. Intell.* **4**, 879–892 (2022).
- TRANSACT — Mourragui, S. M. C. *et al.* Predicting patient response with models
  trained on cell lines and patient-derived xenografts by nonlinear transfer
  learning. *PNAS* **118**, e2106682118 (2021).
- VAEN — Jia, P. *et al.* Deep generative neural network for accurate drug
  response imputation. *Nat. Commun.* **12**, 1740 (2021).

## License

CC BY-NC 4.0, following CODE-AE, whose NonCommercial condition carries over. See
`LICENSE` for the terms and `NOTICE` for attribution. Commercial use is not
permitted.
