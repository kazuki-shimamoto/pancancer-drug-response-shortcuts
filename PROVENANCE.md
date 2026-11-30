# Provenance: what came from CODE-AE, and what is new

Anything not listed below was written for this study; most such files say so
in their opening comment.

## A. CODE-AE, unmodified

The twelve `.py` files under `src/codeae_upstream/`, the dependency closure of
`code_adv`, the CODE-AE variant this study uses. **Not one byte differs.**

- He, D., Liu, Q., Wu, Y., *et al.* A context-aware deconfounding autoencoder
  for robust prediction of personalized clinical drug response from cell-line
  compound screening. *Nature Machine Intelligence* **4**, 879–892 (2022).
- Copied from the CODE-AE repository's `code/`
- Licence: `src/codeae_upstream/LICENSE`, which governs these twelve files

```bash
cd src/codeae_upstream && sha256sum -c CHECKSUMS.sha256
```

## B. Derived from CODE-AE

Each says `DERIVED FROM CODE-AE <file>` at the top.

| Here | Original | What changed |
| --- | --- | --- |
| `src/shortcut_mitigation/dataloaders.py` | `data.py` | three hooks for training-set composition, each marked `# [study]`. Data loading itself is upstream's |
| `src/shortcut_mitigation/fine_tuning.py` | `fine_tuning.py` | per-sample weighted loss. The training loop — staged unfreezing, LR decay, best-model saving — is upstream's |
| `src/shortcut_mitigation/paths.py` | `data_config.py` | data root resolved at runtime, plus a second root for the cohorts and cell-line groups this study adds, so CODE-AE's tree is never written into |
| `scripts/train_model.py` | `drug_ft_hyper_main.py` | model, drug and seed as arguments, replacing 55 copies |

All four carry the compatibility fixes for newer pandas and scikit-learn
(`DataFrame.append` to `pd.concat`, `shuffle=True` for `StratifiedKFold`) that
the original experiment directories also had.

## C. TRANSACT and VAEN

`external_methods/transact/` and `external_methods/vaen/` implement the two
methods of section 3.3 from their published descriptions. They incorporate no
code from either project's own release.

- TRANSACT — Mourragui, S. M. C. *et al.* *PNAS* **118**, e2106682118 (2021)
- VAEN — Jia, P. *et al.* *Nature Communications* **12**, 1740 (2021)

No algorithm changed relative to the study's working copy. The data paths at
the top of each file now resolve inside `data/external_methods/` instead of
naming an absolute path, and comments were translated from Japanese.
`external_methods/data_preparation/combat.py` additionally takes its paths as
arguments and will not replace an existing reference matrix without `--force`.
`external_methods/CHECKSUMS.sha256` covers these files as they stand.
