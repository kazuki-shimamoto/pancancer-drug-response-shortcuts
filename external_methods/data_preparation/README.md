# Preparing the TRANSACT and VAEN data

Six scripts that build `data/external_methods/` from primary data. They are
kept because the gene set and the batch correction they apply cannot be
recovered from the resulting files.

## The pipeline

```
DepMap                                 UCSC Xena
OmicsExpressionTPMLogp1Human...csv     tcga_RSEM_gene_tpm
1,754 profiles / 1,699 models          60,498 ENSEMBL probes, 10,535 samples
`SYMBOL (entrez)` columns              log2(TPM + 0.001)
                    \                  /
                     unify.py          symbols via mygene.info, rebased to
                         |             log2(TPM + 1), intersected
                         v
    ccle_unified.csv     1,754 x 19,021
    tcga_unified.csv    10,535 x 19,021
    combined_expression.csv            12,289 x 19,021   the two concatenated
                            |
   GEO/CTR-DB cohorts ------+          preprocess_geo_{microarray,rnaseq}.py
   (gene symbols, log scale)|          batch_* run these over a directory
                            |
                            |          combat.py
                            v
   combined_expression_common_genes_with_geo.csv   12,289 x 6,132
   matrix_corrected.csv per cohort                 ComBat, TCGA as reference
```

Each script's docstring says what it does. `gene_symbols.txt` holds the 19,021
symbols the published data used, to check a rebuild against.

## Running

```bash
pip install mygene neuroCombat          # neither is in requirements.txt

python unify.py \
    --ccle   /path/to/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv \
    --tcga   /path/to/tcga_RSEM_gene_tpm \
    --output data/external_methods/unified_expr

python batch_preprocess_geo_rnaseq.py --help      # whole directory
python batch_preprocess_geo_microarray.py --help  # the rank transform is off
                                                  # by default, as published

python combat.py \
    --geo-dir  data/external_methods/GEO_for_test \
    --combined data/external_methods/unified_expr/combined_expression.csv
```

## What will bite you

**The CCLE input is not the one CODE-AE distributes.** Use DepMap's
`OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`, not CODE-AE's
`CCLE_expression.csv`: the latter has 1,305 models and is missing 40 of the 717
cell lines the drug-response regressions use. The TCGA input is CODE-AE's own
copy under `raw_dat/Xena/`; the GDSC tables are the 27 October 2023 release.

**A rebuild will not reproduce the gene set exactly.** `unify.py` maps TCGA's
ENSEMBL IDs through mygene.info at run time, and that mapping changes.
`gene_symbols.txt` measures the difference; for the values themselves, use the
deposited matrices.

**`combat.py`'s gene set depends on which cohorts it sees**, being the
intersection over CCLE, TCGA and every cohort under `--geo-dir`: eight cohorts
give 6,570 genes where all 21 give 6,132. Nothing is selected for being
informative, unlike CODE-AE's 1,426 COSMIC genes, so the two data trees are not
interchangeable. The script refuses to overwrite an existing reference matrix
for the same reason; pass `--output-dir` or `--force`.

**53 models carry two or three rows.** The DepMap file is keyed by sequencing
profile and `unify.py` does not deduplicate, so the same cell line appears more
than once, with values up to 3.6 apart on the log2 scale. This is left as it
was, because deduplicating would stop the pipeline reproducing the published
matrices. TRANSACT trains on all the rows; VAEN keeps the first of each.
