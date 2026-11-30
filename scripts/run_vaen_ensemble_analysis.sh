#!/usr/bin/env bash
# Score every saved VAE individual, for every condition and drug.
#
# VAEN keeps one individual out of 100, chosen by held-out R^2, while individuals
# differ by as much as 0.05 to 0.95 AUROC on one cohort. The published number is
# therefore one draw from a wide distribution. Averaging over all 100 gives an
# estimator whose standard error is sd/sqrt(100), which is what makes a
# comparison between strategies meaningful.
#
# No retraining: every condition's 100 encoders are already in $EXTERNAL_RUNS_ROOT
# (default external_runs/).
# Each condition is scored under its own strategy, inferred from the directory
# name -- Exclude Blood's regression sees 154-598 cell lines where the baseline
# sees 250-716, so scoring them all the baseline way measures the wrong thing.
#
# CSVs written before that fix lack a `holdout_r2` column and are regenerated.
set -uo pipefail
cd "$(dirname "$0")/.."
# run_external_replicates.sh puts each replicate in its own subdirectory, so
# after a replicate sweep the arms are in external_runs/rep1/vaen_baseline,
# not external_runs/vaen_baseline. Point RUNS at one replicate to score it.
RUNS="${EXTERNAL_RUNS_ROOT:-external_runs}"
DRUGS=(5-Fluorouracil Cisplatin Sorafenib)
CONDS=(baseline exclude weight oversample_r50 combined_r30 combined_r40)
PAR="${PAR:-8}"      # conditions scored at once
JOBS="${JOBS:-4}"     # individuals scored at once, within each

mkdir -p logs/vaen_sel
running=0
for cond in "${CONDS[@]}"; do
  for drug in "${DRUGS[@]}"; do
    run="$RUNS/vaen_${cond}"
    if [ ! -d "$run" ]; then
      echo "missing $run" >&2
      reps=$(ls -d "$RUNS"/rep* 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')
      [ -n "$reps" ] && echo "  the arms are one level down, in $reps;" \
        "set EXTERNAL_RUNS_ROOT=$RUNS/rep1 to score one replicate" >&2
      continue
    fi
    out="analysis_output/vaen_selection/vaen_${cond}_${drug}.csv"
    if [ -f "$out" ]; then
      # keep it only if it came from the fixed script
      head -1 "$out" | grep -q "holdout_r2" && continue
      echo "  regenerating $out (written before the strategy fix)"
    fi
    python3 analysis/vaen_selection_sensitivity.py \
      --run "$run" --drug "$drug" --n-vaes 100 \
      --n-jobs "${JOBS:-4}" \
      > "logs/vaen_sel/${cond}_${drug}.log" 2>&1 &
    running=$((running+1))
    if [ "$running" -ge "$PAR" ]; then wait -n 2>/dev/null || wait; running=$((running-1)); fi
  done
done
wait
echo "VAEN ENSEMBLE ANALYSIS DONE"
