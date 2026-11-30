#!/usr/bin/env bash
# Score every replicate's VAEN autoencoders without discarding 99 of them.
#
# VAEN keeps the best of its 100 by held-out R^2; that pick sits near the middle
# of its own hundred and moves a run further than any difference between the
# arms. This fits the regression on all 100 and averages their within-cohort
# rank orders, which is what Figure 5 shows.
#
# Nothing is retrained. Pre-training reads expression only, and the one arm that
# touches it -- exclude -- drops the same hematological cell lines whichever
# drug tables are in use, so the saved encoders stay valid and only the
# regression and the patient scoring are redone.
#
# Reads external_runs/rep<i>/vaen_<arm>/, writes the summaries
# analysis/make_vaen_ensemble_figure.py expects.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
OUT="${VAEN_ENSEMBLE_DIR:-$REPO/analysis_output/vaen_ensemble}"
RUNS="${EXTERNAL_RUNS_ROOT:-$REPO/external_runs}"
FIRST="${1:-1}"
LAST="${2:-5}"
JOBS="${JOBS:-5}"
mkdir -p "$OUT/logs"

# Five jobs with unbounded BLAS threads put a 40-core box at load 235 and made
# every job slower; cap them so the jobs fit the machine instead of fighting it.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"

CONDS=(baseline exclude weight oversample_r50 combined_r30 combined_r40)
running=0
for i in $(seq "$FIRST" "$LAST"); do
  for c in "${CONDS[@]}"; do
    summary="$OUT/rep${i}_${c}_summary.csv"
    [ -f "$summary" ] && continue
    d=$(ls -d "$RUNS/rep$i/vaen_${c}"/*/ 2>/dev/null | head -1)
    [ -z "$d" ] && { echo "missing rep$i/$c under $RUNS"; continue; }
    python3 analysis/vaen_ensemble_prediction.py --run "${d%/}" --n-jobs 4 \
        --per-individual "$OUT/rep${i}_${c}_individuals.csv" --output "$summary" \
        > "$OUT/logs/rep${i}_${c}.log" 2>&1 &
    running=$((running+1))
    [ "$running" -ge "$JOBS" ] && { wait -n 2>/dev/null || wait; running=$((running-1)); }
  done
done
wait
echo "VAEN ENSEMBLE DONE: $(ls "$OUT"/*_summary.csv 2>/dev/null | wc -l) summaries in $OUT"
