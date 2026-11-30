#!/usr/bin/env bash
# Re-run the VAEN arm of section 3.3 (Fig 5).
#
# Epoch count and approach names come from the archived directory names
# (vaen_output_epochs200*); VAEN writes no run_config.csv, so those names are
# the only record of how the published runs were parameterised.
#
# VAEN needs TensorFlow, which the codeae image does not carry, so this runs on
# the host interpreter. run_vaen_cb.py writes to ./vaen_output_<tag>, hence the
# per-run working directory.
#
# Each condition trains 100 VAEs (TOTAL_VAES), about 12 hours, so the six are
# split across the two GPUs. run_vaen_cb.py pins itself to `gpus[1]` whenever it
# can see more than one card, so the lane is selected with CUDA_VISIBLE_DEVICES:
# with one card visible that branch is skipped and it uses what it is given.
#
# Usage:
#   scripts/run_external_vaen.sh <gpu-index> <condition> [<condition> ...]
#
# VAEN_PREDICTION=rank_ensemble keeps all hundred VAEs and averages their
# within-cohort rank orders instead of keeping the best by held-out R^2. The
# published procedure is the default.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
# Where the run directories go. A replicate is one whole pass over the
# conditions, so scripts/run_external_replicates.sh points this at
# external_runs/rep<i> and the arms of a replicate stay together.
RUNS_ROOT="${EXTERNAL_RUNS_ROOT:-$REPO/external_runs}"
mkdir -p "$RUNS_ROOT"
SCRIPT="$REPO/external_methods/vaen/run_vaen_cb.py"

GPU="${1:?gpu index required}"; shift
PREDICTION="${VAEN_PREDICTION:-best}"


declare -A ARGS=(
  [baseline]="--approach baseline"
  [exclude]="--approach exclude"
  [weight]="--approach weight"
  [oversample_r50]="--approach oversample --oversample-ratio 0.5"
  [combined_r30]="--approach combined --oversample-ratio 0.3"
  [combined_r40]="--approach combined --oversample-ratio 0.4"
)

run() {                      # run <name>
  local name="$1"
  local dir="$RUNS_ROOT/vaen_$name"
  mkdir -p "$dir"
  echo "[$(date '+%m-%d %H:%M:%S')] START vaen $name (gpu $GPU)"
  ( cd "$dir" && CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
      PYTHONPATH="$REPO/external_methods/vaen" \
      python3 "$SCRIPT" --epochs 200 --prediction "$PREDICTION" ${ARGS[$name]} ) \
    > "$RUNS_ROOT/vaen_$name.log" 2>&1 \
    && echo "[$(date '+%m-%d %H:%M:%S')] DONE  vaen $name" \
    || echo "[$(date '+%m-%d %H:%M:%S')] FAIL  vaen $name"
}

for name in "$@"; do
  [ -n "${ARGS[$name]:-}" ] || { echo "unknown condition: $name" >&2; exit 2; }
  run "$name"
done
echo "VAEN LANE DONE (gpu $GPU): $*"
