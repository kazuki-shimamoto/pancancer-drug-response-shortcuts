#!/usr/bin/env bash
# Re-run the TRANSACT arm of section 3.3 (Fig 4).
#
# Settings are those recorded in the archived runs' run_config.csv:
# --tune-gamma --n-components 100 --n-genes 1000. One difference is deliberate:
# the archived baseline used --similarity-threshold 0.6 while every strategy
# used 0.5, so the published Fig 4 compares the baseline at a setting the other
# arms did not share. Both baselines are run here, the 0.6 one to reproduce the
# figure and the 0.5 one to compare like with like.
#
# run_transact_cb.py writes to ./transact_output_<tag>, so each run gets its own
# working directory under external_runs/.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
# Where the run directories go. A replicate is one whole pass over the
# conditions, so scripts/run_external_replicates.sh points this at
# external_runs/rep<i> and the arms of a replicate stay together.
RUNS_ROOT="${EXTERNAL_RUNS_ROOT:-$REPO/external_runs}"
mkdir -p "$RUNS_ROOT"
SCRIPT="$REPO/external_methods/transact/run_transact_cb.py"
COMMON="--tune-gamma --n-components 100 --n-genes 1000"

run() {                      # run <name> <extra args...>
  local name="$1"; shift
  local dir="$RUNS_ROOT/transact_$name"
  mkdir -p "$dir"
  echo "[$(date '+%m-%d %H:%M:%S')] START transact $name"
  # run_transact_cb.py writes to ./transact_output_<tag>, and the tag does not
  # encode the similarity threshold, so two runs that differ only in that would
  # collide on one directory. CODEAE_WORKDIR keeps each run in its own.
  ( CODEAE_WORKDIR="$dir" PYTHONUNBUFFERED=1 "$REPO/scripts/run_in_container.sh" \
        python "$SCRIPT" $COMMON "$@" ) > "$RUNS_ROOT/transact_$name.log" 2>&1 \
    && echo "[$(date '+%m-%d %H:%M:%S')] DONE  transact $name" \
    || echo "[$(date '+%m-%d %H:%M:%S')] FAIL  transact $name"
}

run baseline_thr06 --similarity-threshold 0.6 --imbalance-strategy none
run baseline_thr05 --similarity-threshold 0.5 --imbalance-strategy none
run exclude        --similarity-threshold 0.5 --imbalance-strategy exclude
run weight         --similarity-threshold 0.5 --imbalance-strategy weight
run oversample_r50 --similarity-threshold 0.5 --imbalance-strategy oversample        --oversample-ratio 0.5
run oswt_r30       --similarity-threshold 0.5 --imbalance-strategy oversample_weight --oversample-ratio 0.3
run oswt_r40       --similarity-threshold 0.5 --imbalance-strategy oversample_weight --oversample-ratio 0.4
echo "TRANSACT ALL DONE"
