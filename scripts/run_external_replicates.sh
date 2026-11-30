#!/usr/bin/env bash
# Five independent replicates of the TRANSACT and VAEN comparisons (Fig 4, 5).
#
# A single run of either method is one draw -- TRANSACT picks gamma off a grid
# and ElasticNetCV picks l1_ratio, VAEN keeps the best of 100 autoencoders --
# and the figures show five so a strategy's effect can be told apart from that
# choice. One replicate is one whole pass over the six conditions; they differ
# only in that nothing is seeded, which is the point.
#
# Each replicate lands in external_runs/rep<i>/, which is what
# analysis/aggregate_replicates.py reads. A replicate whose condition already
# has an all_eval_results.csv is skipped, so the script can be re-run after an
# interruption.
#
# Usage:
#   scripts/run_external_replicates.sh transact [first] [last]
#   scripts/run_external_replicates.sh vaen <gpu> [first] [last]
#
# TRANSACT is about 40 minutes per condition in the container. VAEN trains 100
# autoencoders per condition, 12-21 hours on a GPU, so five replicates of six
# conditions is weeks on one card -- run_external_vaen.sh takes a GPU index and
# a list of conditions precisely so the work can be split across cards and
# machines, and this wrapper passes one lane at a time.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"

METHOD="${1:?method required: transact or vaen}"; shift
case "$METHOD" in
  transact) GPU="" ;;
  vaen)     GPU="${1:?gpu index required for vaen}"; shift ;;
  *) echo "unknown method: $METHOD" >&2; exit 2 ;;
esac
FIRST="${1:-1}"
LAST="${2:-5}"

for i in $(seq "$FIRST" "$LAST"); do
  root="$REPO/external_runs/rep$i"
  echo "[$(date '+%m-%d %H:%M:%S')] ===== replicate $i -> $root"
  if [ "$METHOD" = transact ]; then
    EXTERNAL_RUNS_ROOT="$root" "$REPO/scripts/run_external_transact.sh"
  else
    EXTERNAL_RUNS_ROOT="$root" "$REPO/scripts/run_external_vaen.sh" "$GPU" \
        baseline exclude weight oversample_r50 combined_r30 combined_r40
  fi
done
echo "REPLICATES DONE: $METHOD rep$FIRST..rep$LAST"
