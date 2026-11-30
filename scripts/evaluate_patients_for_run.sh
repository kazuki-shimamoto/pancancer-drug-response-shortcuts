#!/usr/bin/env bash
# Score one model's trained checkpoints on the 11 patient cohorts.
#
# Cohort inputs (matrix_.csv, cli.inf_.csv, gene lists) live in the read-only
# archive and are identical across runs, so one archived run supplies them for
# every sweep. Results go under --output-root, never into the archive.
#
# Usage:
#   scripts/evaluate_patients_for_run.sh <runs-root> <output-root> <gpu> [model] [data-root]
#
#   runs-root    where training wrote model_save/  (e.g. runs_best)
#   output-root  where to write auroc_summary.csv  (e.g. runs_best_patient)
#   gpu          cuda:0 / cuda:1
#   model        model key (default: exclude_blood)
#   data-root    override CODEAE_DATA_ROOT, for runs trained on a different
#                feature matrix
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO"
# Archive location: $ARCHIVE, else configs/archive_root.txt (see .example).
ARCHIVE="${ARCHIVE:-$(sed -e 's/#.*//' -e '/^[[:space:]]*$/d' -e q "$REPO/configs/archive_root.txt" 2>/dev/null)}"
if [ -z "${ARCHIVE:-}" ]; then
  echo "set ARCHIVE, or write the archive path into configs/archive_root.txt" >&2
  exit 2
fi

root="${1:?runs-root required}"; out="${2:?output-root required}"; gpu="${3:?gpu required}"
model="${4:-exclude_blood}"; dataroot="${5:-}"
[ -n "$dataroot" ] && export CODEAE_DATA_ROOT="$dataroot"

mkdir -p logs/eval
for seed in 1 2 3 4 2020; do
  ./scripts/run_in_container.sh python scripts/evaluate_patients.py \
    --model "$model" --seed "$seed" \
    --checkpoint-root "$PWD/$root/$model/seed_${seed}/model_save/code_adv_norm/AUC" \
    --ctr-db-root "$ARCHIVE/b1/data/my_dat/ctr_db" \
    --output-root "$PWD/$out" --device "$gpu" \
    > "logs/eval/patients_${root}_${model}_${seed}.log" 2>&1 \
    && echo "[$(date '+%H:%M:%S')] ok   ${root} ${model} seed=${seed}" \
    || echo "[$(date '+%H:%M:%S')] FAIL ${root} ${model} seed=${seed}"
done
echo "PATIENT EVAL DONE ${root} ${model}"
