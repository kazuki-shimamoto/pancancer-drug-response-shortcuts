#!/usr/bin/env bash
# Score every trained condition: cell lines first, then the patient cohorts.
#
# Cohort inputs (matrix_.csv, cli.inf_.csv, gene lists) live in the read-only
# archive and are identical across runs, so one archived run supplies them for
# every sweep. Results are written under the sweep's own root, never into the
# archive.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO"
# Archive location: $ARCHIVE, else configs/archive_root.txt (see .example).
ARCHIVE="${ARCHIVE:-$(sed -e 's/#.*//' -e '/^[[:space:]]*$/d' -e q "$REPO/configs/archive_root.txt" 2>/dev/null)}"
if [ -z "${ARCHIVE:-}" ]; then
  echo "set ARCHIVE, or write the archive path into configs/archive_root.txt" >&2
  exit 2
fi
EVAL_DATA="$ARCHIVE/b1/data/my_dat"
GPU="${GPU:-cuda:0}"
ROOTS="${ROOTS:-runs runs_best}"
MODELS="original exclude_blood blood_dup50 blood_dup40 blood_dup30 \
blood_dup40_cw blood_dup30_cw blood_cw_only all_dup50 all_dup30 all_dup30_cw"
SEEDS="1 2 3 4 2020"

mkdir -p logs/eval
for root in $ROOTS; do
  for model in $MODELS; do
    for seed in $SEEDS; do
      # --- cell lines: writes into <root>/<model>/seed_<n>/scores/ ---
      ./scripts/run_in_container.sh python scripts/score_celllines.py \
        --model "$model" --seed "$seed" --drug all \
        --runs-root "$REPO/$root" --eval-data-root "$EVAL_DATA" \
        --device "$GPU" > "logs/eval/cell_${root}_${model}_${seed}.log" 2>&1 \
        && echo "[$(date '+%m-%d %H:%M:%S')] CELL ok  ${root} ${model} seed=${seed}" \
        || echo "[$(date '+%m-%d %H:%M:%S')] CELL FAIL ${root} ${model} seed=${seed}"

      # --- patients: cohort inputs from the archive, results under the sweep ---
      ./scripts/run_in_container.sh python scripts/evaluate_patients.py \
        --model "$model" --seed "$seed" \
        --checkpoint-root "$REPO/$root/$model/seed_${seed}/model_save/code_adv_norm/AUC" \
        --ctr-db-root "$ARCHIVE/b1/data/my_dat/ctr_db" \
        --output-root "$REPO/${root}_patient" \
        --device "$GPU" > "logs/eval/pat_${root}_${model}_${seed}.log" 2>&1 \
        && echo "[$(date '+%m-%d %H:%M:%S')] PAT  ok  ${root} ${model} seed=${seed}" \
        || echo "[$(date '+%m-%d %H:%M:%S')] PAT  FAIL ${root} ${model} seed=${seed}"
    done
  done
done
echo "EVAL COMPLETE"
