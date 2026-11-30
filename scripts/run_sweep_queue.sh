#!/usr/bin/env bash
# Work through configs/sweep_tasks.csv, skipping conditions already finished.
#
# Each row is one (sweep, model, seed, drug, hyper-parameters, output root).
# The sweep name only labels the log file and groups rows; the shipped file
# holds one sweep, `A`, which runs every condition at the hyper-parameters
# `configs/best_hyperparameters.csv` records for it -- the study's own
# procedure. `scripts/run_exclude_blood_variant.sh` writes its own task file
# under the name `EB`, and any other file in the same format works with
# --tasks.
#
# Resumable: a task whose result json exists is skipped, so this can be
# restarted freely.
#
# Usage:
#   scripts/run_sweep_queue.sh --shard 0 --shards 2 --gpu cuda:0
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO"

SHARD=0; SHARDS=1; GPU="cuda:0"; TASKS="configs/sweep_tasks.csv"
while [ $# -gt 0 ]; do
  case "$1" in
    --shard) SHARD="$2"; shift 2;;
    --shards) SHARDS="$2"; shift 2;;
    --gpu) GPU="$2"; shift 2;;
    --tasks) TASKS="$2"; shift 2;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

mkdir -p logs/sweep
started=$(date +%s); idx=0; ran=0; skipped=0; failed=0
prev_block=""

# `tr -d '\r'` guards against a task file saved with CRLF endings: without it
# the trailing CR lands in the last field and silently creates a directory named
# "runs\r", which is invisible in ordinary `ls` output.
while IFS=, read -r sweep model seed drug pretrain train dop out; do
  [ "$sweep" = "sweep" ] && continue
  out="${out%$'\r'}"
  # Shard on (out, model, seed) so an encoder shared by several drugs is
  # trained once, inside one shard.
  block="${out}/${model}/${seed}"
  if [ "$block" != "$prev_block" ]; then idx=$((idx+1)); prev_block="$block"; fi
  [ $(( (idx-1) % SHARDS )) -ne "$SHARD" ] && continue

  param="pretrain_num_epochs_${pretrain}_train_num_epochs_${train}_dop_${dop}"
  result="${out}/${model}/seed_${seed}/model_save/code_adv_norm/AUC/${drug}/${param}_ft_evaluation_results.json"
  if [ -f "$result" ]; then skipped=$((skipped+1)); continue; fi

  log="logs/sweep/${sweep}_${model}_seed${seed}_${drug}.log"
  echo "[$(date '+%m-%d %H:%M:%S')] START ${sweep} ${model} seed=${seed} ${drug} (${pretrain}/${train}/${dop}) ${GPU}"
  if ./scripts/run_in_container.sh python scripts/train_model.py \
       --model "$model" --seed "$seed" --drug "$drug" \
       --pretrain-epochs "$pretrain" --train-epochs "$train" --dop "$dop" \
       --output-root "$REPO/$out" --device "$GPU" > "$log" 2>&1; then
    ran=$((ran+1)); echo "[$(date '+%m-%d %H:%M:%S')] DONE  ${sweep} ${model} seed=${seed} ${drug}"
  else
    failed=$((failed+1)); echo "[$(date '+%m-%d %H:%M:%S')] FAILED ${sweep} ${model} seed=${seed} ${drug} -- ${log}"
  fi
done < <(tr -d '\r' < "$TASKS")

echo "[$(date '+%m-%d %H:%M:%S')] QUEUE COMPLETE shard=${SHARD}/${SHARDS} ran=${ran} skipped=${skipped} failed=${failed} elapsed=$(( ($(date +%s)-started)/60 ))min"
