#!/usr/bin/env bash
# Train every (model, seed, drug) condition of the manuscript.
#
# Resumable: a condition whose result json already exists is skipped, so the
# sweep can be interrupted and restarted without losing work.
#
# The domain-adaptation encoder is shared by every drug within one
# (model, seed) -- upstream saves it under a path that has no drug in it -- so
# drugs are iterated inside the (model, seed) loop and only the first one pays
# the ~30 min pre-training cost.
#
# Usage:
#   scripts/run_full_sweep.sh --gpu cuda:0 --shard 0 --shards 2
#   scripts/run_full_sweep.sh --gpu cuda:1 --shard 1 --shards 2
#
# Options:
#   --gpu      device to pass through (default cuda:0)
#   --shard N  which slice of the work this process takes (0-based)
#   --shards M how many processes share the work
#   --drugs    space-separated drug list (default: the five in the manuscript)
#   --output-root, --log-dir
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

GPU="cuda:0"; SHARD=0; SHARDS=1
OUTPUT_ROOT="$REPO/runs"
LOG_DIR="$REPO/logs/sweep"
DRUGS="fu cis gem sor tem"

while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2;;
    --shard) SHARD="$2"; shift 2;;
    --shards) SHARDS="$2"; shift 2;;
    --drugs) DRUGS="$2"; shift 2;;
    --output-root) OUTPUT_ROOT="$2"; shift 2;;
    --log-dir) LOG_DIR="$2"; shift 2;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

MODELS="original exclude_blood blood_dup50 blood_dup40 blood_dup30 \
blood_dup40_cw blood_dup30_cw blood_cw_only all_dup50 all_dup30 all_dup30_cw"
SEEDS="1 2 3 4 2020"
# The one setting this sweep runs. train_model.py defaults to the whole 60-point
# grid, so these are passed explicitly -- 275 conditions times 60 settings is not
# what this script is for.
PRETRAIN=100; TRAIN=3000; DOP=0.0
PARAM_STR="pretrain_num_epochs_${PRETRAIN}_train_num_epochs_${TRAIN}_dop_${DOP}"

mkdir -p "$LOG_DIR"
started=$(date +%s)
index=0; ran=0; skipped=0; failed=0

for model in $MODELS; do
  for seed in $SEEDS; do
    # Shard on (model, seed) so the shared encoder is trained once per shard.
    if [ $((index % SHARDS)) -ne "$SHARD" ]; then index=$((index+1)); continue; fi
    index=$((index+1))

    for drug in $DRUGS; do
      result="$OUTPUT_ROOT/$model/seed_$seed/model_save/code_adv_norm/AUC/$drug/${PARAM_STR}_ft_evaluation_results.json"
      if [ -f "$result" ]; then
        skipped=$((skipped+1))
        continue
      fi

      log="$LOG_DIR/${model}_seed${seed}_${drug}.log"
      echo "[$(date '+%m-%d %H:%M:%S')] START ${model} seed=${seed} drug=${drug} (${GPU})"
      if ./scripts/run_in_container.sh python scripts/train_model.py \
           --model "$model" --drug "$drug" --seed "$seed" \
           --pretrain-epochs "$PRETRAIN" --train-epochs "$TRAIN" --dop "$DOP" \
           --output-root "$OUTPUT_ROOT" --device "$GPU" > "$log" 2>&1; then
        ran=$((ran+1))
        echo "[$(date '+%m-%d %H:%M:%S')] DONE  ${model} seed=${seed} drug=${drug}"
      else
        failed=$((failed+1))
        echo "[$(date '+%m-%d %H:%M:%S')] FAILED ${model} seed=${seed} drug=${drug} -- see ${log}"
      fi
    done
  done
done

elapsed=$(( ($(date +%s) - started) / 60 ))
echo "[$(date '+%m-%d %H:%M:%S')] SWEEP COMPLETE shard=${SHARD}/${SHARDS} ran=${ran} skipped=${skipped} failed=${failed} elapsed=${elapsed}min"
