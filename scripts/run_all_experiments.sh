#!/usr/bin/env bash
# Train every model in the manuscript across all five seeds and all drugs.
#
# 11 models x 5 seeds x 7 drugs, at one hyper-parameter setting each.
# train_model.py defaults to the whole 60-point grid, so the setting is passed
# explicitly below; override PRETRAIN/TRAIN/DOP to use a different one.
#
# This is a long job -- each combination pre-trains the CODE-AE encoder and then
# fine-tunes over 5 CV folds. Run it under nohup/tmux, and set
# CUDA_VISIBLE_DEVICES to pick a GPU.
set -euo pipefail

cd "$(dirname "$0")/.."

MODELS=(
  original
  exclude_blood
  blood_dup50 blood_dup40 blood_dup30
  blood_dup40_cw blood_dup30_cw blood_cw_only
  all_dup50 all_dup30 all_dup30_cw
)

OUTPUT_ROOT="${OUTPUT_ROOT:-runs}"
PRETRAIN="${PRETRAIN:-100}"; TRAIN="${TRAIN:-3000}"; DOP="${DOP:-0.0}"

for model in "${MODELS[@]}"; do
  echo "=============================================================="
  echo "  ${model}"
  echo "=============================================================="
  python scripts/train_model.py \
    --model "${model}" \
    --drug all \
    --seed all \
    --pretrain-epochs "${PRETRAIN}" \
    --train-epochs "${TRAIN}" \
    --dop "${DOP}" \
    --output-root "${OUTPUT_ROOT}"
done

echo "All training complete. Results under ${OUTPUT_ROOT}/"
