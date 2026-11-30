#!/usr/bin/env bash
# Train and score Exclude Blood on a chosen feature matrix.
#
# Exclude Blood is the only model that removes samples from the feature matrix,
# so it is the only one where "re-standardise after the removal?" is a real
# question. This script runs one answer end to end.
#
# Usage:
#   scripts/run_exclude_blood_variant.sh <out-name> [data-root]
#
#   out-name   runs_<name>/ and runs_<name>_patient/ are created
#   data-root  feature matrix to train on; omit to use configs/data_root.txt
#
# Examples:
#   # the archive's own matrix: hematological samples removed, then re-z-scored
#   scripts/run_exclude_blood_variant.sh verify_a1data \
#       "$ARCHIVE/a1/data"
#
#   # same idea, but with the TCGA filter corrected (see
#   # scripts/prepare_exclude_blood_features.py)
#   scripts/run_exclude_blood_variant.sh eb_fixed "$PWD/data_exclude_blood_fixed"
set -uo pipefail
cd "$(dirname "$0")/.."
name="${1:?out-name required}"; dataroot="${2:-}"
[ -n "$dataroot" ] && export CODEAE_DATA_ROOT="$dataroot"

tasks="configs/tasks_exclude_blood_${name}.csv"
python3 - "$tasks" "runs_${name}" <<'PY'
import csv, sys
import pandas as pd
tasks_path, out_root = sys.argv[1], sys.argv[2]
table = pd.read_csv('configs/best_hyperparameters.csv')
rows = table[table.model == 'exclude_blood'].sort_values(
    ['seed', 'pretrain_num_epochs', 'train_num_epochs', 'dop', 'drug'])
with open(tasks_path, 'w', newline='\n') as handle:
    writer = csv.writer(handle, lineterminator='\n')
    writer.writerow(['sweep', 'model', 'seed', 'drug',
                     'pretrain', 'train', 'dop', 'out'])
    for _, r in rows.iterrows():
        writer.writerow(['EB', 'exclude_blood', int(r.seed), r.drug,
                         int(r.pretrain_num_epochs), int(r.train_num_epochs),
                         r.dop, out_root])
print(f"  {len(rows)} tasks -> {tasks_path}")
PY

rm -rf "runs_${name}" "runs_${name}_patient"
./scripts/run_sweep_queue.sh --shard 0 --shards 2 --gpu cuda:0 --tasks "$tasks" > "logs/eb_${name}_0.log" 2>&1 &
./scripts/run_sweep_queue.sh --shard 1 --shards 2 --gpu cuda:1 --tasks "$tasks" > "logs/eb_${name}_1.log" 2>&1 &
wait
echo "[$(date '+%m-%d %H:%M:%S')] training done"
./scripts/evaluate_patients_for_run.sh "runs_${name}" "runs_${name}_patient" cuda:0 exclude_blood "${dataroot}"
echo "[$(date '+%m-%d %H:%M:%S')] EXCLUDE BLOOD VARIANT COMPLETE: ${name}"
