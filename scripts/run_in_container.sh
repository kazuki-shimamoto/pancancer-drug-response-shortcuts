#!/usr/bin/env bash
# Run a command inside the `codeae` training image with sane defaults.
#
# Handles the two things that are easy to get wrong:
#   * --user, so files written to bind mounts are owned by you and not root;
#   * --ipc=host and the ulimits NVIDIA's PyTorch image asks for;
#   * CODEAE_DATA_ROOT passed through, so a run can point at a different data
#     tree without editing configs/data_root.txt;
#   * CODEAE_WORKDIR, for scripts that write to their own working directory
#     rather than to a path they are given (the external TRANSACT/VAEN runners
#     do this), so concurrent runs cannot collide on one output name;
#   * PYTHONUNBUFFERED, so progress appears in a redirected log as it happens.
#     Without it Python block-buffers stdout when it is not a TTY, and a long
#     training run looks stalled for tens of minutes while it is in fact fine.
#
# The repository and the data must both be visible inside the container, so the
# mount root defaults to the parent of this repository. Override with MOUNT_ROOT.
#
# Usage:
#   scripts/run_in_container.sh python scripts/train_model.py --model original --drug tem --seed 1
#   MOUNT_ROOT=/data scripts/run_in_container.sh python tests/verify_composition.py
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MOUNT_ROOT="${MOUNT_ROOT:-$(dirname "$REPO_DIR")}"
IMAGE="${CODEAE_IMAGE:-codeae}"

if [ $# -eq 0 ]; then
  echo "usage: $0 <command> [args...]" >&2
  exit 2
fi

# data/ is usually symlinks to trees kept elsewhere, and a bind mount does not
# follow a link out of itself. Resolve each one and mount it too, so the paths
# inside the container are the ones the links point at.
mounts=(-v "$MOUNT_ROOT:$MOUNT_ROOT")
seen=":$MOUNT_ROOT:"
for link in "$REPO_DIR"/data/* "$REPO_DIR"/data/external_methods/*; do
  [ -L "$link" ] || continue
  target="$(readlink -f "$link")" || continue
  [ -e "$target" ] || continue
  case "$target" in "$MOUNT_ROOT"/*) continue ;; esac
  # mount the shallowest directory that still contains the target, so several
  # links under one tree share a single mount
  case "$seen" in *":$target:"*) continue ;; esac
  seen="$seen$target:"
  mounts+=(-v "$target:$target")
done

exec docker run --rm \
  --gpus "${CODEAE_GPUS:-all}" \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --user "$(id -u):$(id -g)" \
  -e PYTHONUNBUFFERED=1 \
  ${CODEAE_DATA_ROOT:+-e CODEAE_DATA_ROOT="$CODEAE_DATA_ROOT"} \
  "${mounts[@]}" \
  -w "${CODEAE_WORKDIR:-$REPO_DIR}" \
  "$IMAGE" "$@"
