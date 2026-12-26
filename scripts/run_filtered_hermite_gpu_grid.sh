#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 PYTHON GPU_IDS NUM_SHARDS SHARD_INDICES" >&2
  exit 2
fi

PYTHON_BIN="$1"
GPU_IDS="$2"
NUM_SHARDS="$3"
SHARD_INDICES="$4"
RELEASE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$RELEASE_ROOT"
export WANDB_MODE="${WANDB_MODE:-offline}"

"$PYTHON_BIN" src/learning_dynamics/sweep.py \
  --sweep src/learning_dynamics/sweep_configs/rnn/filtered_hermite_2d_main.yaml \
  --gpus "$GPU_IDS" \
  --num-shards "$NUM_SHARDS" \
  --shard-indices "$SHARD_INDICES"

"$PYTHON_BIN" src/learning_dynamics/sweep.py \
  --sweep src/learning_dynamics/sweep_configs/rnn/filtered_hermite_2d_gain.yaml \
  --gpus "$GPU_IDS" \
  --num-shards "$NUM_SHARDS" \
  --shard-indices "$SHARD_INDICES"
