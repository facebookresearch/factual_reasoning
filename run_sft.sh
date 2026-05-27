#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="configs/sft.yaml"
DATA="data/sft/train.jsonl"
OUTPUT_DIR="${ROOT_DIR}/outputs/sft"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./run_sft.sh [--config PATH] [--data PATH] [--output-dir PATH] [-- EXTRA_FAIRSEQ_ARGS...]
Run fairseq2 SFT from an existing interactive shell or SLURM allocation.
Uses FAIRSEQ2_USER_ASSET_DIR=$ROOT_DIR/assets by default for local Llama cards.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

cd "$ROOT_DIR"
source env/bin/activate
export FAIRSEQ2_USER_ASSET_DIR="${FAIRSEQ2_USER_ASSET_DIR:-$ROOT_DIR/assets}"

[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "Missing data file: $DATA" >&2; exit 1; }
mkdir -p "$OUTPUT_DIR"

CMD=(fairseq2 lm instruction_finetune --no-sweep-dir "$OUTPUT_DIR" --config-file "$CONFIG" --config "dataset.path=$DATA")
CMD+=("${EXTRA_ARGS[@]}")

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  NTASKS_PER_NODE="${SLURM_NTASKS_PER_NODE:-1}"
  NODES="${SLURM_NNODES:-${SLURM_JOB_NUM_NODES:-1}}"
  exec srun --nodes "$NODES" --ntasks-per-node "$NTASKS_PER_NODE" "${CMD[@]}"
else
  exec "${CMD[@]}"
fi
