#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKIP_SFT=false
SKIP_DPO=false
SKIP_GRPO=false
OUTPUT_ROOT="${ROOT_DIR}/outputs/smoke"

usage() {
  cat <<'EOF'
Usage: ./run_smoke_test.sh [--skip-sft] [--skip-dpo] [--skip-grpo] [--output-root PATH]
Prepare smoke data if needed, start the mock VeriScore server for GRPO, and run selected smoke stages.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-sft) SKIP_SFT=true; shift ;;
    --skip-dpo) SKIP_DPO=true; shift ;;
    --skip-grpo) SKIP_GRPO=true; shift ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

cd "$ROOT_DIR"
source env/bin/activate

if [[ ! -f data/sft/smoke_train.jsonl || ! -f data/dpo/smoke_train.jsonl || ! -f data/grpo/smoke_train.jsonl ]]; then
  python scripts/prepare_data.py --max-examples 10 --output-dir data
fi

mkdir -p "$OUTPUT_ROOT"
MOCK_PID=""
cleanup() {
  if [[ -n "$MOCK_PID" ]]; then
    kill "$MOCK_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if ! $SKIP_SFT; then
  ./run_sft.sh --config configs/sft_smoke.yaml --data data/sft/smoke_train.jsonl --output-dir "$OUTPUT_ROOT/sft"
fi

if ! $SKIP_DPO; then
  ./run_dpo.sh --config configs/dpo_smoke.yaml --data data/dpo/smoke_train.jsonl --output-dir "$OUTPUT_ROOT/dpo"
fi

if ! $SKIP_GRPO; then
  python scripts/mock_veriscore_server.py --port 42000 >"$OUTPUT_ROOT/mock_veriscore.log" 2>&1 &
  MOCK_PID=$!
  sleep 2
  ./start_training_wray_ray_multinode.sh --config configs/grpo_smoke.yaml --data data/grpo/smoke_train.jsonl --output-dir "$OUTPUT_ROOT/grpo" --restart-ray
fi
