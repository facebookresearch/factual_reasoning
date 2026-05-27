#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="configs/grpo.yaml"
DATA="data/grpo/"
OUTPUT_ROOT="${ROOT_DIR}/outputs/grpo"
RESTART_RAY=false
NUM_RAY_NODES=""
RAY_PORT="${RAY_PORT:-58947}"
USER_CPUS_PER_TASK="${USER_CPUS_PER_TASK:-8}"
MODEL_PATH=""
TOKENIZER_PATH=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./start_training_wray_ray_multinode.sh [--config PATH] [--data PATH] [--output-dir PATH]
       [--restart-ray] [--num-ray-nodes N] [--model-path PATH] [--tokenizer PATH]
       [-- EXTRA_FAIRSEQ_ARGS...]

Run fairseq2 GRPO from an existing salloc allocation. The last allocated nodes are used
for Ray/vLLM actors, and the remaining nodes run fairseq2 lm online_finetune.
Uses FAIRSEQ2_USER_ASSET_DIR=$ROOT_DIR/assets by default for local Llama cards.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --output-dir) OUTPUT_ROOT="$2"; shift 2 ;;
    --restart-ray) RESTART_RAY=true; shift ;;
    --num-ray-nodes) NUM_RAY_NODES="$2"; shift 2 ;;
    --ray-port) RAY_PORT="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --tokenizer) TOKENIZER_PATH="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

cd "$ROOT_DIR"
source env/bin/activate
export FAIRSEQ2_USER_ASSET_DIR="${FAIRSEQ2_USER_ASSET_DIR:-$ROOT_DIR/assets}"

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run this script inside an existing salloc allocation." >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 1; }
[[ -e "$DATA" ]] || { echo "Missing data path: $DATA" >&2; exit 1; }

nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
mapfile -t nodes_array <<< "$nodes"
total_nodes=${#nodes_array[@]}
if [[ -z "$NUM_RAY_NODES" ]]; then
  NUM_RAY_NODES=$((total_nodes > 1 ? total_nodes - 1 : 1))
fi
if (( NUM_RAY_NODES < 1 || NUM_RAY_NODES >= total_nodes )); then
  echo "--num-ray-nodes must be at least 1 and less than allocated node count ($total_nodes)." >&2
  exit 1
fi

ray_head_node=${nodes_array[$((total_nodes - 1))]}
ray_head_ip=$(getent hosts "$ray_head_node" | awk '{print $1; exit}')
if [[ -z "$ray_head_ip" ]]; then
  ray_head_ip=$(ping "$ray_head_node" -c 1 -q 2>&1 | grep -Po "(\d{1,3}\.){3}\d{1,3}" | head -n1)
fi
[[ -n "$ray_head_ip" ]] || { echo "Could not resolve Ray head node IP for $ray_head_node" >&2; exit 1; }

worker_total_num=$((total_nodes - 1))
worker_start_num=$((total_nodes - NUM_RAY_NODES))
ip_head="$ray_head_ip:$RAY_PORT"

if $RESTART_RAY; then
  echo "Stopping Ray on allocated Ray nodes..."
  for ((i = worker_total_num; i >= worker_start_num; i--)); do
    node_i=${nodes_array[$i]}
    ssh "$node_i" 'pkill -9 -f "ray start" || true'
  done
  sleep 5
fi

if timeout 10 ray status --address="$ip_head" >/dev/null 2>&1; then
  echo "Ray head already running at $ip_head"
else
  echo "Starting Ray head at $ray_head_node ($ip_head)"
  srun --nodes=1 --ntasks=1 -w "$ray_head_node" \
    ray start --head --node-ip-address="$ray_head_ip" --port="$RAY_PORT" \
      --num-cpus "$USER_CPUS_PER_TASK" --num-gpus "${SLURM_GPUS_PER_NODE:-0}" --block &
  sleep 15

  for ((i = worker_total_num - 1; i >= worker_start_num; i--)); do
    node_i=${nodes_array[$i]}
    echo "Starting Ray worker at $node_i"
    srun --nodes=1 --ntasks=1 --cpus-per-task="$USER_CPUS_PER_TASK" -w "$node_i" \
      ray start --address "$ip_head" \
        --num-cpus "$USER_CPUS_PER_TASK" --num-gpus "${SLURM_GPUS_PER_NODE:-0}" --block &
    sleep 15
  done
fi

NUM_TRAINING_NODES=$((total_nodes - NUM_RAY_NODES))
NUM_TRAINING_PROCS="${SLURM_NTASKS_PER_NODE:-1}"
CONFIG_NAME="$(basename "$CONFIG")"
CONFIG_NAME="${CONFIG_NAME%.*}"
RUN_NAME="${CONFIG_NAME}/$(date +%Y%m%d-%H%M%S)"
DUMP_DIR="${OUTPUT_ROOT}/run_${RUN_NAME}"
mkdir -p "$DUMP_DIR"

CMD=(fairseq2 lm online_finetune --no-sweep-dir "$DUMP_DIR" --config-file "$CONFIG"
  --config "vllm.ray_cluster_ip_address=$ray_head_ip"
  --config "common.metric_recorders.wandb.run_name=$RUN_NAME"
  --config "dataset.path=$DATA")
[[ -n "$MODEL_PATH" ]] && CMD+=(--config "vllm.ray_actors.0.vllm_engine_args.model=$MODEL_PATH" --config "vllm.ray_actors.1.vllm_engine_args.model=$MODEL_PATH")
[[ -n "$TOKENIZER_PATH" ]] && CMD+=(--config "criterion.config.reward.config.tokenizer=$TOKENIZER_PATH" --config "vllm.ray_actors.0.vllm_engine_args.tokenizer=$TOKENIZER_PATH" --config "vllm.ray_actors.1.vllm_engine_args.tokenizer=$TOKENIZER_PATH")
CMD+=("${EXTRA_ARGS[@]}")

echo "NUM_TRAINING_NODES: $NUM_TRAINING_NODES"
echo "NUM_TRAINING_PROCS: $NUM_TRAINING_PROCS"
exec srun --nodes "$NUM_TRAINING_NODES" --ntasks-per-node "$NUM_TRAINING_PROCS" "${CMD[@]}"
