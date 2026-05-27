# Factual Reasoning Fairseq2 Runs

This repository wires `facebook/factual_reasoning` into a fairseq2 training workflow:

1. SFT with `fairseq2 lm instruction_finetune`.
2. DPO with `fairseq2 lm preference_finetune`.
3. GRPO with `fairseq2 lm online_finetune` and VeriScore rewards.

The scripts are designed to run from an existing interactive SLURM allocation. Start compute with `salloc ...`, then invoke the scripts directly. They do not submit `sbatch` jobs.

## Environment

Install with the `install_env.sh`

Activate using
```bash
source env/bin/activate
```

## Data Preparation

```bash
python scripts/prepare_data.py --max-examples 1000 --output-dir data
```
Expected JSONL schemas:

- SFT `generic_instruction`: `src`, `tgt`.
- DPO `generic_preference`: `src`, `tgt_chosen`, `tgt_rejected`.
- GRPO `prompt_dataset`: `src`, `question`; `question` is preserved through `dataset.extras.keep_jsonl_keys` for VeriScore.

## SFT

```bash
cd /storage/home/kulikov/code/factual_reasoning
./run_sft.sh \
  --config configs/sft.yaml \
  --data data/sft/train.jsonl \
  --output-dir /checkpoint/$USER/factual_reasoning/sft_run
```

`/storage/home/kulikov/code/factual_reasoning/start_sft_training.sh` delegates to `/storage/home/kulikov/code/factual_reasoning/run_sft.sh` for compatibility.

## DPO

Point DPO at the SFT checkpoint directory and model names expected by the fairseq2 asset registry:

```bash
cd /storage/home/kulikov/code/factual_reasoning
./run_dpo.sh \
  --config configs/dpo.yaml \
  --data data/dpo/ \
  --checkpoint-dir /checkpoint/$USER/factual_reasoning/sft_run/checkpoints \
  --model-name checkpoint_step_94 \
  --reference-model-name checkpoint_step_94 \
  --output-dir /checkpoint/$USER/factual_reasoning/dpo_run
```

## GRPO

GRPO uses Ray and vLLM actors. Run it inside an existing allocation with enough nodes for training plus Ray/vLLM. The launcher uses the last allocated nodes for Ray and the remaining nodes for fairseq2 training.

```bash
cd /storage/home/kulikov/code/factual_reasoning
./start_training_wray_ray_multinode.sh \
  --config configs/grpo.yaml \
  --data data/grpo/ \
  --output-dir /checkpoint/$USER/factual_reasoning/grpo_run \
  --restart-ray \
  --num-ray-nodes 1
```

Optional overrides:

- `--model-path PATH` updates the policy and reference vLLM actor model paths.
- `--tokenizer PATH` updates the reward tokenizer and policy/reference actor tokenizers.
- Arguments after `--` are forwarded to `fairseq2 lm online_finetune`.

`/storage/home/kulikov/code/factual_reasoning/run_grpo.sh` is a thin alias for `/storage/home/kulikov/code/factual_reasoning/start_training_wray_ray_multinode.sh`.

## VeriScore

Production GRPO uses `criterion.config.reward.name=veriscore_reward` and posts to `criterion.config.reward.config.veriscore_server_addr`. The real VeriScore server depends on ScalableVeriScore and Serper-backed search. Ensure that service is reachable from the training nodes before launching production GRPO.

For smoke tests, `/storage/home/kulikov/code/factual_reasoning/scripts/mock_veriscore_server.py` returns deterministic `n_supported` and `n_all_claims` values. This validates fairseq2/Ray/reward plumbing only; it does not validate reward quality.

## Smoke Tests

Prepare tiny data and run SFT/DPO smoke stages:

```bash
cd /storage/home/kulikov/code/factual_reasoning
./run_smoke_test.sh --skip-grpo
```

Run GRPO smoke separately inside an interactive allocation with Ray/vLLM resources:

```bash
cd /storage/home/kulikov/code/factual_reasoning
./run_smoke_test.sh --skip-sft --skip-dpo
```

The GRPO smoke path starts the mock VeriScore server on `http://127.0.0.1:42000/veriscore`, uses `/storage/home/kulikov/code/factual_reasoning/configs/grpo_smoke.yaml`, and calls `/storage/home/kulikov/code/factual_reasoning/start_training_wray_ray_multinode.sh` so it exercises the same Ray orchestration as production.

## Troubleshooting

- Missing `datasets`: activate `/storage/home/kulikov/code/factual_reasoning/env` and install `datasets` before running `/storage/home/kulikov/code/factual_reasoning/scripts/prepare_data.py`.
- Missing model paths: pass `--model-path` and `--tokenizer` to the GRPO launcher or override fairseq2 config keys after `--`.
- Stale entrypoint errors: use `fairseq2 lm online_finetune`; the old `online_finetune_game` name is not used by these scripts.
- Ray connectivity: use `--restart-ray`, verify allocated node DNS resolution, and check `ray status --address HOST:PORT`.
- VeriScore unreachable: confirm `criterion.config.reward.config.veriscore_server_addr` is reachable from training nodes; use the mock server only for smoke wiring tests.
