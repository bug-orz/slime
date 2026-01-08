#!/bin/bash

# MMK12 Evaluation Script for Qwen2.5-VL-7B-Instruct
# This script evaluates the model on MMK12-RL-test dataset using math reward model

# Clean up any stale processes from a previous run
pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python

set -ex

# Prevent ray from buffering stdout/stderr
export PYTHONBUFFERED=16

# Detect NVLink
NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

# Paths configuration
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
source "${REPO_ROOT}/scripts/models/qwen2.5-vl-7B.sh"

# Dataset paths
MODEL_PATH=/mnt/data/yyh/models/Qwen2.5-VL-7B-Instruct
EVAL_DATA_PATH=/mnt/data/yyh/datasets/mmk12/MMK12-RL-test.jsonl
EVAL_CONFIG_PATH="${SCRIPT_DIR}/mmk12_eval.yaml"

# Checkpoint and save paths
CKPT_ARGS=(
   --hf-checkpoint ${MODEL_PATH}
   # If you want to save/load checkpoints, uncomment and configure:
   # --ref-load /path/to/reference_model_torch_dist
   # --load /path/to/checkpoint_dir
   # --save /path/to/save_dir
   # --save-interval 20
)

# Evaluation configuration
EVAL_ARGS=(
   --eval-interval 1          # Run evaluation every 1 rollout (for eval-only mode)
   --eval-config "${EVAL_CONFIG_PATH}"
   --skip-eval-before-train   # Skip initial eval before training (can be removed if needed)
)

# Rollout configuration (for eval-only, we use minimal rollouts)
ROLLOUT_ARGS=(
   --prompt-data ${EVAL_DATA_PATH}
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rm-type math
   --num-rollout 1            # Minimal rollouts for eval-only mode
   --rollout-batch-size 8
   --n-samples-per-prompt 1
   --rollout-max-response-len 8192
   --rollout-temperature 0.6
   --global-batch-size 8
)

# Performance and parallelism configuration
PERF_ARGS=(
   --tensor-model-parallel-size 1    # Adjust based on your GPU count
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   # Memory optimization
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   # Batch size configuration
   --use-dynamic-batch-size
   --max-tokens-per-gpu 4096
)

# SGLang configuration
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1   # GPUs per SGLang engine
   --sglang-mem-fraction-static 0.85  # Memory fraction for inference
   # --sglang-context-length 32768    # Uncomment to override max context length
)

# WandB logging (optional)
WANDB_ARGS=(
   # Uncomment to enable WandB logging:
   # --use-wandb
   # --wandb-project mmk12-eval
   # --wandb-group qwen2.5-vl-7b
   # --wandb-key ${WANDB_KEY}
)

# Optimizer configuration (minimal for eval-only mode)
OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

# GRPO configuration (required even for eval-only)
GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

# Miscellaneous arguments
MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # Use flash attention if available
   --attention-backend flash
)

# Launch Ray cluster
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
NUM_GPUS=${NUM_GPUS:-8}  # Adjust based on your available GPUs

ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${NUM_GPUS} \
   --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

# Build runtime environment
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

# Submit Ray job
ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${REPO_ROOT}/train.py" \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node ${NUM_GPUS} \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   ${WANDB_ARGS[@]}
