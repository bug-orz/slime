#!/bin/bash

# MMK12 Evaluation Quickstart Script
# This script guides you through the evaluation process step by step

set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"

echo "================================================"
echo "MMK12 Evaluation Quickstart"
echo "================================================"
echo ""

# Configuration
PARQUET_INPUT="/mnt/data/yyh/datasets/mmk12/MMK12-RL-test.parquet"
JSONL_OUTPUT="/mnt/data/yyh/datasets/mmk12/MMK12-RL-test.jsonl"
MODEL_PATH="/mnt/data/yyh/models/Qwen2.5-VL-7B-Instruct"

echo "Configuration:"
echo "  Model: $MODEL_PATH"
echo "  Dataset: $PARQUET_INPUT"
echo "  Output: $JSONL_OUTPUT"
echo ""

# Step 1: Check dataset
echo "================================================"
echo "Step 1: Inspecting dataset..."
echo "================================================"
echo ""

if [ ! -f "$PARQUET_INPUT" ]; then
    echo "❌ Error: Dataset file not found: $PARQUET_INPUT"
    echo ""
    echo "Please update the PARQUET_INPUT variable in this script."
    exit 1
fi

echo "Running dataset inspection..."
"${SCRIPT_DIR}/inspect_dataset.sh" "$PARQUET_INPUT"

echo ""
read -p "Did you see the dataset structure? Press Enter to continue or Ctrl+C to exit..."

# Step 2: Convert dataset
echo ""
echo "================================================"
echo "Step 2: Converting dataset to JSONL..."
echo "================================================"
echo ""

read -p "Enter the column name for PROMPTS/QUESTIONS (default: prompt): " PROMPT_KEY
PROMPT_KEY=${PROMPT_KEY:-prompt}

read -p "Enter the column name for LABELS/ANSWERS (default: label): " LABEL_KEY
LABEL_KEY=${LABEL_KEY:-label}

read -p "Enter the column name for IMAGES (optional, press Enter to skip): " IMAGE_KEY

if [ -z "$IMAGE_KEY" ]; then
    echo "Converting without image field..."
    python3 "${REPO_ROOT}/scripts/convert_parquet_to_jsonl.py" \
        --input "$PARQUET_INPUT" \
        --output "$JSONL_OUTPUT" \
        --prompt-key "$PROMPT_KEY" \
        --label-key "$LABEL_KEY"
else
    echo "Converting with image field: $IMAGE_KEY"
    python3 "${REPO_ROOT}/scripts/convert_parquet_to_jsonl.py" \
        --input "$PARQUET_INPUT" \
        --output "$JSONL_OUTPUT" \
        --prompt-key "$PROMPT_KEY" \
        --label-key "$LABEL_KEY" \
        --image-key "$IMAGE_KEY"
fi

echo ""
echo "✅ Dataset converted successfully!"
echo ""

# Step 3: Verify conversion
echo "Showing first 2 lines of converted JSONL:"
head -n 2 "$JSONL_OUTPUT" | python3 -m json.tool
echo ""

read -p "Does the data look correct? Press Enter to continue or Ctrl+C to exit..."

# Step 4: Run evaluation
echo ""
echo "================================================"
echo "Step 3: Running evaluation..."
echo "================================================"
echo ""

read -p "How many GPUs do you want to use? (default: 8): " NUM_GPUS
NUM_GPUS=${NUM_GPUS:-8}

export NUM_GPUS

echo "Starting evaluation with $NUM_GPUS GPUs..."
echo ""

cd "$REPO_ROOT"
"${SCRIPT_DIR}/eval_mmk12.sh"

echo ""
echo "================================================"
echo "Evaluation completed!"
echo "================================================"
echo ""
echo "Check the output above for results."
echo "If you enabled WandB, check your dashboard for detailed metrics."
echo ""
