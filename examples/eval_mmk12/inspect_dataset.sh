#!/bin/bash

# Quick dataset inspection script
# This script helps you understand the structure of your parquet dataset

set -e

PARQUET_FILE=${1:-/mnt/data/yyh/datasets/mmk12/MMK12-RL-test.parquet}

echo "================================================"
echo "Dataset Inspection Tool"
echo "================================================"
echo ""
echo "Inspecting: $PARQUET_FILE"
echo ""

# Check if file exists
if [ ! -f "$PARQUET_FILE" ]; then
    echo "❌ Error: File not found: $PARQUET_FILE"
    echo ""
    echo "Usage: $0 <path_to_parquet_file>"
    exit 1
fi

# Run the conversion script in dry-run mode
python3 ../../scripts/convert_parquet_to_jsonl.py \
    --input "$PARQUET_FILE" \
    --output /tmp/dummy.jsonl \
    --dry-run

echo ""
echo "================================================"
echo "Next Steps:"
echo "================================================"
echo ""
echo "1. Check the 'Columns' output above to identify:"
echo "   - Which column contains the questions/prompts"
echo "   - Which column contains the answers/labels"
echo "   - Which column contains images (if any)"
echo ""
echo "2. Run the conversion with correct field names:"
echo ""
echo "   python3 scripts/convert_parquet_to_jsonl.py \\"
echo "       --input $PARQUET_FILE \\"
echo "       --output /mnt/data/yyh/datasets/mmk12/MMK12-RL-test.jsonl \\"
echo "       --prompt-key <YOUR_QUESTION_COLUMN> \\"
echo "       --label-key <YOUR_ANSWER_COLUMN>"
echo ""
echo "3. Then run the evaluation script:"
echo "   ./examples/eval_mmk12/eval_mmk12.sh"
echo ""
