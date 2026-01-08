#!/usr/bin/env python3
"""
Convert Parquet dataset to JSONL format for SLIME evaluation.

Usage:
    python3 convert_parquet_to_jsonl.py \
        --input /path/to/input.parquet \
        --output /path/to/output.jsonl \
        --prompt-key question \
        --label-key answer
"""

import argparse
import json
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    raise ImportError("Please install pandas: pip install pandas pyarrow")


def convert_parquet_to_jsonl(
    input_path: str,
    output_path: str,
    prompt_key: str = "prompt",
    label_key: str = "label",
    image_key: str = None,
    dry_run: bool = False,
):
    """Convert parquet file to JSONL format."""

    print(f"Reading parquet file: {input_path}")
    df = pd.read_parquet(input_path)

    print(f"Total records: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")

    # Show first record
    if len(df) > 0:
        print("\nFirst record:")
        print(json.dumps(df.iloc[0].to_dict(), indent=2, ensure_ascii=False))

    if dry_run:
        print("\nDry run mode - no output file created.")
        return

    # Convert to JSONL
    output_records = []
    for idx, row in df.iterrows():
        record = {}

        # Map prompt field
        if prompt_key in row:
            record["prompt"] = row[prompt_key]
        else:
            available_keys = df.columns.tolist()
            raise ValueError(
                f"Prompt key '{prompt_key}' not found in dataset. "
                f"Available keys: {available_keys}"
            )

        # Map label field
        if label_key in row:
            record["label"] = row[label_key]
        else:
            available_keys = df.columns.tolist()
            raise ValueError(
                f"Label key '{label_key}' not found in dataset. "
                f"Available keys: {available_keys}"
            )

        # Map image field if specified (for VL models)
        if image_key and image_key in row:
            record["image"] = row[image_key]

        # Keep other fields as metadata
        for col in df.columns:
            if col not in [prompt_key, label_key, image_key]:
                record[col] = row[col]

        output_records.append(record)

    # Write JSONL
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nWriting JSONL file: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for record in output_records:
            # Convert non-serializable types
            serializable_record = {}
            for k, v in record.items():
                if pd.isna(v):
                    serializable_record[k] = None
                elif isinstance(v, (int, float, str, bool, list, dict)):
                    serializable_record[k] = v
                else:
                    serializable_record[k] = str(v)

            f.write(json.dumps(serializable_record, ensure_ascii=False) + '\n')

    print(f"Successfully converted {len(output_records)} records to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Parquet dataset to JSONL format for SLIME evaluation"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input parquet file"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output JSONL file"
    )
    parser.add_argument(
        "--prompt-key",
        type=str,
        default="prompt",
        help="Column name for prompts/questions (default: prompt)"
    )
    parser.add_argument(
        "--label-key",
        type=str,
        default="label",
        help="Column name for labels/answers (default: label)"
    )
    parser.add_argument(
        "--image-key",
        type=str,
        default=None,
        help="Column name for images (for VL models, optional)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show dataset info without creating output file"
    )

    args = parser.parse_args()

    convert_parquet_to_jsonl(
        input_path=args.input,
        output_path=args.output,
        prompt_key=args.prompt_key,
        label_key=args.label_key,
        image_key=args.image_key,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
