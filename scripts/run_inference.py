#!/usr/bin/env python3
"""
Batch inference script for FT-vesselFM checkpoints.

Runs inference on test set and computes Dice/clDice metrics.
"""

import os
import sys
import subprocess
from pathlib import Path
import json

# Paths
SCRIPT_DIR = Path(__file__).parent
TEST_DATA = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/Dataset/intracranial/test"
CHECKPOINT_DIR = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/checkpoints/vesselfm/finetune_1shot_intracranial_ft_intracranial_1"
OUTPUT_DIR = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_intracranial_1shot"

# Best checkpoint (highest validation Dice)
BEST_CKPT = f"{CHECKPOINT_DIR}/finetune_1shot_intracranial_ft_intracranial_1_step:100_val_DiceMetric:0.22.ckpt"

print("="*80)
print("FT-vesselFM Batch Inference")
print("="*80)
print(f"\nCheckpoint: {BEST_CKPT}")
print(f"Test data: {TEST_DATA}")
print(f"Output dir: {OUTPUT_DIR}\n")

# Step 1: Create output directories
pred_dir = Path(OUTPUT_DIR) / "predictions"
pred_dir.mkdir(parents=True, exist_ok=True)
print(f"✓ Created output directory: {pred_dir}")

# Step 2: Run inference on all test cases
test_cases = sorted(Path(TEST_DATA).iterdir())
print(f"\n{'='*80}")
print(f"Found {len(test_cases)} test cases")
print(f"{'='*80}\n")

for i, case_dir in enumerate(test_cases, 1):
    case_name = case_dir.name
    print(f"[{i}/{len(test_cases)}] Processing: {case_name}")

    # Find image and mask files
    img_files = list(case_dir.glob("*img*"))
    mask_files = list(case_dir.glob("*mask*"))

    if not img_files:
        print(f"  ⚠ No image file found, skipping")
        continue

    if not mask_files:
        print(f"  ⚠ No mask file found, skipping")
        continue

    img_path = img_files[0]
    mask_path = mask_files[0]

    print(f"  Image: {img_path.name}")
    print(f"  Mask: {mask_path.name}")

    # Run inference
    output_path = pred_dir / f"{case_name}_pred.nii.gz"

    cmd = [
        sys.executable,
        "scripts/infer_single.py",
        "--ckpt", BEST_CKPT,
        "--image", str(img_path),
        "--mask", str(mask_path),
        "--output", str(output_path)
    ]

    print(f"  Command: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"  ✓ Inference complete")
        # Extract metrics from output
        for line in result.stdout.split('\n'):
            if 'Dice:' in line or 'clDice:' in line:
                print(f"    {line.strip()}")
    else:
        print(f"  ✗ Inference failed")
        print(f"    Error: {result.stderr}")

    print()

# Step 3: Calculate metrics
print(f"\n{'='*80}")
print("Calculating Metrics (Dice + clDice)")
print(f"{'='*80}\n")

metrics_cmd = [
    sys.executable,
    "scripts/calc_metrics_with_cldice.py",
    "--pred_dir", str(pred_dir),
    "--gt_dir", TEST_DATA,
    "--output", str(Path(OUTPUT_DIR) / "metrics.json")
]

print(f"Command: {' '.join(metrics_cmd)}\n")

result = subprocess.run(metrics_cmd)

print(f"\n{'='*80}")
print(f"✓ All done! Results saved to: {OUTPUT_DIR}")
print(f"{'='*80}")
