#!/usr/bin/env python3
"""
Inference script for FT-vesselFM finetuned checkpoints.

Performs inference on inference data and calculates metrics (Dice + clDice).
"""

import argparse
import logging
import re
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_best_checkpoint(ckpt_dir: Path):
    """Get the checkpoint with highest validation Dice from checkpoint directory."""
    ckpt_files = list(ckpt_dir.glob("*.ckpt"))
    if not ckpt_files:
        return None

    best_ckpt = None
    best_dice = -1

    for ckpt_path in ckpt_files:
        # Extract Dice value from filename: "..._val_DiceMetric:0.22.ckpt"
        match = re.search(r'val_DiceMetric:([0-9]+\.[0-9]+)', ckpt_path.name)
        if match:
            dice = float(match.group(1))
            if dice > best_dice:
                best_dice = dice
                best_ckpt = ckpt_path

    # If no step checkpoint found with Dice in name, return the latest step checkpoint
    if best_ckpt is None:
        step_ckpts = [f for f in ckpt_files if "step" in f.name and "last" not in f.name]
        if step_ckpts:
            # Sort by step number
            step_ckpts.sort(key=lambda x: int(re.search(r'step:(\d+)', x.name).group(1)))
            best_ckpt = step_ckpts[-1]

    return best_ckpt


def main():
    parser = argparse.ArgumentParser(description="Run inference and calculate metrics")
    parser.add_argument("--data_type", type=str, required=True, choices=["intracranial", "fullvessel"],
                        help="Data type: intracranial or fullvessel")
    parser.add_argument("--shot", type=str, required=True,
                        help="Shot setting: 1, 3, 5, or full")
    parser.add_argument("--use_last", action="store_true",
                        help="Use last checkpoint instead of best (default: use best)")

    args = parser.parse_args()

    # Paths
    infer_base = Path("/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm")
    infer_dir = infer_base / f"infer_{args.data_type}"
    images_dir = infer_dir / "images"
    masks_dir = infer_dir / "masks"

    # Checkpoint path (corrected: removed duplicate vesselfm/)
    ckpt_base = Path("/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/checkpoints/vesselfm")
    # Match the run_name format from finetune_pcct.py: finetune_{shots_str}_{dataset_name}_{cfg.run_name}
    # where shots_str is "full" for full shot, or "1shot", "3shot", etc. for few-shot
    if args.shot == "full":
        shots_str = "full"
    else:
        shots_str = f"{args.shot}shot"
    exp_name = f"finetune_{shots_str}_{args.data_type}_ft_{args.data_type}_{args.shot}"
    ckpt_dir = ckpt_base / exp_name

    if not ckpt_dir.exists():
        logger.error(f"Checkpoint directory not found: {ckpt_dir}")
        return

    if args.use_last:
        # Use last-v1 checkpoint
        last_v1 = ckpt_dir / f"{exp_name}_last.ckpt"
        if not last_v1.exists():
            logger.error(f"Last checkpoint not found: {last_v1}")
            return
        best_ckpt = last_v1
        logger.info(f"Using last checkpoint: {best_ckpt}")
    else:
        # Use best checkpoint (highest validation Dice) - default
        best_ckpt = get_best_checkpoint(ckpt_dir)
        if best_ckpt is None:
            logger.error(f"No valid checkpoint found in {ckpt_dir}")
            return
        logger.info(f"Using best checkpoint: {best_ckpt}")

    # Output directory
    output_dir = infer_dir / f"predictions_{args.shot}shot"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print(f"FT-vesselFM Inference and Metrics")
    print("="*80)
    print(f"\nData type: {args.data_type}")
    print(f"Shot: {args.shot}")
    print(f"\nCheckpoint: {best_ckpt}")
    print(f"Images: {images_dir}")
    print(f"Masks: {masks_dir}")
    print(f"Output: {output_dir}\n")

    # Get all image files
    image_files = sorted(images_dir.glob("*.nii.gz"))

    if not image_files:
        logger.error(f"No image files found in {images_dir}")
        return

    print(f"Found {len(image_files)} images to process")
    print(f"{'='*80}\n")

    # Step 1: Run inference for each image
    print("Step 1: Running inference...")
    print(f"{'='*80}\n")

    for i, img_path in enumerate(image_files, 1):
        case_name = img_path.stem.replace('.nii', '')  # e.g., "pt-4d"
        print(f"[{i}/{len(image_files)}] Processing: {case_name}")

        # Find corresponding mask (try both .nii and .nii.gz)
        mask_path = masks_dir / f"{case_name}.nii.gz"
        if not mask_path.exists():
            mask_path = masks_dir / f"{case_name}.nii"
        if not mask_path.exists():
            logger.warning(f"  Mask not found: {case_name}.nii[.gz], skipping")
            continue

        # Output prediction path
        pred_path = output_dir / f"{case_name}_pred.nii.gz"

        # Run inference
        cmd = [
            sys.executable,
            "scripts/infer_single.py",
            "--ckpt", str(best_ckpt),
            "--image", str(img_path),
            "--mask", str(mask_path),
            "--output", str(pred_path)
        ]

        print(f"  Command: {' '.join(cmd)}")

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            # Extract and print metrics
            for line in result.stdout.split('\n'):
                if 'Dice:' in line or 'clDice:' in line:
                    print(f"  {line.strip()}")
            print(f"  ✓ Saved: {pred_path.name}")
        else:
            logger.error(f"  ✗ Inference failed")
            logger.error(f"  Error: {result.stderr}")

        print()

    # Step 2: Calculate metrics using calc_metrics_with_cldice.py
    print(f"\n{'='*80}")
    print("Step 2: Calculating metrics (Dice + clDice)...")
    print(f"{'='*80}\n")

    metrics_cmd = [
        sys.executable,
        "scripts/calc_metrics_with_cldice.py",
        "--pred_dir", str(output_dir),
        "--gt_dir", str(masks_dir),
        "--output", str(infer_dir / f"metrics_{args.shot}shot.json")
    ]

    print(f"Command: {' '.join(metrics_cmd)}\n")

    result = subprocess.run(metrics_cmd)

    if result.returncode == 0:
        print(f"\n{'='*80}")
        print(f"✓ Complete!")
        print(f"{'='*80}")
        print(f"\nResults saved to:")
        print(f"  Predictions: {output_dir}")
        print(f"  Metrics: {infer_dir / f'metrics_{args.shot}shot.json'}")
    else:
        logger.error("Metrics calculation failed")


if __name__ == "__main__":
    main()
