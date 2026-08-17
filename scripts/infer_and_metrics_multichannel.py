#!/usr/bin/env python3
"""
Inference script for multi-channel FT-vesselFM finetuned checkpoints.

Performs inference on inference data and calculates metrics (Dice + clDice).
Supports 2-channel (total+iodine) and 3-channel (total+iodine+calcium) input.

Expected directory structure (flat):
    infer_2ch/
    ├── images/
    │   ├── total.nii.gz
    │   └── iodine.nii.gz
    └── masks/
        └── pt-4d.nii.gz
"""

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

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
        match = re.search(r'val_DiceMetric:([0-9]+\.[0-9]+)', ckpt_path.name)
        if match:
            dice = float(match.group(1))
            if dice > best_dice:
                best_dice = dice
                best_ckpt = ckpt_path

    if best_ckpt is None:
        step_ckpts = [f for f in ckpt_files if "step" in f.name and "last" not in f.name]
        if step_ckpts:
            step_ckpts.sort(key=lambda x: int(re.search(r'step:(\d+)', x.name).group(1)))
            best_ckpt = step_ckpts[-1]

    return best_ckpt


def main():
    parser = argparse.ArgumentParser(description="Run multi-channel inference and calculate metrics")
    parser.add_argument("--data_type", type=str, required=True, choices=["intracranial", "fullvessel"],
                        help="Data type: intracranial or fullvessel")
    parser.add_argument("--shot", type=str, required=True,
                        help="Shot setting: 1, 3, 5, or full")
    parser.add_argument("--num_channels", type=int, required=True, choices=[2, 3],
                        help="Number of channels: 2 (total+iodine) or 3 (total+iodine+calcium)")
    parser.add_argument("--images_dir", type=str, required=True,
                        help="Path to images directory containing channel files (total.nii.gz, iodine.nii.gz)")
    parser.add_argument("--masks_dir", type=str, required=True,
                        help="Path to masks directory")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="Path to checkpoint file or checkpoint directory")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to output directory for predictions")
    parser.add_argument("--metrics_output", type=str, default=None,
                        help="Path to save metrics JSON (default: output_dir/metrics.json)")
    parser.add_argument("--use_last", action="store_true",
                        help="Use last checkpoint instead of best (only if --ckpt is a directory)")

    args = parser.parse_args()

    # Paths
    images_dir = Path(args.images_dir)
    masks_dir = Path(args.masks_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    channel_suffix = f"{args.num_channels}ch"

    # Get checkpoint
    ckpt_path = Path(args.ckpt)
    if ckpt_path.is_file():
        best_ckpt = ckpt_path
        logger.info(f"Using specified checkpoint file: {best_ckpt}")
    elif ckpt_path.is_dir():
        if args.use_last:
            last_ckpts = list(ckpt_path.glob("*_last.ckpt"))
            if last_ckpts:
                best_ckpt = last_ckpts[0]
            else:
                logger.error(f"No last checkpoint found in {ckpt_path}")
                return
        else:
            best_ckpt = get_best_checkpoint(ckpt_path)
            if best_ckpt is None:
                logger.error(f"No valid checkpoint found in {ckpt_path}")
                return
        logger.info(f"Using checkpoint: {best_ckpt}")
    else:
        logger.error(f"Checkpoint path does not exist: {ckpt_path}")
        return

    print("="*80)
    print(f"FT-vesselFM Multi-Channel Inference and Metrics ({channel_suffix})")
    print("="*80)
    print(f"\nData type: {args.data_type}")
    print(f"Shot: {args.shot}")
    print(f"Channels: {args.num_channels} ({'total+iodine' if args.num_channels == 2 else 'total+iodine+calcium'})")
    print(f"\nCheckpoint: {best_ckpt}")
    print(f"Images: {images_dir}")
    print(f"Masks: {masks_dir}")
    print(f"Output: {output_dir}\n")

    if not images_dir.exists():
        logger.error(f"Images directory not found: {images_dir}")
        return
    if not masks_dir.exists():
        logger.error(f"Masks directory not found: {masks_dir}")
        return

    # Check channel files exist
    required_files = ['total.nii.gz', 'iodine.nii.gz'] if args.num_channels == 2 else \
                     ['total.nii.gz', 'iodine.nii.gz', 'calcium.nii.gz']
    
    for f in required_files:
        fpath = images_dir / f
        if not fpath.exists():
            # Try without .gz
            fpath = images_dir / f.replace('.gz', '')
        if not fpath.exists():
            logger.error(f"Required file not found: {f} in {images_dir}")
            return

    # Get all mask files (to determine which cases to process)
    mask_files = sorted(list(masks_dir.glob("*.nii.gz")) + list(masks_dir.glob("*.nii")))
    
    if not mask_files:
        logger.error(f"No mask files found in {masks_dir}")
        return

    print(f"Found {len(mask_files)} mask(s) to process")
    print(f"{'='*80}\n")

    # Step 1: Run inference for each mask
    print("Step 1: Running multi-channel inference...")
    print(f"{'='*80}\n")

    for mask_file in mask_files:
        mask_name = mask_file.stem.replace('.nii', '')  # e.g., "pt-4d" from "pt-4d.nii.gz"
        pred_path = output_dir / f"{mask_name}_pred.nii.gz"
        
        cmd = [
            sys.executable,
            "scripts/infer_single_multichannel.py",
            "--ckpt", str(best_ckpt),
            "--images_dir", str(images_dir),
            "--mask", str(mask_file),
            "--output", str(pred_path),
            "--num_channels", str(args.num_channels)
        ]

        print(f"[{mask_name}] Running inference...")
        print(f"  Command: {' '.join(cmd)}")

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            print(f"  ✓ Saved: {pred_path.name}")
            for line in result.stdout.split('\n'):
                if 'Dice:' in line or 'clDice:' in line:
                    print(f"  {line.strip()}")
        else:
            logger.error(f"  ✗ Inference failed for {mask_name}")
            logger.error(f"  Error: {result.stderr}")
        print()

    # Step 2: Calculate overall metrics
    print(f"\n{'='*80}")
    print("Step 2: Calculating overall metrics (Dice + clDice)...")
    print(f"{'='*80}\n")

    if args.metrics_output:
        metrics_file = Path(args.metrics_output)
    else:
        metrics_file = output_dir / f"metrics_{args.shot}shot_{channel_suffix}.json"

    metrics_cmd = [
        sys.executable,
        "scripts/calc_metrics_with_cldice.py",
        "--pred_dir", str(output_dir),
        "--gt_dir", str(masks_dir),
        "--output", str(metrics_file)
    ]

    print(f"Command: {' '.join(metrics_cmd)}\n")

    result = subprocess.run(metrics_cmd)

    if result.returncode == 0:
        print(f"\n{'='*80}")
        print(f"✓ Complete!")
        print(f"{'='*80}")
        print(f"\nResults saved to:")
        print(f"  Predictions: {output_dir}")
        print(f"  Metrics: {metrics_file}")
        
        # Also print a summary
        import json
        if metrics_file.exists():
            with open(metrics_file) as f:
                metrics = json.load(f)
            if metrics:
                import numpy as np
                dices = [m["dice"] for m in metrics.values()]
                cldices = [m["cldice"] for m in metrics.values()]
                print(f"\n{'='*80}")
                print("SUMMARY")
                print(f"{'='*80}")
                print(f"Number of cases: {len(metrics)}")
                print(f"Mean Dice: {np.mean(dices):.4f} ± {np.std(dices):.4f}")
                print(f"Mean clDice: {np.mean(cldices):.4f} ± {np.std(cldices):.4f}")
    else:
        logger.error("Metrics calculation failed")


if __name__ == "__main__":
    main()
