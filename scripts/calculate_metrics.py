"""
Calculate metrics between predictions and ground truth.

Usage:
    python scripts/calculate_metrics.py \
        --pred_dir /path/to/predictions \
        --gt_dir /path/to/masks \
        --output metrics.json
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


def load_nifti(path):
    """Load nifti file and return data array."""
    nii = nib.load(path)
    return nii.get_fdata()


def calculate_dice(pred_path, gt_path, threshold=0.5):
    """
    Calculate Dice score between prediction and ground truth.

    Args:
        pred_path: Path to prediction nii.gz file
        gt_path: Path to ground truth nii.gz file
        threshold: Threshold to binarize prediction (default: 0.5)

    Returns:
        Dice score (float)
    """
    # Load predictions and ground truth
    pred = load_nifti(pred_path)
    gt = load_nifti(gt_path)

    # Binarize prediction
    pred_binary = (pred > threshold).astype(np.uint8)
    gt_binary = (gt > 0).astype(np.uint8)

    # Calculate Dice
    intersection = np.sum(pred_binary & gt_binary)
    union = np.sum(pred_binary) + np.sum(gt_binary)

    if union == 0:
        return 0.0

    dice = (2.0 * intersection) / union
    return dice


def main():
    parser = argparse.ArgumentParser(description="Calculate metrics for predictions")
    parser.add_argument("--pred_dir", required=True, help="Directory containing prediction files")
    parser.add_argument("--gt_dir", required=True, help="Directory containing ground truth mask files")
    parser.add_argument("--output", required=True, help="Output JSON file for metrics")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold")
    parser.add_argument("--pattern", default="_pred.nii.gz", help="Pattern to match prediction files")

    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)

    # Find prediction files
    pred_files = sorted(pred_dir.glob(f"*{args.pattern}"))

    if not pred_files:
        print(f"ERROR: No prediction files found in {pred_dir}")
        return

    print(f"Found {len(pred_files)} prediction files")

    # Calculate metrics for each file
    metrics = {}

    for pred_file in pred_files:
        # Get corresponding GT file
        # Handle both naming patterns: pt-4d.nii_pred.nii.gz or pt-4d_pred.nii.gz
        stem = pred_file.stem
        if "_pred" in stem:
            # pt-4d.nii_pred -> pt-4d
            base_name = stem.replace("_pred", "").replace(".nii", "")
        else:
            base_name = stem

        gt_file = gt_dir / f"{base_name}.nii.gz"

        if not gt_file.exists():
            print(f"WARNING: GT file not found for {pred_file.name}: {gt_file}")
            continue

        print(f"\nProcessing: {pred_file.name}")
        print(f"  GT: {gt_file.name}")

        # Calculate Dice
        dice = calculate_dice(pred_file, gt_file, args.threshold)

        print(f"  Dice: {dice:.4f}")
        print(f"  clDice: N/A (requires skeletonize_3d from older scikit-image)")

        metrics[pred_file.stem] = {
            "prediction": str(pred_file),
            "ground_truth": str(gt_file),
            "dice": float(dice),
            "cldice": "N/A",
        }

    # Save metrics to JSON
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✓ Metrics saved to: {output_path}")

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    if metrics:
        dices = [m["dice"] for m in metrics.values()]
        print(f"Number of cases: {len(metrics)}")
        print(f"Mean Dice: {np.mean(dices):.4f}")
        print(f"Std Dice: {np.std(dices):.4f}")
        print(f"Min Dice: {np.min(dices):.4f}")
        print(f"Max Dice: {np.max(dices):.4f}")


if __name__ == "__main__":
    main()
