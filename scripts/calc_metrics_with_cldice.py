"""
Calculate metrics (Dice + clDice) between predictions and ground truth.

Includes custom implementation of clDice for newer scikit-image versions.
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


def skeletonize_3d(image):
    """3D skeletonization using slice-by-slice 2D skeletonization."""
    from skimage.morphology import skeletonize
    skeleton = np.zeros_like(image, dtype=bool)
    for z in range(image.shape[0]):
        skeleton[z] = skeletonize(image[z])
    return skeleton


def calculate_dice(pred, gt):
    """Calculate Dice score."""
    pred_binary = (pred > 0).astype(np.uint8)
    gt_binary = (gt > 0).astype(np.uint8)

    intersection = np.sum(pred_binary & gt_binary)
    union = np.sum(pred_binary) + np.sum(gt_binary)

    if union == 0:
        return 0.0

    return (2.0 * intersection) / union


def calculate_cldice(pred, gt):
    """
    Calculate clDice score.

    Adapted from: https://github.com/jocpae/clDice
    """
    pred_binary = (pred > 0).astype(np.uint8)
    gt_binary = (gt > 0).astype(np.uint8)

    # Skeletonize GT
    gt_skeleton = skeletonize_3d(gt_binary)

    # Calculate clDice
    def cl_score(v, s):
        if s.sum() == 0:
            return 0.0
        return np.sum(v * s) / np.sum(s)

    tprec = cl_score(pred_binary, gt_skeleton)
    tsens = cl_score(gt_binary, skeletonize_3d(pred_binary))

    if tprec + tsens == 0:
        return 0.0

    return 2 * tprec * tsens / (tprec + tsens + np.finfo(float).eps)


def main():
    parser = argparse.ArgumentParser(description="Calculate Dice and clDice metrics")
    parser.add_argument("--pred_dir", required=True, help="Directory containing prediction files")
    parser.add_argument("--gt_dir", required=True, help="Directory containing ground truth mask files")
    parser.add_argument("--output", required=True, help="Output JSON file for metrics")

    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)

    # Find prediction files
    pred_files = sorted(pred_dir.glob("*_pred.nii.gz"))

    if not pred_files:
        print(f"ERROR: No prediction files found in {pred_dir}")
        return

    print(f"Found {len(pred_files)} prediction files")

    # Calculate metrics for each file
    metrics = {}

    for pred_file in pred_files:
        # Get corresponding GT file
        stem = pred_file.stem.replace("_pred", "").replace(".nii", "")
        gt_file = gt_dir / f"{stem}.nii.gz"

        if not gt_file.exists():
            print(f"WARNING: GT file not found: {gt_file}")
            continue

        print(f"\nProcessing: {pred_file.name}")
        print(f"  GT: {gt_file.name}")

        # Load data
        pred = load_nifti(pred_file)
        gt = load_nifti(gt_file)

        # Calculate metrics
        dice = calculate_dice(pred, gt)
        cldice = calculate_cldice(pred, gt)

        print(f"  Dice: {dice:.4f}")
        print(f"  clDice: {cldice:.4f}")

        metrics[pred_file.stem] = {
            "prediction": str(pred_file),
            "ground_truth": str(gt_file),
            "dice": float(dice),
            "cldice": float(cldice),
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
        cldices = [m["cldice"] for m in metrics.values()]

        print(f"Number of cases: {len(metrics)}")
        print(f"Mean Dice: {np.mean(dices):.4f}")
        print(f"Std Dice: {np.std(dices):.4f}")
        print(f"Mean clDice: {np.mean(cldices):.4f}")
        print(f"Std clDice: {np.std(cldices):.4f}")


if __name__ == "__main__":
    main()
