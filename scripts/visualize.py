"""
Visualization script for FT-vesselFM results.

This script provides:
1. Multimodal input visualization (Total, Iodine, Calcium)
2. Prediction vs Ground Truth comparison
3. Skull-vessel interaction visualization
4. 3D volume rendering and slice views

Usage:
    # Visualize single prediction
    python scripts/visualize.py \\
        --pred /path/to/pred.nii.gz \\
        --gt /path/to/gt.nii.gz \\
        --total /path/to/total.nii.gz \\
        --calcium /path/to/calcium.nii.gz \\
        --output ./visualization.png

    # Batch visualization
    python scripts/visualize.py \\
        --pred_dir ./predictions \\
        --gt_dir ./ground_truth \\
        --data_dir ./raw_data \\
        --output_dir ./visualizations
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap


def load_nifti(path: str | Path) -> np.ndarray:
    """Load NIfTI image as numpy array."""
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def get_middle_slices(volume: np.ndarray, num_slices: int = 3) -> list[np.ndarray]:
    """Get middle slices from 3D volume."""
    # Get center slice for each axis
    slices = []
    for axis in range(3):
        center_idx = volume.shape[axis] // 2
        if axis == 0:
            slc = volume[center_idx, :, :]
        elif axis == 1:
            slc = volume[:, center_idx, :]
        else:
            slc = volume[:, :, center_idx]
        slices.append(slc)
    return slices


def extract_skull(calcium: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """Extract skull mask from calcium image using threshold."""
    return (calcium > threshold).astype(np.uint8)


def create_comparison_figure(
    pred: np.ndarray,
    gt: np.ndarray,
    total: Optional[np.ndarray] = None,
    iodine: Optional[np.ndarray] = None,
    calcium: Optional[np.ndarray] = None,
    title: str = "Prediction Comparison",
) -> plt.Figure:
    """
    Create a comprehensive comparison figure.

    Layout:
    Row 1: Input modalities (Total, Iodine, Calcium)
    Row 2: Ground Truth, Prediction, Overlap
    Row 3: Skull-vessel interaction
    """
    # Prepare data
    pred_slices = get_middle_slices(pred)
    gt_slices = get_middle_slices(gt)

    num_cols = 5
    num_rows = 3

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, 12))
    fig.suptitle(title, fontsize=16, fontweight="bold")

    # Custom colormap for vessels
    vessel_cmap = LinearSegmentedColormap.from_list(
        "vessel", [(0, 0, 0, 0), (1, 0.5, 0, 1)], N=256
    )
    skull_cmap = LinearSegmentedColormap.from_list(
        "skull", [(0, 0, 0, 0), (0.8, 0.8, 0.8, 0.3)], N=256
    )

    # Row 1: Input modalities
    if total is not None:
        total_slices = get_middle_slices(total)
        for i, (ax, slc) in enumerate(zip(axes[0], total_slices)):
            ax.imshow(slc, cmap="gray")
            ax.set_title(f"Total - {['Z', 'Y', 'X'][i]} slice")
            ax.axis("off")
    else:
        for ax in axes[0]:
            ax.axis("off")

    # Row 2: GT, Pred, Overlap
    axes[1, 0].imshow(gt_slices[0], cmap="gray")
    axes[1, 0].set_title("Ground Truth")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(pred_slices[0], cmap="gray")
    axes[1, 1].set_title("Prediction")
    axes[1, 1].axis("off")

    # Overlap
    overlap = np.zeros((*gt_slices[0].shape, 4))
    overlap[gt_slices[0] > 0] = [0, 1, 0, 0.5]  # Green for GT
    overlap[pred_slices[0] > 0] = [1, 0, 0, 0.5]  # Red for Pred
    overlap[(gt_slices[0] > 0) & (pred_slices[0] > 0)] = [1, 1, 0, 0.7]  # Yellow for overlap
    axes[1, 2].imshow(overlap)
    axes[1, 2].set_title("Overlap (Green=GT, Red=Pred, Yellow=Both)")
    axes[1, 2].axis("off")

    # Difference map
    diff = np.abs(gt_slices[0].astype(float) - pred_slices[0].astype(float))
    im = axes[1, 3].imshow(diff, cmap="hot")
    axes[1, 3].set_title("Absolute Difference")
    axes[1, 3].axis("off")
    plt.colorbar(im, ax=axes[1, 3], fraction=0.046)

    # Error type map
    error_map = np.zeros((*gt_slices[0].shape, 4))
    error_map[(gt_slices[0] > 0) & (pred_slices[0] == 0)] = [1, 0, 0, 1]  # False negative (red)
    error_map[(gt_slices[0] == 0) & (pred_slices[0] > 0)] = [0, 0, 1, 1]  # False positive (blue)
    axes[1, 4].imshow(error_map)
    axes[1, 4].set_title("Errors (Red=FN, Blue=FP)")
    axes[1, 4].axis("off")

    # Row 3: Skull-vessel interaction
    if calcium is not None:
        skull = extract_skull(calcium)
        skull_slices = get_middle_slices(skull)

        # Skull + GT vessels
        axes[2, 0].imshow(skull_slices[0], cmap="gray", alpha=0.5)
        axes[2, 0].imshow(
            gt_slices[0], cmap=vessel_cmap, alpha=0.7 * (gt_slices[0] > 0)
        )
        axes[2, 0].set_title("Skull + GT Vessels")
        axes[2, 0].axis("off")

        # Skull + Pred vessels
        axes[2, 1].imshow(skull_slices[0], cmap="gray", alpha=0.5)
        axes[2, 1].imshow(
            pred_slices[0], cmap=vessel_cmap, alpha=0.7 * (pred_slices[0] > 0)
        )
        axes[2, 1].set_title("Skull + Pred Vessels")
        axes[2, 1].axis("off")

        # Intracranial vessels (vessels inside skull)
        intracranial_mask = (skull_slices[0] == 0) & (gt_slices[0] > 0)
        axes[2, 2].imshow(intracranial_mask, cmap="hot")
        axes[2, 2].set_title("Intracranial Vessels")
        axes[2, 2].axis("off")

        # Peri-skull vessels (vessels touching/inside skull boundary)
        from scipy.ndimage import binary_dilation

        skull_boundary = binary_dilation(skull_slices[0]) ^ skull_slices[0]
        periskull_mask = skull_boundary & (pred_slices[0] > 0)
        axes[2, 3].imshow(periskull_mask, cmap="hot")
        axes[2, 3].set_title("Peri-skull Vessels")
        axes[2, 3].axis("off")

        # Heatmap of vessel density
        from scipy.ndimage import gaussian_filter

        vessel_density = gaussian_filter(pred_slices[0].astype(float), sigma=2)
        im = axes[2, 4].imshow(vessel_density, cmap="hot")
        axes[2, 4].set_title("Vessel Density Heatmap")
        axes[2, 4].axis("off")
        plt.colorbar(im, ax=axes[2, 4], fraction=0.046)
    else:
        for ax in axes[2]:
            ax.axis("off")

    plt.tight_layout()
    return fig


def visualize_single(
    pred_path: str | Path,
    gt_path: str | Path,
    output_path: str | Path,
    total_path: Optional[str | Path] = None,
    iodine_path: Optional[str | Path] = None,
    calcium_path: Optional[str | Path] = None,
    title: str = "Prediction Comparison",
):
    """Visualize a single prediction."""
    print(f"Loading prediction from: {pred_path}")
    pred = load_nifti(pred_path)
    pred = (pred > 0.5).astype(np.uint8)  # Binarize if probability

    print(f"Loading ground truth from: {gt_path}")
    gt = load_nifti(gt_path)
    gt = (gt > 0).astype(np.uint8)

    total = iodine = calcium = None
    if total_path:
        print(f"Loading total from: {total_path}")
        total = load_nifti(total_path)
    if iodine_path:
        print(f"Loading iodine from: {iodine_path}")
        iodine = load_nifti(iodine_path)
    if calcium_path:
        print(f"Loading calcium from: {calcium_path}")
        calcium = load_nifti(calcium_path)

    fig = create_comparison_figure(pred, gt, total, iodine, calcium, title=title)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved visualization to: {output_path}")
    plt.close(fig)


def visualize_batch(
    pred_dir: str | Path,
    gt_dir: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
    pattern: str = "*.nii*",
):
    """Batch visualize predictions."""
    pred_dir = Path(pred_dir)
    gt_dir = Path(gt_dir)
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(pred_dir.glob(pattern))
    print(f"Found {len(pred_files)} prediction files")

    for pred_file in pred_files:
        # Find matching GT
        stem = pred_file.stem.replace("_pred", "").replace("_post", "")
        gt_file = gt_dir / f"{stem}.nii.gz"
        if not gt_file.exists():
            gt_file = gt_dir / f"{stem}.nii"

        if not gt_file.exists():
            print(f"Warning: No GT found for {pred_file.name}, skipping")
            continue

        # Try to find raw modalities
        total_path = data_dir / "with-Ca" / stem / "total_with_Ca_clip.nii.gz"
        calcium_path = data_dir / "with-Ca" / stem / "HAP_with_Ca_clip.nii.gz"
        iodine_path = data_dir / "with-Ca" / stem / "I_with_Ca_clip.nii.gz"

        output_file = output_dir / f"{stem}_comparison.png"

        try:
            visualize_single(
                pred_file,
                gt_file,
                output_file,
                total_path if total_path.exists() else None,
                iodine_path if iodine_path.exists() else None,
                calcium_path if calcium_path.exists() else None,
                title=f"Case: {stem}",
            )
        except Exception as e:
            print(f"Error processing {pred_file.name}: {e}")


def main():
    ap = argparse.ArgumentParser(
        description="Visualize FT-vesselFM predictions with multimodal inputs"
    )

    # Single prediction mode
    ap.add_argument("--pred", help="Prediction NIfTI file")
    ap.add_argument("--gt", help="Ground truth NIfTI file")
    ap.add_argument("--total", help="Total modality NIfTI file")
    ap.add_argument("--iodine", help="Iodine modality NIfTI file")
    ap.add_argument("--calcium", help="Calcium modality NIfTI file")
    ap.add_argument("--output", default="visualization.png", help="Output image path")

    # Batch mode
    ap.add_argument("--pred_dir", help="Prediction directory")
    ap.add_argument("--gt_dir", help="Ground truth directory")
    ap.add_argument("--data_dir", help="Raw data directory (for modalities)")
    ap.add_argument("--output_dir", help="Output directory for batch mode")

    args = ap.parse_args()

    # Batch mode
    if args.pred_dir:
        if not (args.gt_dir and args.data_dir and args.output_dir):
            ap.error("--gt_dir, --data_dir, and --output_dir required for batch mode")
        visualize_batch(args.pred_dir, args.gt_dir, args.data_dir, args.output_dir)

    # Single prediction mode
    elif args.pred:
        if not args.gt:
            ap.error("--gt required when using --pred")
        visualize_single(
            args.pred,
            args.gt,
            args.output,
            args.total,
            args.iodine,
            args.calcium,
        )
    else:
        ap.error("Either --pred or --pred_dir must be specified")


if __name__ == "__main__":
    main()
