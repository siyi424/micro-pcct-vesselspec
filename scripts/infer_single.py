#!/usr/bin/env python3
"""
Inference script for FT-vesselFM fine-tuned checkpoints.

Works with PyTorch Lightning checkpoints and calculates Dice + clDice metrics.
"""

import argparse
import logging
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from monai.inferers import SlidingWindowInfererAdapt
from monai.transforms import Compose, LoadImage, ScaleIntensityRangePercentiles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BlankSkipModelWrapper(nn.Module):
    """Model wrapper that skips blank patches to speed up inference."""

    def __init__(self, model, blank_threshold=0.02):
        super().__init__()
        self.model = model
        self.blank_threshold = blank_threshold
        self.skipped_count = 0
        self.processed_count = 0

    def forward(self, x):
        """Check if input patch is blank, skip inference if so."""
        # Check if patch is blank (mean value < threshold, more robust to noise)
        if x.mean() < self.blank_threshold:
            self.skipped_count += 1
            # Return zeros prediction (same shape as model output)
            return torch.zeros_like(x)

        self.processed_count += 1
        return self.model(x)

    def reset_counts(self):
        """Reset skip/processed counters."""
        self.skipped_count = 0
        self.processed_count = 0

    def get_stats(self):
        """Get statistics about skipped patches."""
        total = self.skipped_count + self.processed_count
        skip_ratio = self.skipped_count / total if total > 0 else 0
        return {
            "total": total,
            "skipped": self.skipped_count,
            "processed": self.processed_count,
            "skip_ratio": skip_ratio
        }


def skeletonize_3d(image):
    """3D skeletonization using slice-by-slice 2D skeletonization."""
    from skimage.morphology import skeletonize
    skeleton = np.zeros_like(image, dtype=bool)
    for z in range(image.shape[0]):
        if image[z].sum() > 0:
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


def load_model_from_checkpoint(ckpt_path, device):
    """Load model from PyTorch Lightning checkpoint."""
    logger.info(f"Loading checkpoint from {ckpt_path}")

    # Load Lightning checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)

    # Extract state_dict (Lightning checkpoints have 'state_dict' key)
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
        # Remove Lightning module prefixes (e.g., 'model.', 'val_test_model.model.')
        new_state_dict = {}
        for k, v in state_dict.items():
            # Handle 'val_test_model.model.' prefix (from validation test wrapper)
            if k.startswith('val_test_model.model.'):
                new_state_dict[k[21:]] = v  # Remove 'val_test_model.model.' prefix
            # Handle 'model.' prefix (standard Lightning)
            elif k.startswith('model.'):
                new_state_dict[k[6:]] = v  # Remove 'model.' prefix
            else:
                new_state_dict[k] = v
    else:
        # Assume it's a raw state_dict
        new_state_dict = ckpt

    # Create model (DynUNet with same architecture as training)
    from monai.networks.nets import DynUNet

    model = DynUNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
        kernel_size=[[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]],
        upsample_kernel_size=[[2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
        filters=[32, 64, 128, 256, 320, 320],
        res_block=True,
    )

    # Load weights
    model.load_state_dict(new_state_dict, strict=True)
    model.to(device)
    model.eval()

    logger.info("Model loaded successfully")
    return model


def get_transforms():
    """Get preprocessing transforms."""
    return Compose([
        LoadImage(image_only=True, ensure_channel_first=True),
        ScaleIntensityRangePercentiles(lower=1, upper=99, b_min=0, b_max=1),
    ])


def run_inference(model, image_path, output_path, device):
    """Run inference on a single image with blank patch skipping."""
    logger.info(f"Processing: {image_path.name}")

    # Wrap model with blank patch skipping
    wrapped_model = BlankSkipModelWrapper(model, blank_threshold=0.05)
    wrapped_model.eval()
    wrapped_model.to(device)

    # Load and preprocess image
    transforms = get_transforms()
    image = transforms(image_path)
    logger.info(f"Image shape after loading: {image.shape}")

    # Add batch dimension if needed
    if image.ndim == 4:  # (C, D, H, W) or (C, H, W, D)
        image = image.unsqueeze(0)  # Add batch dimension
    elif image.ndim == 3:  # (C, H, W)
        image = image.unsqueeze(0)  # Add batch dimension

    image = image.to(device)
    logger.info(f"Image shape for inference: {image.shape}")

    # Determine spatial dimensions
    spatial_dims = image.ndim - 2  # Subtract batch and channel dimensions
    logger.info(f"Spatial dimensions: {spatial_dims}")

    # Set roi_size based on spatial dimensions
    if spatial_dims == 3:
        roi_size = [128, 128, 128]
    elif spatial_dims == 2:
        roi_size = [128, 128]
    else:
        raise ValueError(f"Unsupported spatial dimensions: {spatial_dims}")

    # Sliding window inference with wrapped model
    inferer = SlidingWindowInfererAdapt(
        roi_size=roi_size,
        sw_batch_size=2,
        overlap=0.25,  # 32/128 = 0.25
        mode="gaussian",
        sigma_scale=0.125,
        padding_mode="replicate"
    )

    with torch.no_grad():
        # Reset counters
        wrapped_model.reset_counts()

        # Run inference
        logits = inferer(image, wrapped_model)
        pred = torch.sigmoid(logits)

        # Print statistics
        stats = wrapped_model.get_stats()
        logger.info(f"Patches: {stats['processed']} processed, {stats['skipped']} skipped "
                   f"({stats['skip_ratio']*100:.1f}%)")

        # Threshold
        pred_thresh = (pred > 0.5).cpu().numpy().astype(np.uint8)

    # Save prediction
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Squeeze batch and channel dimensions, then save
    pred_array = pred_thresh.squeeze()

    # Load original image to get affine
    original_nii = nib.load(str(image_path))
    affine = original_nii.affine

    # Save prediction
    pred_nii = nib.Nifti1Image(pred_array.astype(np.uint8), affine)
    nib.save(pred_nii, str(output_path))

    logger.info(f"Saved: {output_path}")
    return pred_array


def calculate_metrics(pred_array, gt_path):
    """Calculate Dice and clDice metrics."""
    # Load ground truth
    gt_nii = nib.load(str(gt_path))
    gt = gt_nii.get_fdata()

    # Calculate metrics
    dice = calculate_dice(pred_array, gt)
    cldice = calculate_cldice(pred_array, gt)

    return {"dice": dice, "cldice": cldice}


def main():
    parser = argparse.ArgumentParser(description="Inference for FT-vesselFM")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--mask", type=str, default=None, help="Path to mask (optional)")
    parser.add_argument("--output", type=str, default=None, help="Path to save prediction")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    args = parser.parse_args()

    # Validate paths
    ckpt_path = Path(args.ckpt)
    image_path = Path(args.image)

    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        sys.exit(1)

    # Set output path
    if args.output is None:
        output_path = image_path.parent / f"{image_path.stem}_pred.nii.gz"
    else:
        output_path = Path(args.output)

    # Set device
    device = args.device if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load model
    model = load_model_from_checkpoint(ckpt_path, device)

    # Run inference
    pred_array = run_inference(model, image_path, output_path, device)

    # Calculate metrics if mask provided
    if args.mask:
        mask_path = Path(args.mask)
        if mask_path.exists():
            metrics = calculate_metrics(pred_array.squeeze(), mask_path)
            logger.info(f"Dice: {metrics['dice']:.4f}")
            logger.info(f"clDice: {metrics['cldice']:.4f}")


if __name__ == "__main__":
    main()
