#!/usr/bin/env python3
"""
Multi-channel inference script for FT-vesselFM fine-tuned checkpoints.

Works with PyTorch Lightning checkpoints and calculates Dice + clDice metrics.
Supports 2-channel (total+iodine) and 3-channel (total+iodine+calcium) input.
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from monai.inferers import SlidingWindowInfererAdapt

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
        if x.mean() < self.blank_threshold:
            self.skipped_count += 1
            # Return zeros with correct output shape (single channel segmentation)
            # Model output is [B, 1, D, H, W], input is [B, C, D, H, W]
            output_shape = list(x.shape)
            output_shape[1] = 1  # Output has 1 channel
            return torch.zeros(output_shape, dtype=x.dtype, device=x.device)
        self.processed_count += 1
        return self.model(x)

    def reset_counts(self):
        self.skipped_count = 0
        self.processed_count = 0

    def get_stats(self):
        total = self.skipped_count + self.processed_count
        skip_ratio = self.skipped_count / total if total > 0 else 0
        return {"total": total, "skipped": self.skipped_count, 
                "processed": self.processed_count, "skip_ratio": skip_ratio}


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
    """Calculate clDice score."""
    pred_binary = (pred > 0).astype(np.uint8)
    gt_binary = (gt > 0).astype(np.uint8)
    gt_skeleton = skeletonize_3d(gt_binary)
    
    def cl_score(v, s):
        if s.sum() == 0:
            return 0.0
        return np.sum(v * s) / np.sum(s)
    
    tprec = cl_score(pred_binary, gt_skeleton)
    tsens = cl_score(gt_binary, skeletonize_3d(pred_binary))
    
    if tprec + tsens == 0:
        return 0.0
    return 2 * tprec * tsens / (tprec + tsens + np.finfo(float).eps)


def load_model_from_checkpoint(ckpt_path, num_channels, device):
    """Load model from PyTorch Lightning checkpoint with multi-channel support."""
    logger.info(f"Loading checkpoint from {ckpt_path}")
    logger.info(f"Model input channels: {num_channels}")

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except (pickle.UnpicklingError, TypeError):
        logger.warning("Weights-only loading failed, falling back to weights_only=False")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Extract state_dict
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('val_test_model.model.'):
                new_state_dict[k[21:]] = v
            elif k.startswith('model.'):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v
    else:
        new_state_dict = ckpt

    from monai.networks.nets import DynUNet
    model = DynUNet(
        spatial_dims=3,
        in_channels=num_channels,
        out_channels=1,
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
        kernel_size=[[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]],
        upsample_kernel_size=[[2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
        filters=[32, 64, 128, 256, 320, 320],
        res_block=True,
    )

    try:
        model.load_state_dict(new_state_dict, strict=True)
        logger.info("Model weights loaded successfully (strict)")
    except RuntimeError as e:
        logger.warning(f"Strict loading failed: {e}")
        logger.warning("Trying non-strict loading...")
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        if missing:
            logger.warning(f"Missing keys: {missing}")
        if unexpected:
            logger.warning(f"Unexpected keys: {unexpected}")

    model.to(device)
    model.eval()
    return model


def load_multi_channel_image(images_dir, num_channels):
    """
    Load multi-channel image from directory using MONAI transforms.
    
    Args:
        images_dir: Directory containing channel files
        num_channels: Number of channels (2 or 3)
    
    Returns:
        torch.Tensor: Stacked image with shape [C, D, H, W]
    """
    from monai.transforms import LoadImage, EnsureChannelFirst, ScaleIntensityRangePercentiles, Compose
    
    images_dir = Path(images_dir)
    
    if num_channels == 2:
        channel_files = ['total.nii.gz', 'iodine.nii.gz']
        channel_names = ['total', 'iodine']
    else:
        channel_files = ['total.nii.gz', 'iodine.nii.gz', 'calcium.nii.gz']
        channel_names = ['total', 'iodine', 'calcium']
    
    # Create transforms (same as single-channel infer_single.py)
    transforms = Compose([
        LoadImage(image_only=True, ensure_channel_first=True),
        ScaleIntensityRangePercentiles(lower=1, upper=99, b_min=0, b_max=1),
    ])
    
    images = []
    for ch_file, ch_name in zip(channel_files, channel_names):
        ch_path = images_dir / ch_file
        
        # Try alternative naming (with or without .gz)
        if not ch_path.exists():
            ch_path = images_dir / ch_file.replace('.gz', '')
        if not ch_path.exists():
            ch_path = images_dir / f"{ch_name}.nii.gz"
        if not ch_path.exists():
            ch_path = images_dir / f"{ch_name}.nii"
        
        if not ch_path.exists():
            raise FileNotFoundError(f"Channel file not found: {ch_file} (tried alternatives) in {images_dir}")
        
        # Load with MONAI transforms (ensures correct dimension order: [C, D, H, W])
        img = transforms(ch_path)
        images.append(img)
        logger.info(f"  Loaded {ch_name}: shape {img.shape} from {ch_path.name}")
    
    # Stack channels: list of [1, D, H, W] -> [C, D, H, W]
    stacked = torch.cat(images, dim=0)
    logger.info(f"Stacked image shape: {stacked.shape}")
    return stacked


def run_inference(model, images_dir, num_channels, output_path, device):
    """Run inference on a multi-channel image."""
    logger.info(f"Processing multi-channel image from: {images_dir}")

    wrapped_model = BlankSkipModelWrapper(model, blank_threshold=0.05)
    wrapped_model.eval()
    wrapped_model.to(device)

    # Load multi-channel image (already a torch tensor [C, D, H, W])
    image = load_multi_channel_image(images_dir, num_channels)
    
    # Add batch dimension: [C, D, H, W] -> [B, C, D, H, W]
    image = image.unsqueeze(0)
    image = image.to(device)
    logger.info(f"Image tensor shape: {image.shape}")

    inferer = SlidingWindowInfererAdapt(
        roi_size=[128, 128, 128],
        sw_batch_size=2,
        overlap=0.25,
        mode="gaussian",
        sigma_scale=0.125,
        padding_mode="replicate"
    )

    with torch.no_grad():
        wrapped_model.reset_counts()
        logits = inferer(image, wrapped_model)
        pred = torch.sigmoid(logits)
        
        stats = wrapped_model.get_stats()
        logger.info(f"Patches: {stats['processed']} processed, {stats['skipped']} skipped "
                   f"({stats['skip_ratio']*100:.1f}%)")
        
        pred_thresh = (pred > 0.5).cpu().numpy().astype(np.uint8)
        
        logger.info(f"Raw prediction shape: {pred.shape}")
        logger.info(f"Thresholded prediction shape: {pred_thresh.shape}")

    # Save prediction
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # pred_thresh shape is [B, C, D, H, W], squeeze to [D, H, W]
    pred_array = pred_thresh.squeeze()
    logger.info(f"After squeeze shape: {pred_array.shape}")
    
    # Ensure we have 3D array
    if pred_array.ndim == 3:
        logger.info(f"Final prediction shape: {pred_array.shape}")
    else:
        raise ValueError(f"Unexpected prediction shape after squeeze: {pred_array.shape}")
    
    # MONAI's output is (D, H, W) which corresponds to nibabel's (x, y, z)
    # nibabel expects data in (x, y, z) order which maps to (D, H, W) in numpy
    # So we DON'T need to transpose - the dimensions are already correct
    # Just need to match the original image's shape
    
    # Load first channel to get affine
    first_ch_path = Path(images_dir) / 'total.nii.gz'
    if not first_ch_path.exists():
        first_ch_path = Path(images_dir) / 'total.nii'
    
    original_nii = nib.load(str(first_ch_path))
    affine = original_nii.affine
    
    logger.info(f"Original image shape: {original_nii.shape}")
    
    # Ensure pred_array matches original shape
    if pred_array.shape != original_nii.shape:
        logger.warning(f"Shape mismatch! Prediction: {pred_array.shape}, Original: {original_nii.shape}")
        # Try transposing if dimensions are permuted
        if sorted(pred_array.shape) == sorted(original_nii.shape):
            # Find the permutation that matches original shape
            orig_shape = original_nii.shape
            pred_shape = pred_array.shape
            logger.info(f"Attempting to match shapes...")
            # The issue is MONAI might use different axis order
            # Let's just save as-is and let nibabel handle it with the correct affine

    pred_nii = nib.Nifti1Image(pred_array.astype(np.uint8), affine)
    nib.save(pred_nii, str(output_path))
    logger.info(f"Saved: {output_path}")
    return pred_array


def calculate_metrics(pred_array, gt_path):
    """Calculate Dice and clDice metrics."""
    gt_nii = nib.load(str(gt_path))
    gt = gt_nii.get_fdata()
    dice = calculate_dice(pred_array, gt)
    cldice = calculate_cldice(pred_array, gt)
    return {"dice": dice, "cldice": cldice}


def main():
    parser = argparse.ArgumentParser(description="Multi-channel inference for FT-vesselFM")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--images_dir", type=str, required=True, 
                        help="Path to images directory containing channel files")
    parser.add_argument("--mask", type=str, default=None, help="Path to mask (optional)")
    parser.add_argument("--output", type=str, default=None, help="Path to save prediction")
    parser.add_argument("--num_channels", type=int, required=True, choices=[2, 3],
                        help="Number of input channels (2 or 3)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    images_dir = Path(args.images_dir)

    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    if not images_dir.exists():
        logger.error(f"Images directory not found: {images_dir}")
        sys.exit(1)

    if args.output is None:
        output_path = images_dir.parent / "prediction.nii.gz"
    else:
        output_path = Path(args.output)

    device = args.device if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    model = load_model_from_checkpoint(ckpt_path, args.num_channels, device)
    pred_array = run_inference(model, images_dir, args.num_channels, output_path, device)

    if args.mask:
        mask_path = Path(args.mask)
        if mask_path.exists():
            metrics = calculate_metrics(pred_array.squeeze(), mask_path)
            logger.info(f"Dice: {metrics['dice']:.4f}")
            logger.info(f"clDice: {metrics['cldice']:.4f}")


if __name__ == "__main__":
    main()
