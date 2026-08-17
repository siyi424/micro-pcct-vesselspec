#!/usr/bin/env python3
"""
infer_tta.py — vesselFM 多通道模型的镜像 TTA 推理（与 nnU-Net 的 mirroring TTA 对齐口径）

8 个翻转组合（3 个空间轴）分别推理，sigmoid 概率平均后阈值 0.5。
复用 infer_single_multichannel.py 的模型加载与图像预处理（ScaleIntensityRangePercentiles 1/99）。

用法：
    python scripts/infer_tta.py --ckpt <ckpt> --images_dir <dir> --output <pred.nii.gz> \
        --num_channels 3 [--device cuda:0]
"""

import argparse
import itertools
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import nibabel as nib
import numpy as np
import torch
from monai.inferers import SlidingWindowInfererAdapt

from infer_single_multichannel import (
    BlankSkipModelWrapper,
    load_model_from_checkpoint,
    load_multi_channel_image,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--num_channels", type=int, required=True, choices=[2, 3])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_model_from_checkpoint(args.ckpt, args.num_channels, device)
    wrapped = BlankSkipModelWrapper(model, blank_threshold=0.05)
    wrapped.eval().to(device)

    image = load_multi_channel_image(Path(args.images_dir), args.num_channels).unsqueeze(0).to(device)
    logger.info(f"Image: {tuple(image.shape)}")

    inferer = SlidingWindowInfererAdapt(
        roi_size=[128, 128, 128], sw_batch_size=2, overlap=0.25,
        mode="gaussian", sigma_scale=0.125, padding_mode="replicate",
    )

    # 8 个翻转组合（轴 2,3,4 = D,H,W）
    prob_sum = None
    with torch.no_grad():
        for flips in itertools.product([False, True], repeat=3):
            axes = [i + 2 for i, f in enumerate(flips) if f]
            x = torch.flip(image, axes) if axes else image
            logits = inferer(x, wrapped)
            p = torch.sigmoid(logits)
            if axes:
                p = torch.flip(p, axes)
            prob_sum = p if prob_sum is None else prob_sum + p
            logger.info(f"TTA flip {axes if axes else 'none'} done")
    prob = (prob_sum / 8.0)
    pred_array = (prob > 0.5).squeeze().cpu().numpy().astype(np.uint8)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    first_ch = Path(args.images_dir) / "total.nii.gz"
    affine = nib.load(str(first_ch)).affine
    nib.save(nib.Nifti1Image(pred_array, affine), str(out))
    logger.info(f"Saved: {out}")


if __name__ == "__main__":
    main()
