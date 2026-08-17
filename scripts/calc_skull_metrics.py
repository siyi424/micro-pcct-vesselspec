#!/usr/bin/env python3
"""
calc_skull_metrics.py — 颅骨旁 ROI 限定指标（Dice / clDice / TubeDice）

颅骨旁 ROI 定义（用户指定）：with_Ca 全脑区域 − no_Ca 颅内区域
    ROI = (total_with_Ca > -999) & (total_no_Ca <= -999)

做法：pred 与 GT 都与 ROI 相与（ROI 外的预测/真值不计入），再算全图指标——
等价于只在 ROI 内统计 TP/FP/FN。

用法（单 case）：
    python scripts/calc_skull_metrics.py --pred <pred.nii.gz> --gt <gt.nii.gz> \
        --wc <total_with_Ca_clip.nii.gz> --nc <total_no_Ca_clip.nii.gz>
"""

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from calc_tubedice import compute_weight_map, tube_dice


def skeletonize_3d(image):
    from skimage.morphology import skeletonize
    skeleton = np.zeros_like(image, dtype=bool)
    for z in range(image.shape[0]):
        if image[z].sum() > 0:
            skeleton[z] = skeletonize(image[z])
    return skeleton


def dice_score(pred, gt):
    inter = np.sum(pred & gt)
    denom = np.sum(pred) + np.sum(gt)
    return 2.0 * inter / denom if denom > 0 else 0.0


def cldice_score(pred, gt):
    gt_skel = skeletonize_3d(gt)
    def cl_score(v, s):
        return np.sum(v * s) / np.sum(s) if s.sum() > 0 else 0.0
    tprec = cl_score(pred, gt_skel)
    tsens = cl_score(gt, skeletonize_3d(pred))
    return 2 * tprec * tsens / (tprec + tsens + np.finfo(float).eps) if tprec + tsens > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--wc", required=True, help="total_with_Ca_clip.nii.gz")
    ap.add_argument("--nc", required=True, help="total_no_Ca_clip.nii.gz")
    ap.add_argument("--skip-tubedice", action="store_true", help="跳过 TubeDice（慢）")
    args = ap.parse_args()

    wc = np.asanyarray(nib.load(args.wc).dataobj)
    nc = np.asanyarray(nib.load(args.nc).dataobj)
    pred = np.asanyarray(nib.load(args.pred).dataobj) > 0
    gt = np.asanyarray(nib.load(args.gt).dataobj) > 0
    assert pred.shape == gt.shape == wc.shape == nc.shape, f"形状不一致: {pred.shape} {gt.shape} {wc.shape} {nc.shape}"

    roi = (wc > -999) & (nc <= -999)
    pred_r, gt_r = pred & roi, gt & roi

    d = dice_score(pred_r, gt_r)
    c = cldice_score(pred_r, gt_r)
    out = {"dice": d, "cldice": c}
    print(f"skull-adjacent Dice: {d:.4f}  clDice: {c:.4f}", end="")
    if not args.skip_tubedice:
        w = compute_weight_map(gt_r)
        t = tube_dice(pred_r.astype(np.float32), gt_r.astype(np.float32), w)
        out["tube_dice"] = t
        print(f"  TubeDice: {t:.4f}", end="")
    print(f"  (ROI 血管 GT: {gt_r.sum()} 体素)")


if __name__ == "__main__":
    main()
