#!/usr/bin/env python3
"""
calc_tubedice.py — TubeDice 指标（arXiv:2606.09400, vesselFM-CT）

按论文定义实现（dFPP=4，αw=1，无 rcutoff —— 与论文评估口径一致）：
    TubeDice = 2 Σ w_i ŷ_i y_i / Σ w_i (ŷ_i + y_i)

权重 w 的构造（仅由 GT mask 导出）：
1. 骨架化 GT → 中心线；edt(GT) 在中心线处的值 = 局部半径 r_c
2. 半径传播：每个前景体素取最近中心线体素的半径（edt 的 return_indices）
3. 截面积 a = π r²；前景权重 w = 1/a（粗血管降权、细血管升权，修正内在类别不平衡）
4. FPP：权重向血管外背景传播，dFPP 内线性衰减到 0（远处背景权重 0，
   即远离血管的 FP 不计罚——与论文"对漏标鲁棒"的设计一致）

用法：
    python scripts/calc_tubedice.py --pred_dir <dir> --gt_dir <dir> --output <json>
    （匹配规则与 calc_metrics_with_cldice.py 相同：<stem>_pred.nii.gz ↔ <stem>.nii.gz）
    也支持 --pred <file> --gt <file> 单对计算。
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt

D_FPP = 4.0  # 论文评估口径


def load_binary(path):
    return (np.asanyarray(nib.load(str(path)).dataobj) > 0)


def compute_weight_map(gt: np.ndarray) -> np.ndarray:
    """由 GT 二值 mask 构造 TubeDice 权重图（float32，与 gt 同形状）。"""
    from skimage.morphology import skeletonize

    w = np.zeros(gt.shape, dtype=np.float32)
    if not gt.any():
        return w

    # 1) 中心线 + 半径估计
    center = skeletonize(gt)
    dist_in = distance_transform_edt(gt)          # 到血管壁（背景）的距离
    r_center = dist_in[center]                     # 中心线体素的半径
    r_center = np.maximum(r_center, 1.0)           # 防除零

    # 2) 半径传播到全部前景体素（最近中心线体素的半径）
    _, ind = distance_transform_edt(~center, return_indices=True)
    # 整图半径场：中心线处为半径，其余体素取最近中心线体素的半径
    r_field = np.zeros(gt.shape, dtype=np.float32)
    r_field[center] = r_center
    r_fg = r_field[tuple(ind)]
    a = np.pi * r_fg ** 2                          # 截面积
    w[gt] = 1.0 / a[gt]

    # 3) FPP：向血管外背景线性衰减传播（dFPP 内）
    dist_out, ind_out = distance_transform_edt(~gt, return_indices=True)
    decay = np.clip(1.0 - dist_out / D_FPP, 0.0, 1.0)
    near = (~gt) & (dist_out <= D_FPP)
    w[near] = w[tuple(ind_out)][near] * decay[near]
    return w


def tube_dice(pred: np.ndarray, gt: np.ndarray, w: np.ndarray = None) -> float:
    pred = pred.astype(np.float32)
    gt = gt.astype(np.float32)
    if w is None:
        w = compute_weight_map(gt > 0)
    inter = float((w * pred * gt).sum())
    denom = float((w * (pred + gt)).sum())
    return 2.0 * inter / denom if denom > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default=None)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--pred_dir", default=None)
    ap.add_argument("--gt_dir", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    results = {}
    if args.pred and args.gt:
        gt = load_binary(args.gt)
        pred = load_binary(args.pred)
        w = compute_weight_map(gt)
        td = tube_dice(pred, gt, w)
        results[Path(args.pred).name] = {"tube_dice": td}
        print(f"TubeDice: {td:.4f}")
    else:
        pred_dir, gt_dir = Path(args.pred_dir), Path(args.gt_dir)
        for pf in sorted(pred_dir.glob("*_pred.nii.gz")):
            stem = pf.name.replace("_pred.nii.gz", "")
            gf = gt_dir / f"{stem}.nii.gz"
            if not gf.exists():
                print(f"[skip] 无对应 GT: {pf.name}")
                continue
            gt = load_binary(gf)
            pred = load_binary(pf)
            assert pred.shape == gt.shape, f"形状不一致 {pf.name}: {pred.shape} vs {gt.shape}"
            w = compute_weight_map(gt)
            td = tube_dice(pred, gt, w)
            results[pf.name] = {"prediction": str(pf), "ground_truth": str(gf), "tube_dice": td}
            print(f"{pf.name}: TubeDice {td:.4f}")
        if results:
            vals = [v["tube_dice"] for v in results.values()]
            print(f"\nMean TubeDice: {np.mean(vals):.4f} ± {np.std(vals):.4f} (n={len(vals)})")

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))
        print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
