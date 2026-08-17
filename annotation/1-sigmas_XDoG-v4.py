# -*- coding: utf-8 -*-
import os
import sys
from pathlib import Path
from typing import Tuple, Optional

import torch
import torch.nn.functional as F
# 新增：进度条与数学工具
from math import ceil
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# ============ 可选：是否支持 NIfTI ============
# 若要读写 .nii/.nii.gz，请 pip install nibabel
try:
    import nibabel as nib
    _HAVE_NIB = True
except Exception:
    _HAVE_NIB = False

# ============ 工具函数：高斯核 & 可分离卷积 ============

def _gaussian_kernel1d(sigma: float, device, dtype) -> torch.Tensor:
    # 用 3σ 截断，长度 2r+1
    r = max(1, int(torch.ceil(torch.tensor(3.0 * sigma)).item()))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    w = torch.exp(-0.5 * (x / sigma) ** 2)
    w = w / w.sum()
    return w.view(1, 1, -1)  # [out_ch=1, in_ch=1, k]

def _pad_reflect_nd(x: torch.Tensor, pad: Tuple[int, ...]) -> torch.Tensor:
    # F.pad 的 pad 需要 (last_dim_left, last_dim_right, ... )
    return F.pad(x, pad, mode='reflect')

def _gaussian_conv3d_separable(x: torch.Tensor, sigma_xyz: Tuple[float,float,float]) -> torch.Tensor:
    """
    x: [1,1,D,H,W] float
    sigma_xyz: (sz, sy, sx) in voxel
    """
    _, _, D, H, W = x.shape
    device, dtype = x.device, x.dtype
    sz, sy, sx = sigma_xyz

    y = x
    # z 方向
    if sz > 0:
        kz = _gaussian_kernel1d(sz, device, dtype)  # [1,1,kz]
        pad = kz.shape[-1] // 2
        y = _pad_reflect_nd(y, (0,0, 0,0, pad, pad))  # pad on D
        y = F.conv3d(y, kz.view(1,1,-1,1,1))
    # y 方向
    if sy > 0:
        ky = _gaussian_kernel1d(sy, device, dtype)  # [1,1,ky]
        pad = ky.shape[-1] // 2
        y = _pad_reflect_nd(y, (0,0, pad, pad, 0,0))  # pad on H
        y = F.conv3d(y, ky.view(1,1,1,-1,1))
    # x 方向
    if sx > 0:
        kx = _gaussian_kernel1d(sx, device, dtype)  # [1,1,kx]
        pad = kx.shape[-1] // 2
        y = _pad_reflect_nd(y, (pad, pad, 0,0, 0,0))  # pad on W
        y = F.conv3d(y, kx.view(1,1,1,1,-1))

    return y

def _gaussian_conv2d_separable(x: torch.Tensor, sigma_xy: Tuple[float,float]) -> torch.Tensor:
    """
    x: [1,1,H,W] float
    sigma_xy: (sy, sx)
    """
    device, dtype = x.device, x.dtype
    sy, sx = sigma_xy
    y = x
    # y
    if sy > 0:
        ky = _gaussian_kernel1d(sy, device, dtype)
        pad = ky.shape[-1] // 2
        y = _pad_reflect_nd(y, (0,0, pad, pad))
        y = F.conv2d(y, ky.view(1,1,-1,1))
    # x
    if sx > 0: 
        kx = _gaussian_kernel1d(sx, device, dtype)
        pad = kx.shape[-1] // 2
        y = _pad_reflect_nd(y, (pad, pad, 0,0))
        y = F.conv2d(y, kx.view(1,1,1,-1))
    return y

def _masked_gaussian_3d(vol: torch.Tensor, mask: torch.Tensor, sigma_xyz: Tuple[float,float,float]) -> torch.Tensor:
    """
    vol: [D,H,W], mask: [D,H,W] bool
    return: [D,H,W]，只在非背景内做加权高斯：G(x*mask)/G(mask)
    """
    device = vol.device
    eps = 1e-8
    x = vol.clone()
    m = mask.to(x.dtype)

    num = _gaussian_conv3d_separable(x[None,None,...], sigma_xyz)[0,0]
    den = _gaussian_conv3d_separable(m[None,None,...], sigma_xyz)[0,0]
    out = num / torch.clamp(den, min=eps)
    out[~mask] = 0.0
    return out

def _masked_gaussian_2d_slice(sli: torch.Tensor, msk: torch.Tensor, sigma_xy: Tuple[float,float]) -> torch.Tensor:
    # sli/msk: [H,W]
    eps = 1e-8
    x = sli[None,None,...]
    m = msk.to(sli.dtype)[None,None,...]
    num = _gaussian_conv2d_separable(x, sigma_xy)[0,0]
    den = _gaussian_conv2d_separable(m, sigma_xy)[0,0]
    out = num / torch.clamp(den, min=eps)
    out[~msk] = 0.0
    return out

# 新增：批量 2D 切片的带掩膜高斯
def _masked_gaussian_2d_batch(
    slices: torch.Tensor,   # [B,H,W] float
    masks: torch.Tensor,    # [B,H,W] bool
    sigma_xy: Tuple[float,float],
    batch_size: Optional[int] = None
) -> torch.Tensor:
    eps = 1e-8
    B = slices.shape[0]
    if batch_size is None or batch_size <= 0 or batch_size >= B:
        x = slices[:, None, ...]                    # [B,1,H,W]
        m = masks.to(slices.dtype)[:, None, ...]    # [B,1,H,W]
        num = _gaussian_conv2d_separable(x, sigma_xy)[:, 0]  # [B,H,W]
        den = _gaussian_conv2d_separable(m, sigma_xy)[:, 0]  # [B,H,W]
        out = num / torch.clamp(den, min=eps)
        out[~masks] = 0.0
        return out

    out = torch.zeros_like(slices)
    for i in range(0, B, batch_size):
        j = min(B, i + batch_size)
        out[i:j] = _masked_gaussian_2d_batch(slices[i:j], masks[i:j], sigma_xy, None)
        if slices.device.type == 'cuda':
            torch.cuda.empty_cache()
    return out


# 需要：pip install scipy scikit-image
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

def _component_pca_elongation(coords: np.ndarray) -> float:
    """
    coords: (N,3) int/float, 组件内所有 (z,y,x) 坐标
    返回 elongation = sqrt(λ1/(λ3+eps)), 细长越大
    """
    if coords.shape[0] < 5:
        return 0.0
    c = coords.astype(np.float64)
    c_mean = c.mean(axis=0, keepdims=True)
    X = c - c_mean
    # 协方差 & 特征值
    C = (X.T @ X) / max(1, (X.shape[0]-1))
    w = np.linalg.eigvalsh(C)          # 升序 λ3<=λ2<=λ1
    lam1, lam2, lam3 = w[2], w[1], w[0]
    elong = float(np.sqrt(lam1 / (lam3 + 1e-12))) if lam1 > 0 else 0.0
    return elong

# 新增：安全分位数（CPU上计算，且对超大向量做下采样）
def _safe_quantile(t: torch.Tensor, q: float, max_elems: int = 2_000_000) -> torch.Tensor:
    """
    在CPU上安全计算分位数；若元素过多则等间隔下采样。
    返回与输入相同 device/dtype 的标量 tensor。
    """
    dev, dtype = t.device, t.dtype
    if t.numel() == 0:
        return torch.tensor(0.0, device=dev, dtype=dtype)
    v = t.detach().reshape(-1).to('cpu', copy=False)
    n = v.numel()
    if n > max_elems:
        stride = int(np.ceil(n / max_elems))
        v = v[::stride]
    qv = torch.quantile(v, float(q))
    return torch.tensor(float(qv), device=dev, dtype=dtype)

# 新增：计算到背景的距离变换（支持 2D 分片或 3D）
def _distance_to_bg(mask_t: torch.Tensor, per_slice: bool) -> torch.Tensor:
    """
    mask_t: [D,H,W] bool tensor (device 任意)
    return: [D,H,W] float32 tensor (与 mask_t 同 device)，值为到背景(0)的欧氏距离
    """
    m_np = mask_t.detach().to('cpu').numpy().astype(np.uint8)
    if per_slice:
        dt_np = np.stack([ndi.distance_transform_edt(m_np[i]) for i in range(m_np.shape[0])], axis=0)
    else:
        dt_np = ndi.distance_transform_edt(m_np)
    dt = torch.from_numpy(dt_np.astype(np.float32)).to(mask_t.device)
    return dt

def refine_vessel_mask(
    mask_bin: np.ndarray,          # [D,H,W] uint8 or bool
    xdog_float: np.ndarray,        # [D,H,W] float (0..1)
    vol_float: np.ndarray,         # [D,H,W] 原图(用于可选阈门)
    *,
    min_voxels: int = 100,          # 组件体素下限：去小点
    min_elongation: float = 2.0,   # 细长阈：越大越严；2.0~3.0 常用
    min_skel_vox: int = 8,         # 最小骨架体素数；<=0 则不做骨架筛
    top_q_by_xdog: float = 0.2,    # 仅保留 mean(xdog) 前 q（0.2=前20%）；<=0 关闭
    morph_close: int = 1,            # 形态学开操作半径(体素)；0 关闭
    morph_open: int = 1,             # 形态学闭操作半径(体素)；0 关闭
) -> np.ndarray:
    """
    返回清理后的 mask (uint8)
    """
    assert mask_bin.ndim == 3
    m = (mask_bin.astype(bool)).copy()


    if morph_close > 0:
        # 用球形结构元的近似：三次 6 邻域腐蚀/膨胀
        from skimage.morphology import ball, closing
        se = ball(morph_close)
        m = closing(m, se)
    # （可选）轻度开操作
    if morph_open > 0:
        from skimage.morphology import ball, opening
        se = ball(morph_open)
        m = opening(m, se)

    if not m.any():
        return m.astype(np.uint8)

    # 连通域（26邻域）
    lab, nlab = ndi.label(m, structure=np.ones((3,3,3), dtype=np.uint8))
    # 组件体素数量
    sizes = np.bincount(lab.ravel())[1:]  # skip label 0
    keep = np.ones(nlab, dtype=bool)

    # 先删小
    small = np.where(sizes < max(1, int(min_voxels)))[0] + 1
    if len(small):
        lab[np.isin(lab, small)] = 0

    # 重新统计（删小后）
    lab, nlab = ndi.label(lab > 0, structure=np.ones((3,3,3), dtype=np.uint8))
    if nlab == 0:
        return (lab > 0).astype(np.uint8)

    # 组件列表
    comps = ndi.find_objects(lab)
    comp_mean_xdog = np.zeros(nlab, dtype=np.float64)

    # 第一轮：统计 mean(xdog) + 细长性 + (可选)骨架长度
    del_ids = []
    for i, slc in enumerate(comps, start=1):
        sub_lab = lab[slc] == i
        if not sub_lab.any():
            del_ids.append(i); continue

        # mean XDoG
        comp_mean_xdog[i-1] = float(xdog_float[slc][sub_lab].mean())

        # elongation
        coords = np.column_stack(np.nonzero(sub_lab))
        # 转回全局坐标
        coords[:,0] += slc[0].start
        coords[:,1] += slc[1].start
        coords[:,2] += slc[2].start
        elong = _component_pca_elongation(coords)

        if elong < float(min_elongation):
            del_ids.append(i); continue

        # 骨架长度（体素个数近似）
        if min_skel_vox and min_skel_vox > 0:
            skel = skeletonize(sub_lab.astype(np.uint8), method='lee')
            skel_len = int(skel.sum())
            if skel_len < int(min_skel_vox):
                del_ids.append(i); continue

    if del_ids:
        lab[np.isin(lab, del_ids)] = 0

    # 第二轮：按 mean(xdog) 的分位数再卡一刀（去高响应但不连贯的杂点）
    if top_q_by_xdog and top_q_by_xdog > 0:
        lab2, nlab2 = ndi.label(lab > 0, structure=np.ones((3,3,3), dtype=np.uint8))
        if nlab2 > 0:
            comps2 = ndi.find_objects(lab2)
            means = []
            labels2 = []
            for i, slc in enumerate(comps2, start=1):
                sub = lab2[slc] == i
                means.append(float(xdog_float[slc][sub].mean()))
                labels2.append(i)
            thr = np.quantile(np.asarray(means), 1.0 - float(top_q_by_xdog))
            kill = [labels2[j] for j, mval in enumerate(means) if mval < thr]
            if kill:
                lab2[np.isin(lab2, kill)] = 0
            lab = lab2

    return (lab > 0).astype(np.uint8)




# ============ XDoG 主体（PyTorch） ============

@torch.no_grad()
def xdog_torch(
    vol: torch.Tensor,
    *,
    per_slice: bool = True,
    k: float = 1.6,
    sigma: float = 1.0,
    p: float = 20.0,
    epsilon: Optional[float] = None,
    phi: float = 0.1,
    norm: str = 'robust',
    binarize: bool = True,
    bin_thresh: float = 0.5,
    bin_mode: str = 'fixed',
    bin_q: float = 0.9,
    sigmas: Optional[Tuple[float, ...]] = None,
    combine: str = 'max',
    scale_weights: Optional[Tuple[float, ...]] = None,
    device: Optional[torch.device] = None,
    edge_hard: float = 1.0,
    edge_soft: float = 2.0,
    edge_per_slice: Optional[bool] = None,
    max_quantile_elems: int = 2_000_000,
    slice_bs: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert vol.ndim == 3, "vol should be [D,H,W]"
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = vol.to(device=device, dtype=torch.float32).clone()

    bg = torch.amin(x)
    mask = x > bg
    if not torch.any(mask):
        z = torch.zeros_like(x)
        return z.byte().cpu(), z.cpu()

    # 新增：到背景的距离变换（用于边界抑制与稳健统计）
    dt = _distance_to_bg(mask, per_slice=(edge_per_slice if edge_per_slice is not None else per_slice))
    dt = dt.to(device=x.device, dtype=x.dtype)
    hard = float(max(0.0, edge_hard))
    soft = float(max(0.0, edge_soft))
    if soft > 0:
        w_edge = torch.clamp((dt - hard) / max(soft, 1e-6), 0.0, 1.0)
    else:
        w_edge = (dt >= hard).to(x.dtype)
    core_norm_mask = (dt >= hard) & mask          # 归一化使用的核心区域
    core_eps_mask  = (dt >= (hard + soft)) & mask # epsilon使用的更“干净”区域

    # 修改：robust归一化在核心区域统计，若为空则回退到mask
    if norm == 'robust':
        vals = x[core_norm_mask] if torch.any(core_norm_mask) else x[mask]
        lo = _safe_quantile(vals, 0.01)
        hi = _safe_quantile(vals, 0.99)
    else:
        vals = x[core_norm_mask] if torch.any(core_norm_mask) else x[mask]
        lo = torch.min(vals)
        hi = torch.max(vals)
    if (hi - lo) < 1e-12:
        hi = lo + 1.0
    x = (x - lo) / (hi - lo)
    x = torch.clamp(x, 0.0, 1.0)
    x[~mask] = 0.0


    # 确定尺度列表（若提供 sigmas，则忽略单一 sigma）
    sig_list = list(sigmas) if (sigmas is not None and len(sigmas) > 0) else [float(sigma)]

    # ========== 低内存两遍法 ==========
    # 第1遍：仅用于估计 epsilon（跨尺度采样到 CPU）
    if epsilon is None:
        use_mask = core_eps_mask if torch.any(core_eps_mask) else mask
        per_scale_cap = max(1, int(max_quantile_elems // max(1, len(sig_list))))
        samples_cpu = []
        if per_slice:
            for s in sig_list:
                Gs  = _masked_gaussian_2d_batch(x,    mask, (s,   s),   slice_bs)
                Gks = _masked_gaussian_2d_batch(x,    mask, (s*k, s*k), slice_bs)
                S = Gs + p * (Gs - Gks)
                vals = S[use_mask].reshape(-1)
                if vals.numel() > per_scale_cap:
                    stride = int(np.ceil(vals.numel() / per_scale_cap))
                    vals = vals[::max(1, stride)]
                samples_cpu.append(vals.detach().to('cpu'))
                del Gs, Gks, S, vals
                if x.device.type == 'cuda':
                    torch.cuda.empty_cache()
        else:
            for s in sig_list:
                Gs  = _masked_gaussian_3d(x, mask, (s, s, s))
                Gks = _masked_gaussian_3d(x, mask, (s*k, s*k, s*k))
                S = Gs + p * (Gs - Gks)
                vals = S[use_mask].reshape(-1)
                if vals.numel() > per_scale_cap:
                    stride = int(np.ceil(vals.numel() / per_scale_cap))
                    vals = vals[::max(1, stride)]
                samples_cpu.append(vals.detach().to('cpu'))
                del Gs, Gks, S, vals
                if x.device.type == 'cuda':
                    torch.cuda.empty_cache()

        samples_cpu = samples_cpu[0] if len(samples_cpu) == 1 else torch.cat(samples_cpu, dim=0)
        eps_val = torch.quantile(samples_cpu, 0.70).to(device=x.device, dtype=x.dtype)
        del samples_cpu
    else:
        eps_val = torch.tensor(float(epsilon), device=x.device, dtype=x.dtype)

    # 第2遍：逐尺度计算并在线合并（不保留中间尺度结果）
    out = None
    w = None
    if combine == 'wmean' and scale_weights is not None and len(scale_weights) == len(sig_list):
        w = torch.tensor(scale_weights, device=x.device, dtype=x.dtype)
        w = w / torch.clamp(w.sum(), min=1e-8)

    if per_slice:
        for idx_s, s in enumerate(sig_list):
            Gs  = _masked_gaussian_2d_batch(x, mask, (s,   s),   slice_bs)
            Gks = _masked_gaussian_2d_batch(x, mask, (s*k, s*k), slice_bs)
            S = Gs + p * (Gs - Gks)
            out_s = torch.ones_like(S)
            idx_lt = S < eps_val
            out_s[idx_lt] = 1.0 + torch.tanh(phi * (S[idx_lt] - eps_val))
            out_s = torch.clamp(out_s, 0.0, 1.0)
            out_s[~mask] = 0.0
            out_s = out_s * w_edge

            if out is None:
                if combine == 'mean':
                    out = out_s.clone()
                elif combine == 'wmean' and w is not None:
                    out = out_s * w[idx_s]
                else:
                    out = out_s.clone()
            else:
                if combine == 'mean':
                    out = out + out_s
                elif combine == 'wmean' and w is not None:
                    out = out + out_s * w[idx_s]
                else:
                    out = torch.maximum(out, out_s)

            del Gs, Gks, S, out_s
            if x.device.type == 'cuda':
                torch.cuda.empty_cache()
        if combine == 'mean':
            out = out / float(len(sig_list))
    else:
        for idx_s, s in enumerate(sig_list):
            Gs  = _masked_gaussian_3d(x, mask, (s, s, s))
            Gks = _masked_gaussian_3d(x, mask, (s*k, s*k, s*k))
            S = Gs + p * (Gs - Gks)
            out_s = torch.ones_like(S)
            idx_lt = S < eps_val
            out_s[idx_lt] = 1.0 + torch.tanh(phi * (S[idx_lt] - eps_val))
            out_s = torch.clamp(out_s, 0.0, 1.0)
            out_s[~mask] = 0.0
            out_s = out_s * w_edge

            if out is None:
                if combine == 'mean':
                    out = out_s.clone()
                elif combine == 'wmean' and w is not None:
                    out = out_s * w[idx_s]
                else:
                    out = out_s.clone()
            else:
                if combine == 'mean':
                    out = out + out_s
                elif combine == 'wmean' and w is not None:
                    out = out + out_s * w[idx_s]
                else:
                    out = torch.maximum(out, out_s)

            del Gs, Gks, S, out_s
            if x.device.type == 'cuda':
                torch.cuda.empty_cache()
        if combine == 'mean':
            out = out / float(len(sig_list))

    # 二值化（保持原逻辑）
    if not binarize:
        return torch.zeros_like(out, dtype=torch.uint8).cpu(), out.cpu()

    valid_mask_for_thr = ((w_edge > 0.5) & mask)
    if bin_mode == 'quantile':
        use_mask = valid_mask_for_thr if torch.any(valid_mask_for_thr) else mask
        thr = _safe_quantile(out[use_mask], float(bin_q))
        mask_bin = (out >= thr).to(torch.uint8)
    else:
        mask_bin = (out >= float(bin_thresh)).to(torch.uint8)
    mask_bin[~mask] = 0
    return mask_bin.cpu(), out.cpu()

# 新增：3D 融合权重（Hann 窗，避免块边界接缝）
def _hann1d(L: int, device, dtype) -> torch.Tensor:
    if L <= 1:
        return torch.ones(L, device=device, dtype=dtype)
    try:
        return torch.hann_window(L, periodic=False, device=device, dtype=dtype)
    except TypeError:
        w = torch.hann_window(L, periodic=False)
        return w.to(device=device, dtype=dtype)

def _blend_window_3d(patch_size: Tuple[int,int,int], device='cpu', dtype=torch.float32) -> torch.Tensor:
    dz, dh, dw = patch_size
    wz = _hann1d(dz, device, dtype)
    wy = _hann1d(dh, device, dtype)
    wx = _hann1d(dw, device, dtype)
    w = wz.view(-1,1,1) * wy.view(1,-1,1) * wx.view(1,1,-1)
    w = w / torch.clamp(w.max(), min=1e-8)
    w = torch.clamp(w, min=1e-3)  # 保证边界也有极小正权重，避免除零
    return w

# 新增：3D 滑窗生成器
def _gen_patch_slices(shape: Tuple[int,int,int], patch: Tuple[int,int,int], overlap: Tuple[int,int,int]):
    D,H,W = shape
    pz,ph,pw = patch
    oz,oh,ow = overlap
    sz = max(1, pz - oz)
    sh = max(1, ph - oh)
    sw = max(1, pw - ow)

    def starts(L, P, S):
        xs = list(range(0, max(1, L - P + 1), S))
        if xs[-1] != max(0, L - P):
            xs.append(max(0, L - P))
        return xs

    zs = starts(D, pz, sz)
    ys = starts(H, ph, sh)
    xs = starts(W, pw, sw)
    for z in zs:
        for y in ys:
            for x in xs:
                yield (slice(z, min(D, z+pz)),
                       slice(y, min(H, y+ph)),
                       slice(x, min(W, x+pw)))

# ...existing code...

def _masked_gaussian_2d_batch(
    slices: torch.Tensor,   # [B,H,W] float
    masks: torch.Tensor,    # [B,H,W] bool
    sigma_xy: Tuple[float,float],
    batch_size: Optional[int] = None
) -> torch.Tensor:
    eps = 1e-8
    B = slices.shape[0]
    if batch_size is None or batch_size <= 0 or batch_size >= B:
        x = slices[:, None, ...]                    # [B,1,H,W]
        m = masks.to(slices.dtype)[:, None, ...]    # [B,1,H,W]
        num = _gaussian_conv2d_separable(x, sigma_xy)[:, 0]  # [B,H,W]
        den = _gaussian_conv2d_separable(m, sigma_xy)[:, 0]  # [B,H,W]
        out = num / torch.clamp(den, min=eps)
        out[~masks] = 0.0
        return out

    out = torch.zeros_like(slices)
    for i in range(0, B, batch_size):
        j = min(B, i + batch_size)
        out[i:j] = _masked_gaussian_2d_batch(slices[i:j], masks[i:j], sigma_xy, None)
        if slices.device.type == 'cuda':
            torch.cuda.empty_cache()
    return out

# ...existing code...

@torch.no_grad()
def xdog_torch(
    vol: torch.Tensor,
    *,
    per_slice: bool = True,
    k: float = 1.6,
    sigma: float = 1.0,
    p: float = 20.0,
    epsilon: Optional[float] = None,
    phi: float = 0.1,
    norm: str = 'robust',
    binarize: bool = True,
    bin_thresh: float = 0.5,
    bin_mode: str = 'fixed',
    bin_q: float = 0.9,
    sigmas: Optional[Tuple[float, ...]] = None,
    combine: str = 'max',
    scale_weights: Optional[Tuple[float, ...]] = None,
    device: Optional[torch.device] = None,
    edge_hard: float = 1.0,
    edge_soft: float = 2.0,
    edge_per_slice: Optional[bool] = None,
    max_quantile_elems: int = 2_000_000,
    slice_bs: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert vol.ndim == 3, "vol should be [D,H,W]"
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = vol.to(device=device, dtype=torch.float32).clone()

    bg = torch.amin(x)
    mask = x > bg
    if not torch.any(mask):
        z = torch.zeros_like(x)
        return z.byte().cpu(), z.cpu()

    # 新增：到背景的距离变换（用于边界抑制与稳健统计）
    dt = _distance_to_bg(mask, per_slice=(edge_per_slice if edge_per_slice is not None else per_slice))
    dt = dt.to(device=x.device, dtype=x.dtype)
    hard = float(max(0.0, edge_hard))
    soft = float(max(0.0, edge_soft))
    if soft > 0:
        w_edge = torch.clamp((dt - hard) / max(soft, 1e-6), 0.0, 1.0)
    else:
        w_edge = (dt >= hard).to(x.dtype)
    core_norm_mask = (dt >= hard) & mask          # 归一化使用的核心区域
    core_eps_mask  = (dt >= (hard + soft)) & mask # epsilon使用的更“干净”区域

    # 修改：robust归一化在核心区域统计，若为空则回退到mask
    if norm == 'robust':
        vals = x[core_norm_mask] if torch.any(core_norm_mask) else x[mask]
        lo = _safe_quantile(vals, 0.01)
        hi = _safe_quantile(vals, 0.99)
    else:
        vals = x[core_norm_mask] if torch.any(core_norm_mask) else x[mask]
        lo = torch.min(vals)
        hi = torch.max(vals)
    if (hi - lo) < 1e-12:
        hi = lo + 1.0
    x = (x - lo) / (hi - lo)
    x = torch.clamp(x, 0.0, 1.0)
    x[~mask] = 0.0


    # 确定尺度列表（若提供 sigmas，则忽略单一 sigma）
    sig_list = list(sigmas) if (sigmas is not None and len(sigmas) > 0) else [float(sigma)]

    # ========== 低内存两遍法 ==========
    # 第1遍：仅用于估计 epsilon（跨尺度采样到 CPU）
    if epsilon is None:
        use_mask = core_eps_mask if torch.any(core_eps_mask) else mask
        per_scale_cap = max(1, int(max_quantile_elems // max(1, len(sig_list))))
        samples_cpu = []
        if per_slice:
            for s in sig_list:
                Gs  = _masked_gaussian_2d_batch(x,    mask, (s,   s),   slice_bs)
                Gks = _masked_gaussian_2d_batch(x,    mask, (s*k, s*k), slice_bs)
                S = Gs + p * (Gs - Gks)
                vals = S[use_mask].reshape(-1)
                if vals.numel() > per_scale_cap:
                    stride = int(np.ceil(vals.numel() / per_scale_cap))
                    vals = vals[::max(1, stride)]
                samples_cpu.append(vals.detach().to('cpu'))
                del Gs, Gks, S, vals
                if x.device.type == 'cuda':
                    torch.cuda.empty_cache()
        else:
            for s in sig_list:
                Gs  = _masked_gaussian_3d(x, mask, (s, s, s))
                Gks = _masked_gaussian_3d(x, mask, (s*k, s*k, s*k))
                S = Gs + p * (Gs - Gks)
                vals = S[use_mask].reshape(-1)
                if vals.numel() > per_scale_cap:
                    stride = int(np.ceil(vals.numel() / per_scale_cap))
                    vals = vals[::max(1, stride)]
                samples_cpu.append(vals.detach().to('cpu'))
                del Gs, Gks, S, vals
                if x.device.type == 'cuda':
                    torch.cuda.empty_cache()

        samples_cpu = samples_cpu[0] if len(samples_cpu) == 1 else torch.cat(samples_cpu, dim=0)
        eps_val = torch.quantile(samples_cpu, 0.70).to(device=x.device, dtype=x.dtype)
        del samples_cpu
    else:
        eps_val = torch.tensor(float(epsilon), device=x.device, dtype=x.dtype)

    # 第2遍：逐尺度计算并在线合并（不保留中间尺度结果）
    out = None
    w = None
    if combine == 'wmean' and scale_weights is not None and len(scale_weights) == len(sig_list):
        w = torch.tensor(scale_weights, device=x.device, dtype=x.dtype)
        w = w / torch.clamp(w.sum(), min=1e-8)

    if per_slice:
        for idx_s, s in enumerate(sig_list):
            Gs  = _masked_gaussian_2d_batch(x, mask, (s,   s),   slice_bs)
            Gks = _masked_gaussian_2d_batch(x, mask, (s*k, s*k), slice_bs)
            S = Gs + p * (Gs - Gks)
            out_s = torch.ones_like(S)
            idx_lt = S < eps_val
            out_s[idx_lt] = 1.0 + torch.tanh(phi * (S[idx_lt] - eps_val))
            out_s = torch.clamp(out_s, 0.0, 1.0)
            out_s[~mask] = 0.0
            out_s = out_s * w_edge

            if out is None:
                if combine == 'mean':
                    out = out_s.clone()
                elif combine == 'wmean' and w is not None:
                    out = out_s * w[idx_s]
                else:
                    out = out_s.clone()
            else:
                if combine == 'mean':
                    out = out + out_s
                elif combine == 'wmean' and w is not None:
                    out = out + out_s * w[idx_s]
                else:
                    out = torch.maximum(out, out_s)

            del Gs, Gks, S, out_s
            if x.device.type == 'cuda':
                torch.cuda.empty_cache()
        if combine == 'mean':
            out = out / float(len(sig_list))
    else:
        for idx_s, s in enumerate(sig_list):
            Gs  = _masked_gaussian_3d(x, mask, (s, s, s))
            Gks = _masked_gaussian_3d(x, mask, (s*k, s*k, s*k))
            S = Gs + p * (Gs - Gks)
            out_s = torch.ones_like(S)
            idx_lt = S < eps_val
            out_s[idx_lt] = 1.0 + torch.tanh(phi * (S[idx_lt] - eps_val))
            out_s = torch.clamp(out_s, 0.0, 1.0)
            out_s[~mask] = 0.0
            out_s = out_s * w_edge

            if out is None:
                if combine == 'mean':
                    out = out_s.clone()
                elif combine == 'wmean' and w is not None:
                    out = out_s * w[idx_s]
                else:
                    out = out_s.clone()
            else:
                if combine == 'mean':
                    out = out + out_s
                elif combine == 'wmean' and w is not None:
                    out = out + out_s * w[idx_s]
                else:
                    out = torch.maximum(out, out_s)

            del Gs, Gks, S, out_s
            if x.device.type == 'cuda':
                torch.cuda.empty_cache()
        if combine == 'mean':
            out = out / float(len(sig_list))

    # 二值化（保持原逻辑）
    if not binarize:
        return torch.zeros_like(out, dtype=torch.uint8).cpu(), out.cpu()

    valid_mask_for_thr = ((w_edge > 0.5) & mask)
    if bin_mode == 'quantile':
        use_mask = valid_mask_for_thr if torch.any(valid_mask_for_thr) else mask
        thr = _safe_quantile(out[use_mask], float(bin_q))
        mask_bin = (out >= thr).to(torch.uint8)
    else:
        mask_bin = (out >= float(bin_thresh)).to(torch.uint8)
    mask_bin[~mask] = 0
    return mask_bin.cpu(), out.cpu()

# 新增：3D 分块推理与融合（体级二值化）
@torch.no_grad()
def xdog_torch_patched(
    vol: torch.Tensor,
    *,
    # 与 xdog_torch 相同的控制参数
    per_slice: bool = False,
    k: float = 1.6,
    sigma: float = 1.0,
    p: float = 20.0,
    epsilon: Optional[float] = None,
    phi: float = 0.1,
    norm: str = 'robust',
    binarize: bool = True,
    bin_thresh: float = 0.5,
    bin_mode: str = 'fixed',
    bin_q: float = 0.9,
    sigmas: Optional[Tuple[float, ...]] = None,
    combine: str = 'max',
    scale_weights: Optional[Tuple[float, ...]] = None,
    # 分块参数
    patch_size: Tuple[int,int,int] = (96, 256, 256),
    overlap: Optional[Tuple[int,int,int]] = None,
    progress: bool = True,
    # 设备与稳健控制
    device: Optional[torch.device] = None,
    edge_hard: float = 1.0,
    edge_soft: float = 2.0,
    edge_per_slice: Optional[bool] = None,
    max_quantile_elems: int = 2_000_000,
    slice_bs: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert vol.ndim == 3, "vol should be [D,H,W]"
    D,H,W = vol.shape
    vol = vol.to('cpu')  # 聚合在 CPU 上
    bg = torch.amin(vol)
    full_mask = (vol > bg)

    # 自动估算 overlap：3σk + 边界抑制范围
    if overlap is None:
        max_s = max(list(sigmas) if (sigmas is not None and len(sigmas)>0) else [float(sigma)])
        pad_est = int(ceil(3.0 * max_s * max(1.0, k))) + int(ceil(edge_hard + edge_soft)) + 2
        overlap = (min(patch_size[0]-1, pad_est),
                   min(patch_size[1]-1, pad_est),
                   min(patch_size[2]-1, pad_est))

    # 聚合缓冲
    accum = torch.zeros((D,H,W), dtype=torch.float32)
    wsum  = torch.zeros((D,H,W), dtype=torch.float32)
    w3d_full = _blend_window_3d(patch_size, device='cpu', dtype=torch.float32)

    # 统计总 patch 数
    slices = list(_gen_patch_slices((D,H,W), patch_size, overlap))
    pbar = tqdm(total=len(slices), desc="XDoG 3D patches") if (progress and tqdm is not None) else None

    for slc in slices:
        zsl, ysl, xsl = slc
        vpatch = vol[slc].contiguous()
        # 跳过全背景 patch
        if not torch.any(vpatch > bg):
            if pbar: pbar.update(1)
            continue

        # patch 对应的权重窗（处理尾块尺寸变化）
        dz, dh, dw = vpatch.shape
        w3d = w3d_full[:dz, :dh, :dw]

        # 调用原 xdog_torch 在 patch 上计算浮点响应（禁用块内二值化）
        try:
            _, fpatch = xdog_torch(
                vpatch,
                per_slice=per_slice,
                k=k, sigma=sigma, p=p,
                epsilon=epsilon, phi=phi,
                norm=norm,
                binarize=False,
                bin_thresh=bin_thresh,
                bin_mode=bin_mode,
                bin_q=bin_q,
                sigmas=sigmas,
                combine=combine,
                scale_weights=scale_weights,
                device=device,
                edge_hard=edge_hard,
                edge_soft=edge_soft,
                edge_per_slice=edge_per_slice,
                max_quantile_elems=max_quantile_elems,
                slice_bs=slice_bs,
            )
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                try: torch.cuda.empty_cache()
                except Exception: pass
            # 回退 CPU
            _, fpatch = xdog_torch(
                vpatch,
                per_slice=per_slice,
                k=k, sigma=sigma, p=p,
                epsilon=epsilon, phi=phi,
                norm=norm,
                binarize=False,
                bin_thresh=bin_thresh,
                bin_mode=bin_mode,
                bin_q=bin_q,
                sigmas=sigmas,
                combine=combine,
                scale_weights=scale_weights,
                device=torch.device('cpu'),
                edge_hard=edge_hard,
                edge_soft=edge_soft,
                edge_per_slice=edge_per_slice,
                max_quantile_elems=max_quantile_elems,
                slice_bs=slice_bs,
            )

        # 融合（加权累积）
        fpatch = fpatch.to(dtype=torch.float32)
        accum[slc] += fpatch * w3d
        wsum[slc]  += w3d

        if pbar: pbar.update(1)

    if pbar: pbar.close()
    out_float = accum / torch.clamp(wsum, min=1e-6)
    out_float[~full_mask] = 0.0

    # 体级二值化（保证全局一致）
    if not binarize:
        return torch.zeros_like(out_float, dtype=torch.uint8), out_float

    # 使用全局 EDT 构造阈值区域，与单体调用保持一致
    dt = _distance_to_bg(full_mask, per_slice=(edge_per_slice if edge_per_slice is not None else per_slice))
    dt = dt.to(dtype=out_float.dtype)
    if edge_soft > 0:
        w_edge = torch.clamp((dt - float(max(0.0, edge_hard))) / max(float(edge_soft), 1e-6), 0.0, 1.0)
    else:
        w_edge = (dt >= float(max(0.0, edge_hard))).to(out_float.dtype)
    valid_mask_for_thr = ((w_edge > 0.5) & full_mask)

    if bin_mode == 'quantile':
        use_mask = valid_mask_for_thr if torch.any(valid_mask_for_thr) else full_mask
        thr = _safe_quantile(out_float[use_mask], float(bin_q))
        mask_bin = (out_float >= thr).to(torch.uint8)
    else:
        mask_bin = (out_float >= float(bin_thresh)).to(torch.uint8)
    mask_bin[~full_mask] = 0
    return mask_bin, out_float

# ============ I/O：读写 NPY / NIfTI ============

def _load_volume(path: Path) -> Tuple[torch.Tensor, Optional[Tuple]]:
    """
    返回 torch.Tensor[D,H,W], 以及用于 NIfTI 的 (affine, header) 或 None
    支持 .npy / .nii / .nii.gz
    """
    suffix = ''.join(path.suffixes).lower()
    if suffix.endswith('.npy'):
        arr = torch.from_numpy(__import__('numpy').load(str(path))).float()
        if arr.ndim == 2:
            arr = arr.unsqueeze(0)  # [H,W] -> [1,H,W]
        assert arr.ndim == 3, "NPY must be [D,H,W] or [H,W]"
        return arr, None
    elif suffix.endswith('.nii') or suffix.endswith('.nii.gz'):
        if not _HAVE_NIB:
            raise RuntimeError("需要 nibabel 才能读取 NIfTI：pip install nibabel")
        img = nib.load(str(path))
        data = img.get_fdata(dtype=__import__('numpy').float32)
        ten = torch.from_numpy(data)  # [D,H,W] or [H,W,?]
        if ten.ndim == 2:
            ten = ten.unsqueeze(0)
        elif ten.ndim == 3:
            pass
        else:
            raise ValueError("NIfTI 必须是 2D 或 3D 单通道体数据")
        return ten, (img.affine, img.header)
    else:
        raise ValueError(f"不支持的文件类型: {suffix}")

def _save_volume(path: Path, vol: torch.Tensor, ni_info: Optional[Tuple]):
    """
    保存 vol [D,H,W] 为 .npy 或 .nii(.gz)，与输入类型匹配
    """
    suffix = ''.join(path.suffixes).lower()
    vol_np = vol.cpu().numpy()
    if suffix.endswith('.npy'):
        __import__('numpy').save(str(path), vol_np)
    elif suffix.endswith('.nii') or suffix.endswith('.nii.gz'):
        if not _HAVE_NIB:
            raise RuntimeError("需要 nibabel 才能写 NIfTI：pip install nibabel")
        affine, header = ni_info if ni_info is not None else (None, None)
        img = nib.Nifti1Image(vol_np, affine=affine if affine is not None else __import__('numpy').eye(4))
        if header is not None:
            img.header.set_xyzt_units(*header.get_xyzt_units())
            img.set_qform(affine, code=1)
            img.set_sform(affine, code=1)
        nib.save(img, str(path))
    else:
        raise ValueError(f"不支持的文件类型: {suffix}")

# ============ 批处理入口 ============

def process_folder_xdog(
    inp_folder: str,
    oup_folder: str,
    *,
    per_slice: bool = True,
    k: float = 1.6,
    sigma: float = 1.0,
    p: float = 20.0,
    epsilon: Optional[float] = None,
    phi: float = 0.1,
    norm: str = 'robust',
    binarize: bool = False,
    bin_thresh: float = 0.5,
    bin_mode: str = 'fixed',
    bin_q: float = 0.9,
    sigmas: Optional[Tuple[float, ...]] = None,
    combine: str = 'max',
    scale_weights: Optional[Tuple[float, ...]] = None,
    patterns = ('.npy', '.nii', '.nii.gz'),
    edge_hard: float = 1.0,
    edge_soft: float = 2.0,
    edge_per_slice: Optional[bool] = None,
    max_quantile_elems: int = 2_000_000,
    # 新增：2D 批大小（仅 per_slice=True 时用于加速）
    slice_bs: Optional[int] = None,
    # 新增：3D 分块控制
    use_patches: bool = True,
    patch_size: Tuple[int,int,int] = (96, 256, 256),
    overlap: Optional[Tuple[int,int,int]] = None,
    progress: bool = True,
):
    inp = Path(inp_folder)
    oup = Path(oup_folder)
    oup.mkdir(parents=True, exist_ok=True)

    files = [f for f in inp.rglob('*') if f.is_file() and ''.join(f.suffixes).lower().endswith(patterns)]
    if not files:
        print(f"[XDoG] 在 {inp} 未找到 {patterns} 文件")
        return

    print(f"[XDoG] 共发现 {len(files)} 个文件；设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    # 若提供了多尺度 sigmas，提示将忽略单尺度 sigma
    if sigmas is not None and len(sigmas) > 0:
        try:
            sigs_str = ",".join(f"{s}" for s in sigmas)
        except Exception:
            sigs_str = str(sigmas)
        print(f"[XDoG] 多尺度启用: sigmas=[{sigs_str}]，将忽略单尺度 sigma={sigma}")

    for f in files:
        rel = f.relative_to(inp)
        stem = f.name.replace(''.join(f.suffixes), '')  # 去掉所有后缀
        suffix = ''.join(f.suffixes)

        # 输出路径（保持层级）
        oup_dir = (oup / rel.parent)
        oup_dir.mkdir(parents=True, exist_ok=True)
        out_mask  = oup_dir / f"{stem}_xdog_mask{suffix}"
        out_float = oup_dir / f"{stem}_xdog_float{suffix}"

        try:
            vol, ni_meta = _load_volume(f)

            try:
                if use_patches:
                    mask_bin, xdog_float = xdog_torch_patched(
                        vol,
                        per_slice=False,   # 分块 3D 处理
                        k=k, sigma=sigma, p=p,
                        epsilon=epsilon, phi=phi,
                        norm=norm,
                        binarize=binarize,
                        bin_thresh=bin_thresh,
                        bin_mode=bin_mode,
                        bin_q=bin_q,
                        sigmas=sigmas,
                        combine=combine,
                        scale_weights=scale_weights,
                        patch_size=patch_size,
                        overlap=overlap,
                        progress=progress,
                        edge_hard=edge_hard,
                        edge_soft=edge_soft,
                        edge_per_slice=edge_per_slice,
                        max_quantile_elems=max_quantile_elems,
                        slice_bs=slice_bs,
                    )
                else:
                    mask_bin, xdog_float = xdog_torch(
                        vol,
                        per_slice=per_slice,
                        k=k, sigma=sigma, p=p,
                        epsilon=epsilon, phi=phi,
                        norm=norm,
                        binarize=binarize,
                        bin_thresh=bin_thresh,
                        bin_mode=bin_mode,
                        bin_q=bin_q,
                        sigmas=sigmas,
                        combine=combine,
                        scale_weights=scale_weights,
                        edge_hard=edge_hard,
                        edge_soft=edge_soft,
                        edge_per_slice=edge_per_slice,
                        max_quantile_elems=max_quantile_elems,
                        slice_bs=slice_bs,
                    )
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    try: torch.cuda.empty_cache()
                    except Exception: pass
                print(f"[WARN] {f.name}: CUDA OOM，回退到 CPU 重新计算...")
                if use_patches:
                    mask_bin, xdog_float = xdog_torch_patched(
                        vol,
                        per_slice=False,
                        k=k, sigma=sigma, p=p,
                        epsilon=epsilon, phi=phi,
                        norm=norm,
                        binarize=binarize,
                        bin_thresh=bin_thresh,
                        bin_mode=bin_mode,
                        bin_q=bin_q,
                        sigmas=sigmas,
                        combine=combine,
                        scale_weights=scale_weights,
                        patch_size=patch_size,
                        overlap=overlap,
                        progress=progress,
                        device=torch.device('cpu'),
                        edge_hard=edge_hard,
                        edge_soft=edge_soft,
                        edge_per_slice=edge_per_slice,
                        max_quantile_elems=max_quantile_elems,
                        slice_bs=slice_bs,
                    )
                else:
                    mask_bin, xdog_float = xdog_torch(
                        vol,
                        per_slice=per_slice,
                        k=k, sigma=sigma, p=p,
                        epsilon=epsilon, phi=phi,
                        norm=norm,
                        binarize=binarize,
                        bin_thresh=bin_thresh,
                        bin_mode=bin_mode,
                        bin_q=bin_q,
                        sigmas=sigmas,
                        combine=combine,
                        scale_weights=scale_weights,
                        edge_hard=edge_hard,
                        edge_soft=edge_soft,
                        edge_per_slice=edge_per_slice,
                        max_quantile_elems=max_quantile_elems,
                        slice_bs=slice_bs,
                        device=torch.device('cpu'),
                    )

            if not binarize:
                _save_volume(out_mask, xdog_float, ni_meta)
                print(f"[OK] {rel} -> {out_mask.name} (float)")
                continue

            # 这里是你已有的后处理，可按需保留/调整
            mask_clean = refine_vessel_mask(
                mask_bin.numpy(),
                xdog_float.numpy(),
                vol.numpy(),
                min_voxels=120,
                min_elongation=0,
                min_skel_vox=0,
                top_q_by_xdog=0.2,
                morph_close=0,
                morph_open=0,
            )
            mask_clean_t = torch.from_numpy(mask_clean.astype(np.uint8))

            # 保存二值结果
            _save_volume(out_mask,  mask_clean_t,  ni_meta)
            # _save_volume(out_float, xdog_float,    ni_meta)

            print(f"[OK] {rel} -> {out_mask.name}")
        except Exception as e:
            print(f"[ERR] {rel}: {e}")


if __name__ == "__main__":
    # from config import XDoG_folder
    XDoG_folder = '/mnt/d/光子项目-黄思怡数据/Paper-TMI-hsy/Fig4/GT/norm'
    inp_folder = XDoG_folder
    oup_patches_folder = XDoG_folder
    os.makedirs(oup_patches_folder, exist_ok=True)

    process_folder_xdog(
        inp_folder,
        oup_patches_folder,
        per_slice=False,         # 建议 3D 分块
        k=1.6,
        sigma=5.0,
        p=30,
        epsilon=0.96,
        phi=18,
        norm='robust',
        binarize=False,
        bin_mode='quantile',
        bin_q=0.92,
        # sigmas=(0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 1.7, 2.0, 2.5, 3.0, 5.0),
        sigmas=(0.5, 0.7, 1.0, 1.2, 1.5, 1.7, 2.0, 2.5, 3.0),
        combine='mean',
        edge_hard=0.5,
        edge_soft=1.0,
        edge_per_slice=False,
        max_quantile_elems=2_000_000,
        slice_bs=None,
        # 启用 3D 分块与进度条；overlap=None 表示自动估算
        use_patches=True,
        patch_size=(512, 512, 512),
        overlap=None,
        progress=True,
) 