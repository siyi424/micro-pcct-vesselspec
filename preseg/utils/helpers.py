"""
辅助工具函数
"""

import os
import random
import numpy as np
import torch
import cv2
from typing import Tuple


def set_seed(seed: int = 42):
    """设置随机种子以确保可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    计算模型参数量
    
    Returns:
        (总参数量, 可训练参数量)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def save_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    save_path: str,
    alpha: float = 0.5,
    color: Tuple[int, int, int] = (0, 255, 0)
):
    """
    保存分割叠加图
    
    Args:
        image: [H, W] 或 [H, W, 3] 原始图像
        mask: [H, W] 分割掩码
        save_path: 保存路径
        alpha: 透明度
        color: 掩码颜色 (B, G, R)
    """
    # 确保图像是 3 通道
    if image.ndim == 2:
        image = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    
    # 创建彩色掩码
    mask_colored = np.zeros_like(image)
    mask_binary = (mask > 127).astype(np.uint8)
    mask_colored[mask_binary == 1] = color
    
    # 叠加
    overlay = cv2.addWeighted(image, 1 - alpha, mask_colored, alpha, 0)
    
    cv2.imwrite(save_path, overlay)


def visualize_batch(
    images: torch.Tensor,
    masks_intra: torch.Tensor,
    masks_bone: torch.Tensor,
    predictions: dict,
    save_dir: str,
    batch_idx: int
):
    """
    可视化批次结果
    
    Args:
        images: [B, 6, H, W]
        masks_intra: [B, H, W]
        masks_bone: [B, H, W]
        predictions: {'intracranial': [B, 1, H, W], 'bone': [B, 1, H, W]}
        save_dir: 保存目录
        batch_idx: 批次索引
    """
    os.makedirs(save_dir, exist_ok=True)
    
    batch_size = images.shape[0]
    
    for i in range(min(batch_size, 4)):  # 最多保存4个
        # 取 Total 序列的中间帧显示
        img = images[i, 1].cpu().numpy()  # 第1帧是中间帧
        
        # 归一化到 0-255
        img = (img * 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Ground Truth
        mask_intra_gt = masks_intra[i].cpu().numpy()
        mask_bone_gt = masks_bone[i].cpu().numpy()
        
        # Predictions
        mask_intra_pred = torch.sigmoid(predictions['intracranial'][i, 0]).cpu().numpy()
        mask_bone_pred = torch.sigmoid(predictions['bone'][i, 0]).cpu().numpy()
        
        # 创建拼接图
        h, w = img.shape[:2]
        canvas = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
        
        # 第一行: 原图 | GT Intracranial | GT Bone
        canvas[0:h, 0:w] = img
        
        overlay_intra_gt = img.copy()
        overlay_intra_gt[mask_intra_gt > 0.5] = [0, 255, 0]  # 绿色
        canvas[0:h, w:2*w] = cv2.addWeighted(img, 0.5, overlay_intra_gt, 0.5, 0)
        
        overlay_bone_gt = img.copy()
        overlay_bone_gt[mask_bone_gt > 0.5] = [0, 0, 255]  # 红色
        canvas[0:h, 2*w:3*w] = cv2.addWeighted(img, 0.5, overlay_bone_gt, 0.5, 0)
        
        # 第二行: 原图 | Pred Intracranial | Pred Bone
        canvas[h:2*h, 0:w] = img
        
        overlay_intra_pred = img.copy()
        overlay_intra_pred[mask_intra_pred > 0.5] = [0, 255, 0]
        canvas[h:2*h, w:2*w] = cv2.addWeighted(img, 0.5, overlay_intra_pred, 0.5, 0)
        
        overlay_bone_pred = img.copy()
        overlay_bone_pred[mask_bone_pred > 0.5] = [0, 0, 255]
        canvas[h:2*h, 2*w:3*w] = cv2.addWeighted(img, 0.5, overlay_bone_pred, 0.5, 0)
        
        # 保存
        save_path = os.path.join(save_dir, f"batch_{batch_idx}_sample_{i}.png")
        cv2.imwrite(save_path, canvas)


def compute_padding(image_size: Tuple[int, int], patch_size: Tuple[int, int]) -> Tuple[int, int]:
    """
    计算需要的填充量，使图像能被 patch 整除
    
    Returns:
        (pad_h, pad_w)
    """
    h, w = image_size
    ph, pw = patch_size
    
    pad_h = (ph - h % ph) % ph
    pad_w = (pw - w % pw) % pw
    
    return pad_h, pad_w


def log_system_info():
    """打印系统信息"""
    import platform
    import torch
    
    print("=" * 60)
    print("系统信息:")
    print(f"  Python: {platform.python_version()}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA Version: {torch.version.cuda}")
        print(f"  GPU Count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
    print("=" * 60)


if __name__ == "__main__":
    log_system_info()
