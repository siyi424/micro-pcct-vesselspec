"""
推理与保存脚本
实现滑动窗口推理、连通域后处理、结果保存
"""

import os
import sys
import yaml
import argparse
import glob
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import create_model
from src.dataset import get_inference_dataset
from torch.utils.data import DataLoader


def sliding_window_inference(
    model: torch.nn.Module,
    image: torch.Tensor,
    window_size: Tuple[int, int] = (512, 512),
    overlap: float = 0.25,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
) -> Dict[str, torch.Tensor]:
    """
    滑动窗口推理
    
    Args:
        model: 分割模型
        image: [1, C, H, W] 输入图像
        window_size: 滑动窗口大小
        overlap: 窗口重叠比例 (0-1)
        device: 计算设备
    
    Returns:
        dict: {
            'intracranial': [1, 1, H, W],
            'bone': [1, 1, H, W]
        }
    """
    model.eval()
    
    _, C, H, W = image.shape
    window_h, window_w = window_size
    
    # 计算步长
    step_h = int(window_h * (1 - overlap))
    step_w = int(window_w * (1 - overlap))
    
    # 确保步长至少为1
    step_h = max(1, step_h)
    step_w = max(1, step_w)
    
    # 创建输出张量和权重张量（用于平均重叠区域）
    output_intra = torch.zeros((1, 1, H, W), device=device)
    output_bone = torch.zeros((1, 1, H, W), device=device)
    weight_map = torch.zeros((1, 1, H, W), device=device)
    
    # 创建高斯权重窗口（边缘权重低，中心权重高）
    gaussian_window = create_gaussian_window(window_h, window_w).to(device)
    
    # 滑动窗口
    with torch.no_grad():
        for y in range(0, H - window_h + 1, step_h):
            for x in range(0, W - window_w + 1, step_w):
                # 提取窗口
                window = image[:, :, y:y+window_h, x:x+window_w].to(device)
                
                # 推理
                pred = model(window)
                
                # 应用 sigmoid
                pred_intra = torch.sigmoid(pred['intracranial'])
                pred_bone = torch.sigmoid(pred['bone'])
                
                # 加权累加
                output_intra[:, :, y:y+window_h, x:x+window_w] += pred_intra * gaussian_window
                output_bone[:, :, y:y+window_h, x:x+window_w] += pred_bone * gaussian_window
                weight_map[:, :, y:y+window_h, x:x+window_w] += gaussian_window
        
        # 处理剩余边缘（如果图像尺寸不是窗口的整数倍）
        # 右下角
        if H > window_h and W > window_w:
            # 底部边缘
            if H % step_h != 0:
                y = H - window_h
                for x in range(0, W - window_w + 1, step_w):
                    window = image[:, :, y:y+window_h, x:x+window_w].to(device)
                    pred = model(window)
                    pred_intra = torch.sigmoid(pred['intracranial'])
                    pred_bone = torch.sigmoid(pred['bone'])
                    
                    output_intra[:, :, y:y+window_h, x:x+window_w] += pred_intra * gaussian_window
                    output_bone[:, :, y:y+window_h, x:x+window_w] += pred_bone * gaussian_window
                    weight_map[:, :, y:y+window_h, x:x+window_w] += gaussian_window
            
            # 右侧边缘
            if W % step_w != 0:
                x = W - window_w
                for y in range(0, H - window_h + 1, step_h):
                    window = image[:, :, y:y+window_h, x:x+window_w].to(device)
                    pred = model(window)
                    pred_intra = torch.sigmoid(pred['intracranial'])
                    pred_bone = torch.sigmoid(pred['bone'])
                    
                    output_intra[:, :, y:y+window_h, x:x+window_w] += pred_intra * gaussian_window
                    output_bone[:, :, y:y+window_h, x:x+window_w] += pred_bone * gaussian_window
                    weight_map[:, :, y:y+window_h, x:x+window_w] += gaussian_window
            
            # 右下角角落
            if H % step_h != 0 and W % step_w != 0:
                y, x = H - window_h, W - window_w
                window = image[:, :, y:y+window_h, x:x+window_w].to(device)
                pred = model(window)
                pred_intra = torch.sigmoid(pred['intracranial'])
                pred_bone = torch.sigmoid(pred['bone'])
                
                output_intra[:, :, y:y+window_h, x:x+window_w] += pred_intra * gaussian_window
                output_bone[:, :, y:y+window_h, x:x+window_w] += pred_bone * gaussian_window
                weight_map[:, :, y:y+window_h, x:x+window_w] += gaussian_window
    
    # 平均重叠区域
    output_intra = output_intra / weight_map.clamp(min=1e-6)
    output_bone = output_bone / weight_map.clamp(min=1e-6)
    
    return {
        'intracranial': output_intra,
        'bone': output_bone
    }


def create_gaussian_window(height: int, width: int) -> torch.Tensor:
    """
    创建高斯权重窗口
    
    Args:
        height: 窗口高度
        width: 窗口宽度
    
    Returns:
        [1, 1, H, W] 高斯权重窗口
    """
    # 创建坐标网格
    y = torch.linspace(-1, 1, height)
    x = torch.linspace(-1, 1, width)
    y_grid, x_grid = torch.meshgrid(y, x, indexing='ij')
    
    # 高斯函数
    sigma = 0.5
    gaussian = torch.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    
    return gaussian.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]


def connected_components_postprocess(
    mask: np.ndarray,
    min_component_size: int = 100
) -> np.ndarray:
    """
    连通域后处理 - 去除小噪点
    
    Args:
        mask: [H, W] 二值掩码 (0 或 255)
        min_component_size: 最小连通域大小（像素）
    
    Returns:
        [H, W] 处理后掩码
    """
    # 确保是二值图像
    binary_mask = (mask > 127).astype(np.uint8) * 255
    
    # 标记连通域
    labeled_array, num_features = ndimage.label(binary_mask)
    
    # 计算每个连通域的大小
    component_sizes = ndimage.sum(binary_mask, labeled_array, range(1, num_features + 1))
    
    # 创建输出掩码
    output_mask = np.zeros_like(binary_mask)
    
    # 保留大于阈值的连通域
    for i, size in enumerate(component_sizes):
        if size >= min_component_size:
            output_mask[labeled_array == (i + 1)] = 255
    
    return output_mask


def morphological_postprocess(
    mask: np.ndarray,
    operation: str = 'open',
    kernel_size: int = 3
) -> np.ndarray:
    """
    形态学后处理
    
    Args:
        mask: [H, W] 二值掩码
        operation: 'open' (开运算去噪), 'close' (闭运算填充), 'both'
        kernel_size: 结构元素大小
    
    Returns:
        [H, W] 处理后掩码
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    binary_mask = (mask > 127).astype(np.uint8) * 255
    
    if operation == 'open':
        result = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    elif operation == 'close':
        result = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    elif operation == 'both':
        result = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
    else:
        result = binary_mask
    
    return result


def save_prediction(
    pred: np.ndarray,
    save_path: str,
    original_size: Optional[Tuple[int, int]] = None,
    threshold: float = 0.5,
    postprocess: bool = True,
    min_component_size: int = 100,
    edge_smoothing: bool = True
):
    """
    保存预测结果
    
    Args:
        pred: [H, W] 预测概率图 (0-1)
        save_path: 保存路径
        original_size: 可选，调整回原始尺寸
        threshold: 二值化阈值
        postprocess: 是否应用后处理
        min_component_size: 最小连通域大小
        edge_smoothing: 是否在resize后应用边缘平滑
    """
    # 调整尺寸：先resize概率图，再二值化，避免锯齿
    if original_size is not None:
        # 使用线性插值resize概率图（保持连续值，避免锯齿）
        pred_resized = cv2.resize(pred, original_size, interpolation=cv2.INTER_LINEAR)
        # 可选：对概率图进行轻微高斯平滑，进一步减少锯齿
        if edge_smoothing:
            pred_resized = cv2.GaussianBlur(pred_resized, (3, 3), sigmaX=0.5)
        pred = pred_resized
    
    # 二值化
    pred_binary = (pred > threshold).astype(np.uint8) * 255
    
    # 后处理
    if postprocess:
        pred_binary = connected_components_postprocess(pred_binary, min_component_size)
        pred_binary = morphological_postprocess(pred_binary, 'both', kernel_size=3)
    
    # 保存
    cv2.imwrite(save_path, pred_binary)


def inference_full_sequence(
    model: torch.nn.Module,
    dataset,
    config: dict,
    output_dir: str,
    device: torch.device,
    save_probability: bool = False
):
    """
    对完整序列进行推理
    
    Args:
        model: 分割模型
        dataset: 推理数据集
        config: 配置
        output_dir: 输出目录
        device: 计算设备
        save_probability: 是否保存概率图
    """
    model.eval()
    
    inf_cfg = config['inference']
    
    # 创建输出目录
    output_dir_intra = os.path.join(output_dir, 'Intracranial')
    output_dir_bone = os.path.join(output_dir, 'Bone')
    os.makedirs(output_dir_intra, exist_ok=True)
    os.makedirs(output_dir_bone, exist_ok=True)
    
    if save_probability:
        output_dir_intra_prob = os.path.join(output_dir, 'Intracranial_prob')
        output_dir_bone_prob = os.path.join(output_dir, 'Bone_prob')
        os.makedirs(output_dir_intra_prob, exist_ok=True)
        os.makedirs(output_dir_bone_prob, exist_ok=True)
    
    # 数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=1,  # 每次处理一个样本
        shuffle=False,
        num_workers=0  # 推理时用0避免多进程问题
    )
    
    print(f"开始推理，共 {len(dataset)} 个切片...")
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="推理进度"):
            image = batch['image']  # [1, 6, H, W]
            filename = batch['filename'][0]
            idx = batch['index'].item()
            
            # 获取原始尺寸 (在 Dataset 中记录的 resize 前的尺寸)
            original_size = batch['original_size']  # tuple of (H, W)
            if isinstance(original_size, torch.Tensor):
                orig_h = int(original_size[0].item())
                orig_w = int(original_size[1].item())
            else:
                orig_h, orig_w = int(original_size[0]), int(original_size[1])
            original_size_tuple = (orig_w, orig_h)  # cv2.resize 需要 (width, height)
            
            # 滑动窗口推理
            if orig_h > inf_cfg['window_size'][0] or orig_w > inf_cfg['window_size'][1]:
                predictions = sliding_window_inference(
                    model, image,
                    window_size=tuple(inf_cfg['window_size']),
                    overlap=inf_cfg['overlap'],
                    device=device
                )
            else:
                # 小图像直接推理
                image = image.to(device)
                predictions = model(image)
                predictions = {
                    'intracranial': torch.sigmoid(predictions['intracranial']),
                    'bone': torch.sigmoid(predictions['bone'])
                }
            
            # 提取预测结果
            pred_intra = predictions['intracranial'][0, 0].cpu().numpy()  # [H, W]
            pred_bone = predictions['bone'][0, 0].cpu().numpy()
            
            # 生成输出文件名
            base_name = os.path.splitext(filename)[0]
            ext = inf_cfg['output_format']
            
            # 保存颅内分割结果
            save_path_intra = os.path.join(output_dir_intra, f"{base_name}.{ext}")
            save_prediction(
                pred_intra, save_path_intra,
                original_size=original_size_tuple,
                threshold=0.5,
                postprocess=inf_cfg['postprocess']['enabled'],
                min_component_size=inf_cfg['postprocess']['min_component_size']
            )
            
            # 保存颅骨分割结果
            save_path_bone = os.path.join(output_dir_bone, f"{base_name}.{ext}")
            save_prediction(
                pred_bone, save_path_bone,
                original_size=original_size_tuple,
                threshold=0.5,
                postprocess=inf_cfg['postprocess']['enabled'],
                min_component_size=inf_cfg['postprocess']['min_component_size']
            )
            
            # 保存概率图（可选）
            if save_probability:
                prob_intra = (pred_intra * 255).astype(np.uint8)
                prob_bone = (pred_bone * 255).astype(np.uint8)
                
                cv2.imwrite(
                    os.path.join(output_dir_intra_prob, f"{base_name}.{ext}"),
                    prob_intra
                )
                cv2.imwrite(
                    os.path.join(output_dir_bone_prob, f"{base_name}.{ext}"),
                    prob_bone
                )
    
    print(f"\n推理完成！结果保存在: {output_dir}")
    print(f"  - 颅内分割: {output_dir_intra}")
    print(f"  - 颅骨分割: {output_dir_bone}")


def main():
    parser = argparse.ArgumentParser(description="2.5D CT 分割模型推理")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="配置文件路径")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型 checkpoint 路径")
    parser.add_argument("--total_dir", type=str, required=True, help="Total 图像目录")
    parser.add_argument("--calcium_dir", type=str, required=True, help="Calcium 图像目录")
    parser.add_argument("--output_dir", type=str, default="outputs/predictions", help="输出目录")
    parser.add_argument("--save_prob", action="store_true", help="保存概率图")
    parser.add_argument("--device", type=str, default="cuda", help="计算设备 (cuda/cpu)")
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建模型
    print("加载模型...")
    model = create_model(config)
    model = model.to(device)
    
    # 加载权重
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # 处理 DataParallel 保存的权重
    state_dict = checkpoint['model_state_dict']
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict)
    print(f"加载 checkpoint: {args.checkpoint} (Epoch {checkpoint.get('epoch', 'N/A')})")
    
    # 创建数据集
    print("加载数据...")
    dataset = get_inference_dataset(args.total_dir, args.calcium_dir, config)
    
    # 执行推理
    inference_full_sequence(
        model, dataset, config,
        args.output_dir, device,
        save_probability=args.save_prob
    )


if __name__ == "__main__":
    main()
