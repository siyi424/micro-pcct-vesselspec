"""
验证脚本
评估模型在验证集上的性能
"""

import os
import sys
import yaml
import argparse
from typing import Dict
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import get_datasets
from src.model import create_model
from src.losses import get_loss_function
from src.metrics import MetricsTracker, compute_metrics


@torch.no_grad()
def validate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion,
    device: torch.device
) -> Dict:
    """
    验证模型
    
    Returns:
        dict: 包含损失和各项指标
    """
    model.eval()
    
    losses = defaultdict(list)
    metrics_tracker = MetricsTracker()
    
    all_metrics = []
    
    for batch in tqdm(dataloader, desc="验证中"):
        images = batch['image'].to(device)
        target_intra = batch['mask_intracranial'].to(device)
        target_bone = batch['mask_bone'].to(device)
        
        # 前向传播
        predictions = model(images)
        
        targets = {
            'mask_intracranial': target_intra,
            'mask_bone': target_bone
        }
        
        # 计算损失
        loss_dict = criterion(predictions, targets)
        losses['total'].append(loss_dict['total'].item())
        losses['intracranial'].append(loss_dict['intracranial'].item())
        losses['bone'].append(loss_dict['bone'].item())
        
        # 计算指标
        pred_intra = torch.sigmoid(predictions['intracranial'])
        pred_bone = torch.sigmoid(predictions['bone'])
        
        metrics_tracker.update(pred_intra, target_intra, pred_bone, target_bone)
        
        # 保存每个样本的详细指标
        batch_size = images.shape[0]
        for i in range(batch_size):
            pred_intra_np = pred_intra[i, 0].cpu().numpy()
            pred_bone_np = pred_bone[i, 0].cpu().numpy()
            target_intra_np = target_intra[i].cpu().numpy()
            target_bone_np = target_bone[i].cpu().numpy()
            
            metrics_intra = compute_metrics(pred_intra_np, target_intra_np)
            metrics_bone = compute_metrics(pred_bone_np, target_bone_np)
            
            all_metrics.append({
                'filename': batch['filename'][i],
                'dice_intra': metrics_intra['dice'],
                'dice_bone': metrics_bone['dice'],
                'iou_intra': metrics_intra['iou'],
                'iou_bone': metrics_bone['iou']
            })
    
    # 计算平均损失
    avg_losses = {k: np.mean(v) for k, v in losses.items()}
    
    # 计算平均指标
    avg_metrics = metrics_tracker.get_average()
    
    return {
        'losses': avg_losses,
        'metrics': avg_metrics,
        'detailed_metrics': all_metrics
    }


def print_results(results: Dict):
    """打印验证结果"""
    print("\n" + "="*60)
    print("验证结果")
    print("="*60)
    
    print("\n【损失】")
    for name, value in results['losses'].items():
        print(f"  {name:15s}: {value:.4f}")
    
    print("\n【指标】")
    for name, value in results['metrics'].items():
        print(f"  {name:20s}: {value:.4f}")
    
    print("="*60)


def save_results(results: Dict, save_path: str):
    """保存详细结果到文件"""
    import json
    
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"详细结果已保存到: {save_path}")


def main(config_path: str, checkpoint_path: str, device_str: str = 'cuda'):
    """主验证函数"""
    
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 设置设备
    device = torch.device(device_str if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n加载数据集...")
    _, val_dataset = get_datasets(config)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )
    print(f"验证样本数: {len(val_dataset)}")
    
    # 创建模型
    print("\n加载模型...")
    model = create_model(config)
    model = model.to(device)
    
    # 加载权重
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    
    # 处理 DataParallel 保存的权重
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict)
    print(f"加载 checkpoint: {checkpoint_path}")
    print(f"训练 Epoch: {checkpoint.get('epoch', 'N/A')}")
    
    # 创建损失函数
    criterion = get_loss_function(config)
    
    # 验证
    print("\n开始验证...")
    results = validate_model(model, val_loader, criterion, device)
    
    # 打印结果
    print_results(results)
    
    # 保存结果
    save_dir = os.path.dirname(checkpoint_path)
    save_path = os.path.join(save_dir, 'validation_results.json')
    save_results(results, save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="验证 2.5D CT 分割模型")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="配置文件路径")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型 checkpoint 路径")
    parser.add_argument("--device", type=str, default="cuda", help="计算设备")
    
    args = parser.parse_args()
    main(args.config, args.checkpoint, args.device)
