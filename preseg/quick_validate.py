"""快速验证脚本 - 验证部分样本获取指标"""
import os
import sys
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import get_datasets
from src.model import create_model
from src.losses import get_loss_function
from src.metrics import MetricsTracker

@torch.no_grad()
def quick_validate(model, dataloader, criterion, device):
    """快速验证"""
    model.eval()
    metrics_tracker = MetricsTracker()
    
    print(f"验证中 (共{len(dataloader)}个batch)...")
    for batch_idx, batch in enumerate(dataloader):
        images = batch['image'].to(device)
        target_intra = batch['mask_intracranial'].to(device)
        target_bone = batch['mask_bone'].to(device)
        
        predictions = model(images)
        
        pred_intra = torch.sigmoid(predictions['intracranial'])
        pred_bone = torch.sigmoid(predictions['bone'])
        
        metrics_tracker.update(pred_intra, target_intra, pred_bone, target_bone)
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  进度: {batch_idx + 1}/{len(dataloader)}")
    
    return metrics_tracker.get_average()

def main():
    # 加载配置
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n加载数据集...")
    _, val_dataset = get_datasets(config)
    
    # 只取前200个样本进行快速验证
    subset_size = min(1000, len(val_dataset))
    val_subset = Subset(val_dataset, range(subset_size))
    
    val_loader = DataLoader(
        val_subset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    print(f"验证样本数: {subset_size} (从{len(val_dataset)}中采样)")
    
    # 创建模型
    print("\n加载模型...")
    model = create_model(config)
    model = model.to(device)
    
    checkpoint = torch.load('outputs/checkpoints/best_model.pth', 
                          map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    print(f"加载 checkpoint，训练轮次: {checkpoint.get('epoch', 'N/A')}")
    
    criterion = get_loss_function(config)
    
    # 验证
    print("\n开始验证...")
    metrics = quick_validate(model, val_loader, criterion, device)
    
    # 打印结果
    print("\n" + "="*60)
    print("验证结果 (基于200个样本)")
    print("="*60)
    print(f"\n颅内区域 (Intracranial):")
    print(f"  Dice:      {metrics['dice_intracranial']:.4f}")
    print(f"  IoU:       {metrics['iou_intracranial']:.4f}")
    print(f"  Precision: {metrics['precision_intracranial']:.4f}")
    print(f"  Recall:    {metrics['recall_intracranial']:.4f}")
    
    print(f"\n颅骨区域 (Bone):")
    print(f"  Dice:      {metrics['dice_bone']:.4f}")
    print(f"  IoU:       {metrics['iou_bone']:.4f}")
    print(f"  Precision: {metrics['precision_bone']:.4f}")
    print(f"  Recall:    {metrics['recall_bone']:.4f}")
    print("="*60)
    print("\n注意: 这是基于200个样本的快速验证结果")
    print("      完整验证集(2973样本)结果可能略有不同")

if __name__ == "__main__":
    main()
