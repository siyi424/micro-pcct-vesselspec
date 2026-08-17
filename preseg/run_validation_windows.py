"""PreSeg-2.5D 完整验证脚本 - Windows环境
使用方法: python run_validation_windows.py --checkpoint outputs/checkpoints/best_model.pth
"""
import os
import sys
import yaml
import json
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import get_datasets
from src.model import create_model
from src.losses import get_loss_function
from src.metrics import MetricsTracker


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """完整验证"""
    model.eval()
    metrics_tracker = MetricsTracker()
    
    print(f"验证中 (共 {len(dataloader)} 个 batch, {len(dataloader.dataset)} 个样本)...")
    
    for batch in tqdm(dataloader, desc="验证进度"):
        images = batch['image'].to(device)
        target_intra = batch['mask_intracranial'].to(device)
        target_bone = batch['mask_bone'].to(device)
        
        predictions = model(images)
        
        pred_intra = torch.sigmoid(predictions['intracranial'])
        pred_bone = torch.sigmoid(predictions['bone'])
        
        metrics_tracker.update(pred_intra, target_intra, pred_bone, target_bone)
    
    return metrics_tracker.get_average()


def print_results(metrics):
    """打印结果表格"""
    print("\n" + "="*70)
    print("PreSeg-2.5D 模型验证结果")
    print("="*70)
    print(f"\n{'分割目标':<20} {'Dice':<10} {'IoU':<10} {'Precision':<12} {'Recall':<10}")
    print("-"*70)
    print(f"{'颅内区域 (Intracranial)':<20} "
          f"{metrics['dice_intracranial']:<10.4f} "
          f"{metrics['iou_intracranial']:<10.4f} "
          f"{metrics['precision_intracranial']:<12.4f} "
          f"{metrics['recall_intracranial']:<10.4f}")
    print(f"{'颅骨区域 (Bone)':<20} "
          f"{metrics['dice_bone']:<10.4f} "
          f"{metrics['iou_bone']:<10.4f} "
          f"{metrics['precision_bone']:<12.4f} "
          f"{metrics['recall_bone']:<10.4f}")
    print("="*70)


def main(checkpoint_path='outputs/checkpoints/best_model.pth'):
    # 加载配置
    config_path = 'configs/config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 加载数据集
    print("\n加载数据集...")
    print(f"验证集路径: {config['data']['val_total_dir']}")
    
    try:
        _, val_dataset = get_datasets(config)
    except Exception as e:
        print(f"加载数据集失败: {e}")
        print("请检查 configs/config.yaml 中的数据路径是否正确")
        return
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0,  # Windows下设为0避免多进程问题
        pin_memory=True if device.type == 'cuda' else False
    )
    print(f"验证样本数: {len(val_dataset)}")
    
    # 创建模型
    print("\n加载模型...")
    model = create_model(config)
    model = model.to(device)
    
    if not os.path.exists(checkpoint_path):
        print(f"错误: 找不到检查点文件 {checkpoint_path}")
        return
    
    # 加载检查点
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint['model_state_dict']
        
        # 处理 DataParallel 保存的权重
        if list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k[7:]: v for k, v in state_dict.items()}
        
        model.load_state_dict(state_dict)
        print(f"加载检查点: {checkpoint_path}")
        print(f"训练轮次: {checkpoint.get('epoch', 'N/A')}")
    except Exception as e:
        print(f"加载检查点失败: {e}")
        return
    
    criterion = get_loss_function(config)
    
    # 运行验证
    print("\n开始验证...")
    metrics = validate(model, val_loader, criterion, device)
    
    # 打印结果
    print_results(metrics)
    
    # 保存结果
    results = {
        'model': 'PreSeg-2.5D',
        'backbone': config['model']['backbone'],
        'validation_samples': len(val_dataset),
        'intracranial': {
            'dice': round(metrics['dice_intracranial'], 4),
            'iou': round(metrics['iou_intracranial'], 4),
            'precision': round(metrics['precision_intracranial'], 4),
            'recall': round(metrics['recall_intracranial'], 4)
        },
        'bone': {
            'dice': round(metrics['dice_bone'], 4),
            'iou': round(metrics['iou_bone'], 4),
            'precision': round(metrics['precision_bone'], 4),
            'recall': round(metrics['recall_bone'], 4)
        }
    }
    
    output_file = 'validation_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n详细结果已保存到: {output_file}")
    
    # 同时输出Markdown表格格式，方便直接复制到论文
    print("\n" + "="*70)
    print("Markdown表格格式 (可直接复制到论文):")
    print("="*70)
    print("| 分割目标 | Dice | IoU | Precision | Recall |")
    print("|---------|------|-----|-----------|--------|")
    print(f"| 颅内区域 (Intracranial) | {metrics['dice_intracranial']:.4f} | {metrics['iou_intracranial']:.4f} | {metrics['precision_intracranial']:.4f} | {metrics['recall_intracranial']:.4f} |")
    print(f"| 颅骨区域 (Bone) | {metrics['dice_bone']:.4f} | {metrics['iou_bone']:.4f} | {metrics['precision_bone']:.4f} | {metrics['recall_bone']:.4f} |")
    print("="*70)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='PreSeg-2.5D 模型验证')
    parser.add_argument('--checkpoint', type=str, default='outputs/checkpoints/best_model.pth',
                       help='模型检查点路径')
    args = parser.parse_args()
    
    main(args.checkpoint)
