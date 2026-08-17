"""完整验证脚本"""
import os
import sys
import yaml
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
    
    print(f"验证中 (共{len(dataloader)}个batch)...")
    for batch in tqdm(dataloader, desc="验证"):
        images = batch['image'].to(device)
        target_intra = batch['mask_intracranial'].to(device)
        target_bone = batch['mask_bone'].to(device)
        
        predictions = model(images)
        
        pred_intra = torch.sigmoid(predictions['intracranial'])
        pred_bone = torch.sigmoid(predictions['bone'])
        
        metrics_tracker.update(pred_intra, target_intra, pred_bone, target_bone)
    
    return metrics_tracker.get_average()

def main():
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    print("\n加载数据集...")
    _, val_dataset = get_datasets(config)
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    print(f"验证样本数: {len(val_dataset)}")
    
    print("\n加载模型...")
    model = create_model(config)
    model = model.to(device)
    
    checkpoint = torch.load('outputs/checkpoints/best_model.pth', 
                          map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    
    criterion = get_loss_function(config)
    
    print("\n开始完整验证...")
    metrics = validate(model, val_loader, criterion, device)
    
    print("\n" + "="*60)
    print("PreSeg-2.5D 完整验证结果")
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
    
    # 保存结果
    import json
    results = {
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
    with open('validation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\n结果已保存到 validation_results.json")

if __name__ == "__main__":
    main()
