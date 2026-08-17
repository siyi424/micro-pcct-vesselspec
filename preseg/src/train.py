"""
训练脚本
支持双分支分割模型的训练、验证和 checkpoint 保存
"""

import os
import sys
import yaml
import time
import argparse
from datetime import datetime
from typing import Dict, Optional
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import get_datasets
from src.model import create_model
from src.losses import get_loss_function
from src.metrics import MetricsTracker


def get_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """创建优化器"""
    train_cfg = config["training"]
    lr = float(train_cfg["learning_rate"])
    weight_decay = float(train_cfg["weight_decay"])
    optimizer_name = train_cfg["optimizer"].lower()
    
    if optimizer_name == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    elif optimizer_name == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    elif optimizer_name == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"不支持的优化器: {optimizer_name}")
    
    return optimizer


def get_scheduler(optimizer: optim.Optimizer, config: dict, num_epochs: int) -> Optional[optim.lr_scheduler._LRScheduler]:
    """创建学习率调度器"""
    train_cfg = config["training"]
    scheduler_name = train_cfg["scheduler"].lower()
    
    if scheduler_name == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=1e-7
        )
    elif scheduler_name == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=num_epochs // 3,
            gamma=0.1
        )
    elif scheduler_name == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
    else:
        scheduler = None
    
    return scheduler


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    writer: Optional[SummaryWriter] = None,
    log_interval: int = 10
) -> Dict[str, float]:
    """训练一个 epoch"""
    model.train()
    
    losses = defaultdict(list)
    metrics_tracker = MetricsTracker()
    
    for batch_idx, batch in enumerate(dataloader):
        # 数据移动到设备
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
        loss = loss_dict['total']
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪（防止爆炸）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # 记录损失
        losses['total'].append(loss_dict['total'].item())
        losses['intracranial'].append(loss_dict['intracranial'].item())
        losses['bone'].append(loss_dict['bone'].item())
        
        # 计算指标
        with torch.no_grad():
            pred_intra = torch.sigmoid(predictions['intracranial'])
            pred_bone = torch.sigmoid(predictions['bone'])
            
            metrics_tracker.update(
                pred_intra, target_intra,
                pred_bone, target_bone
            )
        
        # 打印日志
        if batch_idx % log_interval == 0:
            print(f"  Batch [{batch_idx}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f} "
                  f"(Intra: {loss_dict['intracranial'].item():.4f}, "
                  f"Bone: {loss_dict['bone'].item():.4f})")
    
    # 计算平均损失和指标
    avg_losses = {k: np.mean(v) for k, v in losses.items()}
    metrics = metrics_tracker.get_average()
    
    # 记录到 tensorboard
    if writer is not None:
        writer.add_scalar('Train/Loss_Total', avg_losses['total'], epoch)
        writer.add_scalar('Train/Loss_Intracranial', avg_losses['intracranial'], epoch)
        writer.add_scalar('Train/Loss_Bone', avg_losses['bone'], epoch)
        writer.add_scalar('Train/Dice_Intracranial', metrics['dice_intracranial'], epoch)
        writer.add_scalar('Train/Dice_Bone', metrics['dice_bone'], epoch)
    
    return {**avg_losses, **metrics}


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion,
    device: torch.device,
    epoch: int,
    writer: Optional[SummaryWriter] = None,
    log_interval: int = 50
) -> Dict[str, float]:
    """验证"""
    model.eval()
    
    losses = defaultdict(list)
    metrics_tracker = MetricsTracker()
    
    print(f"  开始验证... (共 {len(dataloader)} 个 batch)")
    
    for batch_idx, batch in enumerate(dataloader, 1):
        images = batch['image'].to(device)
        target_intra = batch['mask_intracranial'].to(device)
        target_bone = batch['mask_bone'].to(device)
        
        predictions = model(images)
        
        targets = {
            'mask_intracranial': target_intra,
            'mask_bone': target_bone
        }
        
        loss_dict = criterion(predictions, targets)
        
        losses['total'].append(loss_dict['total'].item())
        losses['intracranial'].append(loss_dict['intracranial'].item())
        losses['bone'].append(loss_dict['bone'].item())
        
        # 计算指标
        pred_intra = torch.sigmoid(predictions['intracranial'])
        pred_bone = torch.sigmoid(predictions['bone'])
        
        metrics_tracker.update(
            pred_intra, target_intra,
            pred_bone, target_bone
        )
        
        # 打印验证进度
        if batch_idx % log_interval == 0 or batch_idx == len(dataloader):
            print(f"    Val Batch [{batch_idx}/{len(dataloader)}] "
                  f"Loss: {loss_dict['total'].item():.4f}")
    
    avg_losses = {k: np.mean(v) for k, v in losses.items()}
    metrics = metrics_tracker.get_average()
    
    # 记录到 tensorboard
    if writer is not None:
        writer.add_scalar('Val/Loss_Total', avg_losses['total'], epoch)
        writer.add_scalar('Val/Loss_Intracranial', avg_losses['intracranial'], epoch)
        writer.add_scalar('Val/Loss_Bone', avg_losses['bone'], epoch)
        writer.add_scalar('Val/Dice_Intracranial', metrics['dice_intracranial'], epoch)
        writer.add_scalar('Val/Dice_Bone', metrics['dice_bone'], epoch)
    
    return {**avg_losses, **metrics}


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    best_metric: float,
    save_path: str
):
    """保存 checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_metric': best_metric
    }
    torch.save(checkpoint, save_path)
    print(f"  Checkpoint saved: {save_path}")


def main(config_path: str):
    """主训练函数"""
    
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建输出目录
    save_dir = config['checkpoint']['save_dir']
    log_dir = config['logging']['log_dir']
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建 TensorBoard writer
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(os.path.join(log_dir, f"run_{timestamp}"))
    
    # 创建数据集
    print("\n[1/4] 加载数据集...")
    train_dataset, val_dataset = get_datasets(config)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )
    
    print(f"  训练样本: {len(train_dataset)}")
    print(f"  验证样本: {len(val_dataset)}")
    
    # 创建模型
    print("\n[2/4] 创建模型...")
    model = create_model(config)
    model = model.to(device)
    
    # 多 GPU 支持
    if torch.cuda.device_count() > 1:
        print(f"  使用 {torch.cuda.device_count()} 个 GPU")
        model = nn.DataParallel(model)
    
    # 创建损失函数和优化器
    print("\n[3/4] 创建损失函数和优化器...")
    criterion = get_loss_function(config)
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config, config['training']['num_epochs'])
    
    # 恢复训练（如果指定）
    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    
    resume_path = config['checkpoint']['resume']
    if resume_path and os.path.exists(resume_path):
        print(f"  恢复训练: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_metric']
    
    # 训练循环
    print("\n[4/4] 开始训练...")
    num_epochs = config['training']['num_epochs']
    log_interval = config['logging']['log_interval']
    
    for epoch in range(start_epoch, num_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"{'='*60}")
        
        # 训练
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch, writer, log_interval
        )
        
        print(f"\n  训练结果:")
        print(f"    Loss: {train_metrics['total']:.4f} "
              f"(Intra: {train_metrics['intracranial']:.4f}, "
              f"Bone: {train_metrics['bone']:.4f})")
        print(f"    Dice Intracranial: {train_metrics['dice_intracranial']:.4f}")
        print(f"    Dice Bone: {train_metrics['dice_bone']:.4f}")
        
        # 验证
        val_metrics = validate(model, val_loader, criterion, device, epoch, writer, log_interval)
        
        print(f"\n  验证结果:")
        print(f"    Loss: {val_metrics['total']:.4f} "
              f"(Intra: {val_metrics['intracranial']:.4f}, "
              f"Bone: {val_metrics['bone']:.4f})")
        print(f"    Dice Intracranial: {val_metrics['dice_intracranial']:.4f}")
        print(f"    Dice Bone: {val_metrics['dice_bone']:.4f}")
        
        # 学习率调整
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Train/Learning_Rate', current_lr, epoch)
        
        if scheduler is not None:
            if config['training']['scheduler'] == 'plateau':
                scheduler.step(val_metrics['total'])
            else:
                scheduler.step()
        
        # 保存 checkpoint
        is_best = val_metrics['total'] < best_val_loss
        if is_best:
            best_val_loss = val_metrics['total']
            patience_counter = 0
            
            # 保存最佳模型
            if config['checkpoint']['keep_best']:
                best_path = os.path.join(save_dir, 'best_model.pth')
                save_checkpoint(model, optimizer, epoch, best_val_loss, best_path)
        else:
            patience_counter += 1
        
        # 定期保存
        if (epoch + 1) % config['checkpoint']['save_freq'] == 0:
            epoch_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1:03d}.pth')
            save_checkpoint(model, optimizer, epoch, best_val_loss, epoch_path)
        
        # 保存最新模型
        latest_path = os.path.join(save_dir, 'latest_model.pth')
        save_checkpoint(model, optimizer, epoch, best_val_loss, latest_path)
        
        # 早停检查
        if config['training']['early_stopping']['enabled']:
            if patience_counter >= config['training']['early_stopping']['patience']:
                print(f"\n早停触发！验证损失 {patience_counter} 个 epoch 未改善。")
                break
    
    print("\n" + "="*60)
    print("训练完成!")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    print("="*60)
    
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2.5D CT 分割模型训练")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="配置文件路径"
    )
    
    args = parser.parse_args()
    main(args.config)
