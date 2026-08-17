"""
可视化工具
用于可视化训练结果、数据增强效果等
"""

import os
import sys
import yaml
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import CT2p5DDataset, get_transforms


def visualize_dataset_samples(dataset, num_samples=4, save_path=None):
    """
    可视化数据集中的样本
    
    Args:
        dataset: CT2p5DDataset 实例
        num_samples: 要可视化的样本数
        save_path: 保存路径（可选）
    """
    fig = plt.figure(figsize=(20, 4 * num_samples))
    gs = GridSpec(num_samples, 6, figure=fig)
    
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        image = sample['image'].numpy()  # [6, H, W]
        mask_intra = sample['mask_intracranial'].numpy()  # [H, W]
        mask_bone = sample['mask_bone'].numpy()  # [H, W]
        
        # 6 通道输入可视化
        titles = ['Total i-1', 'Total i', 'Total i+1', 
                  'Calcium i-1', 'Calcium i', 'Calcium i+1']
        
        for j in range(6):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(image[j], cmap='gray')
            ax.set_title(titles[j] if i == 0 else '')
            ax.axis('off')
        
        # 叠加掩码显示
        ax_intra = fig.add_subplot(gs[i, 4])
        overlay_intra = create_overlay(image[1], mask_intra, color=[0, 255, 0])
        ax_intra.imshow(overlay_intra)
        ax_intra.set_title('Intracranial GT' if i == 0 else '')
        ax_intra.axis('off')
        
        ax_bone = fig.add_subplot(gs[i, 5])
        overlay_bone = create_overlay(image[1], mask_bone, color=[255, 0, 0])
        ax_bone.imshow(overlay_bone)
        ax_bone.set_title('Bone GT' if i == 0 else '')
        ax_bone.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"可视化结果已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_overlay(image, mask, color=[0, 255, 0], alpha=0.5):
    """
    创建叠加图
    
    Args:
        image: [H, W] 灰度图
        mask: [H, W] 二值掩码
        color: 掩码颜色 [R, G, B]
        alpha: 透明度
    """
    # 归一化到 0-255
    if image.max() <= 1.0:
        img_uint8 = (image * 255).astype(np.uint8)
    else:
        img_uint8 = image.astype(np.uint8)
    
    # 转为 3 通道
    img_rgb = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2RGB)
    
    # 创建彩色掩码
    mask_colored = np.zeros_like(img_rgb)
    mask_binary = (mask > 0.5).astype(np.uint8)
    mask_colored[mask_binary == 1] = color
    
    # 叠加
    overlay = cv2.addWeighted(img_rgb, 1 - alpha, mask_colored, alpha, 0)
    
    return overlay


def visualize_augmentation(dataset, index=0, num_aug=4, save_path=None):
    """
    可视化数据增强效果
    
    Args:
        dataset: 数据集实例
        index: 样本索引
        num_aug: 增强次数
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, num_aug, figsize=(4 * num_aug, 8))
    
    for i in range(num_aug):
        sample = dataset[index]
        image = sample['image'].numpy()
        mask_intra = sample['mask_intracranial'].numpy()
        mask_bone = sample['mask_bone'].numpy()
        
        # 显示中间帧
        ax_img = axes[0, i]
        overlay = create_overlay(image[1], mask_intra, color=[0, 255, 0])
        overlay = create_overlay(overlay[:, :, 0], mask_bone, color=[255, 0, 0])
        ax_img.imshow(overlay)
        ax_img.set_title(f'Aug {i+1}')
        ax_img.axis('off')
        
        # 显示掩码
        ax_mask = axes[1, i]
        mask_combined = np.zeros((*mask_intra.shape, 3))
        mask_combined[mask_intra > 0.5] = [0, 1, 0]  # 绿色 - Intracranial
        mask_combined[mask_bone > 0.5] = [1, 0, 0]   # 红色 - Bone
        ax_mask.imshow(mask_combined)
        ax_mask.set_title('Masks')
        ax_mask.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"增强可视化已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def compare_predictions(
    image_path,
    mask_intra_gt_path,
    mask_bone_gt_path,
    mask_intra_pred_path,
    mask_bone_pred_path,
    save_path=None
):
    """
    对比 GT 和预测结果
    
    Args:
        image_path: 原始图像路径
        mask_intra_gt_path: 颅内区域 GT 路径
        mask_bone_gt_path: 颅骨区域 GT 路径
        mask_intra_pred_path: 颅内区域预测路径
        mask_bone_pred_path: 颅骨区域预测路径
        save_path: 保存路径
    """
    # 读取图像
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    mask_intra_gt = cv2.imread(mask_intra_gt_path, cv2.IMREAD_GRAYSCALE)
    mask_bone_gt = cv2.imread(mask_bone_gt_path, cv2.IMREAD_GRAYSCALE)
    mask_intra_pred = cv2.imread(mask_intra_pred_path, cv2.IMREAD_GRAYSCALE)
    mask_bone_pred = cv2.imread(mask_bone_pred_path, cv2.IMREAD_GRAYSCALE)
    
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 原始图像
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # GT Intracranial
    overlay_intra_gt = create_overlay(image, mask_intra_gt / 255.0, color=[0, 255, 0])
    axes[0, 1].imshow(overlay_intra_gt)
    axes[0, 1].set_title('GT Intracranial')
    axes[0, 1].axis('off')
    
    # GT Bone
    overlay_bone_gt = create_overlay(image, mask_bone_gt / 255.0, color=[255, 0, 0])
    axes[0, 2].imshow(overlay_bone_gt)
    axes[0, 2].set_title('GT Bone')
    axes[0, 2].axis('off')
    
    # 预测 Intracranial
    overlay_intra_pred = create_overlay(image, mask_intra_pred / 255.0, color=[0, 255, 0])
    axes[1, 1].imshow(overlay_intra_pred)
    axes[1, 1].set_title('Pred Intracranial')
    axes[1, 1].axis('off')
    
    # 预测 Bone
    overlay_bone_pred = create_overlay(image, mask_bone_pred / 255.0, color=[255, 0, 0])
    axes[1, 2].imshow(overlay_bone_pred)
    axes[1, 2].set_title('Pred Bone')
    axes[1, 2].axis('off')
    
    # 隐藏左下角
    axes[1, 0].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"对比图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_curves(log_dir, save_path=None):
    """
    绘制训练曲线（需要从 TensorBoard 日志读取）
    
    Args:
        log_dir: TensorBoard 日志目录
        save_path: 保存路径
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
        
        # 找到事件文件
        event_files = [f for f in os.listdir(log_dir) if 'tfevents' in f]
        if not event_files:
            print(f"未找到 TensorBoard 事件文件: {log_dir}")
            return
        
        event_file = os.path.join(log_dir, event_files[0])
        ea = event_accumulator.EventAccumulator(event_file)
        ea.Reload()
        
        # 获取可用的 tags
        tags = ea.Tags()['scalars']
        
        # 绘制损失曲线
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 总损失
        if 'Train/Loss_Total' in tags and 'Val/Loss_Total' in tags:
            train_loss = ea.Scalars('Train/Loss_Total')
            val_loss = ea.Scalars('Val/Loss_Total')
            
            axes[0, 0].plot([x.step for x in train_loss], [x.value for x in train_loss], label='Train')
            axes[0, 0].plot([x.step for x in val_loss], [x.value for x in val_loss], label='Val')
            axes[0, 0].set_title('Total Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        # Dice Intracranial
        if 'Train/Dice_Intracranial' in tags and 'Val/Dice_Intracranial' in tags:
            train_dice = ea.Scalars('Train/Dice_Intracranial')
            val_dice = ea.Scalars('Val/Dice_Intracranial')
            
            axes[0, 1].plot([x.step for x in train_dice], [x.value for x in train_dice], label='Train')
            axes[0, 1].plot([x.step for x in val_dice], [x.value for x in val_dice], label='Val')
            axes[0, 1].set_title('Dice Intracranial')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Dice')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # Dice Bone
        if 'Train/Dice_Bone' in tags and 'Val/Dice_Bone' in tags:
            train_dice = ea.Scalars('Train/Dice_Bone')
            val_dice = ea.Scalars('Val/Dice_Bone')
            
            axes[1, 0].plot([x.step for x in train_dice], [x.value for x in train_dice], label='Train')
            axes[1, 0].plot([x.step for x in val_dice], [x.value for x in val_dice], label='Val')
            axes[1, 0].set_title('Dice Bone')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Dice')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # 学习率
        if 'Train/Learning_Rate' in tags:
            lr = ea.Scalars('Train/Learning_Rate')
            axes[1, 1].plot([x.step for x in lr], [x.value for x in lr])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('LR')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"训练曲线已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
    except Exception as e:
        print(f"读取 TensorBoard 日志失败: {e}")


def main():
    parser = argparse.ArgumentParser(description="可视化工具")
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='配置文件路径')
    parser.add_argument('--mode', type=str, required=True, 
                       choices=['dataset', 'augmentation', 'compare', 'curves'],
                       help='可视化模式')
    parser.add_argument('--output', type=str, default='visualization.png', help='输出路径')
    parser.add_argument('--num_samples', type=int, default=4, help='样本数')
    
    args = parser.parse_args()
    
    if args.mode == 'dataset':
        # 加载配置和数据集
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        
        transform = get_transforms(
            tuple(config['data']['img_size']),
            augmentation=False,
            mode='train'
        )
        
        dataset = CT2p5DDataset(
            total_dir=config['data']['total_dir'],
            calcium_dir=config['data']['calcium_dir'],
            mask_intracranial_dir=config['data']['mask_intracranial_dir'],
            mask_bone_dir=config['data']['mask_bone_dir'],
            num_slices=config['data']['num_slices'],
            transform=transform,
            mode='train'
        )
        
        visualize_dataset_samples(dataset, args.num_samples, args.output)
    
    elif args.mode == 'curves':
        log_dir = 'outputs/logs'
        if os.path.exists(log_dir):
            # 找到最新的 run
            runs = [d for d in os.listdir(log_dir) if os.path.isdir(os.path.join(log_dir, d))]
            if runs:
                latest_run = sorted(runs)[-1]
                plot_training_curves(os.path.join(log_dir, latest_run), args.output)


if __name__ == '__main__':
    main()
