"""
评估指标模块
实现 Dice、IoU 等分割指标
"""

import torch
import numpy as np
from typing import Dict, List


class MetricsTracker:
    """
    跟踪双分支分割指标
    """
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        """重置所有指标"""
        self.dice_intra_list = []
        self.dice_bone_list = []
        self.iou_intra_list = []
        self.iou_bone_list = []
        self.precision_intra_list = []
        self.precision_bone_list = []
        self.recall_intra_list = []
        self.recall_bone_list = []
    
    @staticmethod
    def dice_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
        """计算 Dice 系数"""
        pred = pred.flatten()
        target = target.flatten()
        
        intersection = (pred * target).sum()
        return (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    @staticmethod
    def iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
        """计算 IoU (Jaccard) 系数"""
        pred = pred.flatten()
        target = target.flatten()
        
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection
        return (intersection + smooth) / (union + smooth)
    
    @staticmethod
    def precision_recall(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> tuple:
        """计算精确率和召回率"""
        pred = pred.flatten()
        target = target.flatten()
        
        tp = (pred * target).sum()
        fp = (pred * (1 - target)).sum()
        fn = ((1 - pred) * target).sum()
        
        precision = (tp + smooth) / (tp + fp + smooth)
        recall = (tp + smooth) / (tp + fn + smooth)
        
        return precision.item(), recall.item()
    
    def update(
        self,
        pred_intra: torch.Tensor,
        target_intra: torch.Tensor,
        pred_bone: torch.Tensor,
        target_bone: torch.Tensor
    ):
        """
        更新指标
        
        Args:
            pred_intra: [B, 1, H, W] 或 [B, H, W]
            target_intra: [B, 1, H, W] 或 [B, H, W]
            pred_bone: [B, 1, H, W] 或 [B, H, W]
            target_bone: [B, 1, H, W] 或 [B, H, W]
        """
        # 确保维度正确
        if pred_intra.dim() == 4:
            pred_intra = pred_intra.squeeze(1)
        if target_intra.dim() == 4:
            target_intra = target_intra.squeeze(1)
        if pred_bone.dim() == 4:
            pred_bone = pred_bone.squeeze(1)
        if target_bone.dim() == 4:
            target_bone = target_bone.squeeze(1)
        
        # 二值化预测
        pred_intra_bin = (pred_intra > self.threshold).float()
        pred_bone_bin = (pred_bone > self.threshold).float()
        
        # 计算 batch 中每个样本的指标
        batch_size = pred_intra.shape[0]
        for i in range(batch_size):
            # Dice
            self.dice_intra_list.append(
                self.dice_score(pred_intra_bin[i], target_intra[i]).item()
            )
            self.dice_bone_list.append(
                self.dice_score(pred_bone_bin[i], target_bone[i]).item()
            )
            
            # IoU
            self.iou_intra_list.append(
                self.iou_score(pred_intra_bin[i], target_intra[i]).item()
            )
            self.iou_bone_list.append(
                self.iou_score(pred_bone_bin[i], target_bone[i]).item()
            )
            
            # Precision & Recall
            p_intra, r_intra = self.precision_recall(pred_intra_bin[i], target_intra[i])
            p_bone, r_bone = self.precision_recall(pred_bone_bin[i], target_bone[i])
            
            self.precision_intra_list.append(p_intra)
            self.precision_bone_list.append(p_bone)
            self.recall_intra_list.append(r_intra)
            self.recall_bone_list.append(r_bone)
    
    def get_average(self) -> Dict[str, float]:
        """获取平均指标"""
        return {
            'dice_intracranial': np.mean(self.dice_intra_list) if self.dice_intra_list else 0.0,
            'dice_bone': np.mean(self.dice_bone_list) if self.dice_bone_list else 0.0,
            'iou_intracranial': np.mean(self.iou_intra_list) if self.iou_intra_list else 0.0,
            'iou_bone': np.mean(self.iou_bone_list) if self.iou_bone_list else 0.0,
            'precision_intracranial': np.mean(self.precision_intra_list) if self.precision_intra_list else 0.0,
            'precision_bone': np.mean(self.precision_bone_list) if self.precision_bone_list else 0.0,
            'recall_intracranial': np.mean(self.recall_intra_list) if self.recall_intra_list else 0.0,
            'recall_bone': np.mean(self.recall_bone_list) if self.recall_bone_list else 0.0,
        }
    
    def get_std(self) -> Dict[str, float]:
        """获取指标的标准差"""
        return {
            'dice_intracranial_std': np.std(self.dice_intra_list) if self.dice_intra_list else 0.0,
            'dice_bone_std': np.std(self.dice_bone_list) if self.dice_bone_list else 0.0,
        }


def compute_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    计算单个样本的评估指标
    
    Args:
        pred: [H, W] 预测概率图
        target: [H, W] 目标掩码
        threshold: 二值化阈值
    
    Returns:
        dict: 包含 dice, iou, precision, recall 的字典
    """
    pred_bin = (pred > threshold).astype(np.float32)
    target = target.astype(np.float32)
    
    smooth = 1e-6
    
    # Flatten
    pred_flat = pred_bin.flatten()
    target_flat = target.flatten()
    
    # 交集和并集
    intersection = (pred_flat * target_flat).sum()
    pred_sum = pred_flat.sum()
    target_sum = target_flat.sum()
    union = pred_sum + target_sum - intersection
    
    # Dice
    dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    
    # IoU
    iou = (intersection + smooth) / (union + smooth)
    
    # Precision & Recall
    tp = intersection
    fp = pred_sum - intersection
    fn = target_sum - intersection
    
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    
    return {
        'dice': dice,
        'iou': iou,
        'precision': precision,
        'recall': recall,
        'accuracy': (pred_flat == target_flat).mean()
    }


# ==================== 测试代码 ====================
if __name__ == "__main__":
    # 测试 MetricsTracker
    tracker = MetricsTracker()
    
    # 模拟数据
    batch_size = 4
    pred_intra = torch.rand(batch_size, 1, 256, 256)
    target_intra = torch.randint(0, 2, (batch_size, 1, 256, 256)).float()
    pred_bone = torch.rand(batch_size, 1, 256, 256)
    target_bone = torch.randint(0, 2, (batch_size, 1, 256, 256)).float()
    
    tracker.update(pred_intra, target_intra, pred_bone, target_bone)
    
    metrics = tracker.get_average()
    print("[测试结果]")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # 测试 compute_metrics
    pred_np = np.random.rand(256, 256)
    target_np = np.random.randint(0, 2, (256, 256)).astype(np.float32)
    
    single_metrics = compute_metrics(pred_np, target_np)
    print("\n[单样本指标]")
    for k, v in single_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nMetrics module loaded successfully!")
