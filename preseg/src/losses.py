"""
损失函数模块
实现 Dice Loss + BCE Loss 的组合损失，支持双分支权重平衡
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation
    
    Args:
        smooth: 平滑因子，防止除零
        reduction: 降维方式 ('mean', 'sum', 'none')
    """
    
    def __init__(self, smooth: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, C, H, W] - 未经过 sigmoid 的预测值
            target: [B, C, H, W] - 目标掩码
        """
        # 应用 sigmoid
        pred = torch.sigmoid(pred)
        
        # 展平
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)
        
        # 计算交集和并集
        intersection = (pred * target).sum(dim=1)
        pred_sum = pred.sum(dim=1)
        target_sum = target.sum(dim=1)
        
        # Dice 系数
        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        
        # Dice Loss = 1 - Dice
        loss = 1.0 - dice
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class DiceBCELoss(nn.Module):
    """
    Dice Loss + BCE Loss 组合
    
    Args:
        dice_weight: Dice Loss 权重
        bce_weight: BCE Loss 权重
        smooth: Dice Loss 平滑因子
    """
    
    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        smooth: float = 1e-6
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, C, H, W]
            target: [B, C, H, W]
        """
        dice = self.dice_loss(pred, target)
        bce = self.bce_loss(pred, target)
        
        return self.dice_weight * dice + self.bce_weight * bce


class DualBranchLoss(nn.Module):
    """
    双分支组合损失函数
    
    支持：
    - 颅内分支和颅骨分支的独立损失计算
    - 可配置的各分支权重
    - Dice + BCE 组合损失
    
    Args:
        intra_weight: 颅内分支权重
        bone_weight: 颅骨分支权重
        dice_weight: Dice Loss 在组合中的权重
        bce_weight: BCE Loss 在组合中的权重
    """
    
    def __init__(
        self,
        intra_weight: float = 1.0,
        bone_weight: float = 1.0,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        smooth: float = 1e-6
    ):
        super().__init__()
        
        self.intra_weight = intra_weight
        self.bone_weight = bone_weight
        
        # 两个分支使用相同的损失函数
        self.loss_fn = DiceBCELoss(
            dice_weight=dice_weight,
            bce_weight=bce_weight,
            smooth=smooth
        )
        
        print(f"[DualBranchLoss] 配置:")
        print(f"  颅内分支权重: {intra_weight}")
        print(f"  颅骨分支权重: {bone_weight}")
        print(f"  Dice 权重: {dice_weight}")
        print(f"  BCE 权重: {bce_weight}")
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        计算双分支损失
        
        Args:
            predictions: {
                'intracranial': [B, 1, H, W],
                'bone': [B, 1, H, W]
            }
            targets: {
                'mask_intracranial': [B, H, W] 或 [B, 1, H, W],
                'mask_bone': [B, H, W] 或 [B, 1, H, W]
            }
        
        Returns:
            dict: {
                'total': 总损失,
                'intracranial': 颅内分支损失,
                'bone': 颅骨分支损失
            }
        """
        # 确保目标维度正确 [B, 1, H, W]
        target_intra = targets['mask_intracranial']
        target_bone = targets['mask_bone']
        
        if target_intra.dim() == 3:
            target_intra = target_intra.unsqueeze(1)
        if target_bone.dim() == 3:
            target_bone = target_bone.unsqueeze(1)
        
        # 计算各分支损失
        loss_intra = self.loss_fn(predictions['intracranial'], target_intra)
        loss_bone = self.loss_fn(predictions['bone'], target_bone)
        
        # 加权总损失
        total_loss = self.intra_weight * loss_intra + self.bone_weight * loss_bone
        
        return {
            'total': total_loss,
            'intracranial': loss_intra,
            'bone': loss_bone
        }


class TverskyLoss(nn.Module):
    """
    Tversky Loss - 对 FP 和 FN 给予不同权重
    适用于类别不平衡的情况
    
    Args:
        alpha: False Positive 权重
        beta: False Negative 权重
        smooth: 平滑因子
    """
    
    def __init__(self, alpha: float = 0.7, beta: float = 0.3, smooth: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)
        
        # True Positive, False Positive, False Negative
        TP = (pred * target).sum(dim=1)
        FP = (pred * (1 - target)).sum(dim=1)
        FN = ((1 - pred) * target).sum(dim=1)
        
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        
        return (1 - tversky).mean()


class FocalLoss(nn.Module):
    """
    Focal Loss - 关注难分类样本
    
    Args:
        alpha: 类别权重
        gamma: 聚焦参数
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(pred, target)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


def get_loss_function(config: dict) -> DualBranchLoss:
    """
    根据配置创建损失函数
    
    Args:
        config: 配置字典
    
    Returns:
        DualBranchLoss 实例
    """
    loss_cfg = config["training"]["loss_weights"]
    
    criterion = DualBranchLoss(
        intra_weight=loss_cfg["intracranial"],
        bone_weight=loss_cfg["bone"],
        dice_weight=loss_cfg["dice"],
        bce_weight=loss_cfg["bce"]
    )
    
    return criterion


# ==================== 测试代码 ====================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 模拟数据
    batch_size = 2
    pred_intra = torch.randn(batch_size, 1, 256, 256).to(device)
    pred_bone = torch.randn(batch_size, 1, 256, 256).to(device)
    target_intra = torch.randint(0, 2, (batch_size, 256, 256)).float().to(device)
    target_bone = torch.randint(0, 2, (batch_size, 256, 256)).float().to(device)
    
    predictions = {
        'intracranial': pred_intra,
        'bone': pred_bone
    }
    targets = {
        'mask_intracranial': target_intra,
        'mask_bone': target_bone
    }
    
    # 测试 DualBranchLoss
    criterion = DualBranchLoss(
        intra_weight=1.0,
        bone_weight=1.0,
        dice_weight=0.5,
        bce_weight=0.5
    ).to(device)
    
    losses = criterion(predictions, targets)
    
    print(f"\n[测试结果]")
    print(f"  总损失: {losses['total'].item():.4f}")
    print(f"  颅内损失: {losses['intracranial'].item():.4f}")
    print(f"  颅骨损失: {losses['bone'].item():.4f}")
    
    print("\nLosses module loaded successfully!")
