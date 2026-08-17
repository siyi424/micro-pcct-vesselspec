"""
2.5D 双分支分割模型定义
基于 segmentation_models_pytorch (SMP)，支持 6 通道输入和双头输出
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import List, Dict, Optional, Tuple


class CustomEncoder(nn.Module):
    """
    自定义编码器，支持 6 通道输入
    通过复制和缩放 ImageNet 预训练权重的第一卷积层实现
    """
    
    def __init__(self, base_encoder: nn.Module, in_channels: int = 6):
        super().__init__()
        self.encoder = base_encoder
        self.in_channels = in_channels
        
        # 修改第一层卷积以支持 6 通道输入
        self._modify_first_conv()
    
    def _modify_first_conv(self):
        """修改编码器第一层以支持多通道输入"""
        encoder = self.encoder
        in_channels = self.in_channels
        
        # 找到第一层卷积
        first_conv = None
        first_conv_name = None
        
        for name, module in encoder.named_modules():
            if isinstance(module, nn.Conv2d):
                first_conv = module
                first_conv_name = name
                break
        
        if first_conv is None:
            raise ValueError("无法找到编码器的第一层卷积")
        
        # 创建新的卷积层
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=first_conv.bias is not None
        )
        
        # 权重初始化策略：复制并平均原始权重的通道
        with torch.no_grad():
            # 原始权重 shape: [out_ch, 3, k, k]
            original_weight = first_conv.weight.data
            
            # 新方法：将 3 通道权重复制并扩展到 6 通道
            # 策略：前 3 通道 = 原始权重 * 0.5，后 3 通道 = 原始权重 * 0.5
            # 这样保持总和不变，同时利用预训练权重
            new_weight = torch.zeros(
                first_conv.out_channels, in_channels,
                first_conv.kernel_size[0], first_conv.kernel_size[1],
                device=original_weight.device, dtype=original_weight.dtype
            )
            
            # 复制到前 3 通道（对应 Total 序列）
            new_weight[:, :3, :, :] = original_weight * 0.5
            # 复制到后 3 通道（对应 Calcium 序列）
            new_weight[:, 3:6, :, :] = original_weight * 0.5
            
            new_conv.weight.data = new_weight
            
            if first_conv.bias is not None:
                new_conv.bias.data = first_conv.bias.data.clone()
        
        # 替换卷积层
        self._set_module(encoder, first_conv_name, new_conv)
        print(f"[CustomEncoder] 修改了 {first_conv_name}: "
              f"{first_conv.in_channels} -> {in_channels} 通道")
    
    def _set_module(self, model: nn.Module, name: str, new_module: nn.Module):
        """通过名称设置模块"""
        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], new_module)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        前向传播
        
        Args:
            x: [B, 6, H, W] - 6通道输入
        
        Returns:
            特征列表，从浅层到深层
        """
        return self.encoder(x)
    
    @property
    def out_channels(self) -> List[int]:
        """返回每层的输出通道数"""
        return self.encoder.out_channels


class DualHeadDecoder(nn.Module):
    """
    双头解码器，分别输出颅内和颅骨分割结果
    """
    
    def __init__(
        self,
        base_decoder: nn.Module,
        num_classes_intracranial: int = 1,
        num_classes_bone: int = 1,
        activation: Optional[str] = None
    ):
        super().__init__()
        
        # 共享的解码器主体（除了最后的分割头）
        self.decoder = base_decoder
        
        # 获取解码器的特征维度
        decoder_channels = base_decoder.channels
        
        # 创建两个独立的分割头
        self.segmentation_head_intracranial = smp.base.SegmentationHead(
            in_channels=decoder_channels,
            out_channels=num_classes_intracranial,
            activation=activation,
            kernel_size=3,
            upsampling=1  # 假设 decoder 已经上采样到原始尺寸
        )
        
        self.segmentation_head_bone = smp.base.SegmentationHead(
            in_channels=decoder_channels,
            out_channels=num_classes_bone,
            activation=activation,
            kernel_size=3,
            upsampling=1
        )
        
        print(f"[DualHeadDecoder] 创建双头分割器:")
        print(f"  - Intracranial: {decoder_channels} -> {num_classes_intracranial}")
        print(f"  - Bone: {decoder_channels} -> {num_classes_bone}")
    
    def forward(self, features: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            features: 编码器输出的特征列表
        
        Returns:
            dict: {
                'intracranial': [B, 1, H, W],
                'bone': [B, 1, H, W]
            }
        """
        # 共享特征解码
        decoder_output = self.decoder(*features)
        
        # 两个独立的分割头
        out_intra = self.segmentation_head_intracranial(decoder_output)
        out_bone = self.segmentation_head_bone(decoder_output)
        
        return {
            'intracranial': out_intra,
            'bone': out_bone
        }


class CT2p5DDualBranchModel(nn.Module):
    """
    2.5D CT 双分支分割模型
    
    特点：
    - 6 通道输入（Total 3帧 + Calcium 3帧）
    - 双头输出（Intracranial + Bone）
    - 基于 SMP 的 U-Net/U-Net++
    """
    
    def __init__(
        self,
        model_name: str = "unet",
        backbone: str = "resnet34",
        in_channels: int = 6,
        num_classes_intracranial: int = 1,
        num_classes_bone: int = 1,
        encoder_weights: str = "imagenet",
        activation: Optional[str] = None
    ):
        super().__init__()
        
        self.model_name = model_name
        self.backbone = backbone
        self.in_channels = in_channels
        
        print(f"[CT2p5DDualBranchModel] 创建模型: {model_name}+{backbone}")
        print(f"  输入通道: {in_channels}")
        print(f"  输出类别: Intracranial={num_classes_intracranial}, Bone={num_classes_bone}")
        
        # 创建基础 SMP 模型（先使用 3 通道获取预训练权重）
        # SMP 使用首字母大写的模型名称 (Unet, UnetPlusPlus, etc.)
        model_name_mapping = {
            'unet': 'Unet',
            'unetplusplus': 'UnetPlusPlus',
            'fpn': 'FPN',
            'pspnet': 'PSPNet',
            'deeplabv3': 'DeepLabV3',
            'deeplabv3plus': 'DeepLabV3Plus',
            'linknet': 'Linknet',
            'manet': 'MAnet',
            'pan': 'PAN',
        }
        smp_model_name = model_name_mapping.get(model_name, model_name.capitalize())
        model_class = getattr(smp, smp_model_name)
        
        base_model = model_class(
            encoder_name=backbone,
            encoder_weights=encoder_weights,
            in_channels=3,  # 先创建 3 通道版本
            classes=1,      # 临时输出类别
        )
        
        # 修改编码器以支持 6 通道
        self.encoder = CustomEncoder(
            base_encoder=base_model.encoder,
            in_channels=in_channels
        )
        
        # 使用原始的 decoder 结构，但后面接双头
        # 我们需要重新创建 decoder，因为它依赖于 encoder 的输出
        encoder_channels = self.encoder.out_channels
        
        # 重新创建 decoder
        if model_name == "unet":
            from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
            self.decoder = UnetDecoder(
                encoder_channels=encoder_channels,
                decoder_channels=(256, 128, 64, 32, 16),
                n_blocks=5,
                use_norm='batchnorm',
                add_center_block=True if "resnet" not in backbone else False,
                attention_type=None
            )
            decoder_out_channels = 16
            
        elif model_name == "unetplusplus":
            from segmentation_models_pytorch.decoders.unetplusplus.decoder import UnetPlusPlusDecoder
            self.decoder = UnetPlusPlusDecoder(
                encoder_channels=encoder_channels,
                decoder_channels=(256, 128, 64, 32, 16),
                n_blocks=5,
                use_norm='batchnorm',
                attention_type=None
            )
            decoder_out_channels = 16
        else:
            raise ValueError(f"不支持的模型: {model_name}")
        
        # 创建双头分割器
        # 注意：U-Net/U-Net++ 解码器已经上采样到原始尺寸，所以 upsampling=1
        self.segmentation_head_intracranial = smp.base.SegmentationHead(
            in_channels=decoder_out_channels,
            out_channels=num_classes_intracranial,
            activation=activation,
            kernel_size=3,
            upsampling=1  # 解码器已上采样到输入尺寸
        )
        
        self.segmentation_head_bone = smp.base.SegmentationHead(
            in_channels=decoder_out_channels,
            out_channels=num_classes_bone,
            activation=activation,
            kernel_size=3,
            upsampling=1  # 解码器已上采样到输入尺寸
        )
        
        # 深监督（可选）- U-Net++ 支持
        self.use_deep_supervision = False
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: [B, 6, H, W] - 6 通道输入
        
        Returns:
            dict: {
                'intracranial': [B, 1, H, W],
                'bone': [B, 1, H, W]
            }
        """
        # 编码器
        features = self.encoder(x)
        
        # 解码器 (SMP 0.5.0+ 需要传入列表)
        decoder_output = self.decoder(features)
        
        # 两个分割头
        out_intra = self.segmentation_head_intracranial(decoder_output)
        out_bone = self.segmentation_head_bone(decoder_output)
        
        return {
            'intracranial': out_intra,
            'bone': out_bone
        }
    
    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """推理模式（自动应用 sigmoid）"""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            return {
                'intracranial': torch.sigmoid(outputs['intracranial']),
                'bone': torch.sigmoid(outputs['bone'])
            }


def create_model(config: dict) -> CT2p5DDualBranchModel:
    """
    根据配置创建模型
    
    Args:
        config: 配置字典
    
    Returns:
        CT2p5DDualBranchModel 实例
    """
    model_cfg = config["model"]
    
    model = CT2p5DDualBranchModel(
        model_name=model_cfg["name"],
        backbone=model_cfg["backbone"],
        in_channels=model_cfg["in_channels"],
        num_classes_intracranial=model_cfg["classes_intracranial"],
        num_classes_bone=model_cfg["classes_bone"],
        encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
        activation=None  # 训练时不使用激活，损失函数会处理
    )
    
    return model


# ==================== 测试代码 ====================
if __name__ == "__main__":
    # 测试模型创建
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 测试配置
    test_config = {
        "model": {
            "name": "unet",
            "backbone": "resnet34",
            "in_channels": 6,
            "classes_intracranial": 1,
            "classes_bone": 1,
            "encoder_weights": "imagenet"
        }
    }
    
    model = create_model(test_config)
    model = model.to(device)
    
    # 测试前向传播
    batch_size = 2
    x = torch.randn(batch_size, 6, 512, 512).to(device)
    
    print("\n[测试] 输入:", x.shape)
    
    outputs = model(x)
    print(f"[测试] Intracranial 输出: {outputs['intracranial'].shape}")
    print(f"[测试] Bone 输出: {outputs['bone'].shape}")
    
    # 测试推理模式
    pred = model.predict(x)
    print(f"[测试] Predict Intracranial: {pred['intracranial'].shape}, range: [{pred['intracranial'].min():.3f}, {pred['intracranial'].max():.3f}]")
    print(f"[测试] Predict Bone: {pred['bone'].shape}, range: [{pred['bone'].min():.3f}, {pred['bone'].max():.3f}]")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[模型统计] 总参数量: {total_params:,}, 可训练参数量: {trainable_params:,}")
    
    print("\nModel module loaded successfully!")
