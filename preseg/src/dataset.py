"""
2.5D CT 分割数据集模块
支持多输入（Total + Calcium）和多输出（Intracranial + Bone）
"""

import os
import glob
from typing import List, Tuple, Optional, Dict
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class CT2p5DDataset(Dataset):
    """
    2.5D CT 分割数据集
    
    输入: Total 和 Calcium 两个序列，每个切片使用前后各1帧共3帧
    输出: Intracranial 和 Bone 两个分割掩码
    
    Args:
        total_dir: Total 图像序列文件夹路径
        calcium_dir: Calcium 图像序列文件夹路径
        mask_intracranial_dir: 颅内区域掩码文件夹路径
        mask_bone_dir: 颅骨区域掩码文件夹路径
        num_slices: 2.5D 策略使用的切片数（默认3：前一帧+当前帧+后一帧）
        transform: 数据增强变换
        img_suffix: 图像文件后缀
        mask_suffix: 掩码文件后缀
    """
    
    def __init__(
        self,
        total_dir: str,
        calcium_dir: str,
        mask_intracranial_dir: Optional[str] = None,
        mask_bone_dir: Optional[str] = None,
        num_slices: int = 3,
        transform: Optional[A.Compose] = None,
        img_suffix: str = ".jpg",
        mask_suffix: str = ".png",
        mode: str = "train"
    ):
        self.total_dir = total_dir
        self.calcium_dir = calcium_dir
        self.mask_intracranial_dir = mask_intracranial_dir
        self.mask_bone_dir = mask_bone_dir
        self.num_slices = num_slices
        self.transform = transform
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.mode = mode
        
        # 验证输入
        assert num_slices % 2 == 1, "num_slices 必须是奇数"
        self.half_slices = num_slices // 2
        
        # 获取 Total 和 Calcium 的文件列表并排序
        self.total_files = self._get_sorted_files(total_dir, img_suffix)
        self.calcium_files = self._get_sorted_files(calcium_dir, img_suffix)
        
        assert len(self.total_files) == len(self.calcium_files), \
            f"Total ({len(self.total_files)}) 和 Calcium ({len(self.calcium_files)}) 序列长度不一致"
        
        self.num_samples = len(self.total_files)
        
        # 验证掩码（如果是训练/验证模式）
        if self.mode in ["train", "val"]:
            assert mask_intracranial_dir is not None, "训练/验证模式需要提供颅内掩码路径"
            assert mask_bone_dir is not None, "训练/验证模式需要提供颅骨掩码路径"
            
            self.mask_intra_files = self._get_sorted_files(mask_intracranial_dir, mask_suffix)
            self.mask_bone_files = self._get_sorted_files(mask_bone_dir, mask_suffix)
            
            assert len(self.mask_intra_files) == self.num_samples, \
                f"颅内掩码数量 ({len(self.mask_intra_files)}) 与图像数量不匹配"
            assert len(self.mask_bone_files) == self.num_samples, \
                f"颅骨掩码数量 ({len(self.mask_bone_files)}) 与图像数量不匹配"
        
        print(f"[Dataset] 加载了 {self.num_samples} 个样本，2.5D 切片数: {num_slices}")
    
    def _get_sorted_files(self, directory: str, suffix: str) -> List[str]:
        """获取排序后的文件列表"""
        if not os.path.exists(directory):
            raise FileNotFoundError(f"目录不存在: {directory}")
        
        files = glob.glob(os.path.join(directory, f"*{suffix}"))
        files.sort(key=lambda x: self._extract_number(x))
        return files
    
    def _extract_number(self, filename: str) -> int:
        """从文件名中提取数字用于排序"""
        import re
        basename = os.path.basename(filename)
        numbers = re.findall(r'\d+', basename)
        return int(numbers[-1]) if numbers else 0
    
    def _read_image(self, path: str) -> np.ndarray:
        """读取图像并归一化到 [0, 1]"""
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取图像: {path}")
        return img.astype(np.float32) / 255.0
    
    def _read_mask(self, path: str) -> np.ndarray:
        """读取掩码（二值化）"""
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"无法读取掩码: {path}")
        return (mask > 127).astype(np.float32)
    
    def _get_slice_indices(self, idx: int) -> List[int]:
        """
        获取指定索引切片的前后帧索引
        边界处理：首帧复制自身，尾帧复制自身
        """
        indices = []
        for offset in range(-self.half_slices, self.half_slices + 1):
            slice_idx = idx + offset
            # 边界处理：clamp 到有效范围
            slice_idx = max(0, min(slice_idx, self.num_samples - 1))
            indices.append(slice_idx)
        return indices
    
    def _stack_slices(self, file_list: List[str], indices: List[int]) -> np.ndarray:
        """堆叠多个切片"""
        slices = []
        for idx in indices:
            img = self._read_image(file_list[idx])
            slices.append(img)
        return np.stack(slices, axis=-1)  # [H, W, num_slices]
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 获取切片索引
        slice_indices = self._get_slice_indices(idx)
        
        # 读取 Total 序列的 3 帧
        total_slices = self._stack_slices(self.total_files, slice_indices)  # [H, W, 3]
        
        # 读取 Calcium 序列的 3 帧
        calcium_slices = self._stack_slices(self.calcium_files, slice_indices)  # [H, W, 3]
        
        # 合并为 6 通道 [H, W, 6]
        image = np.concatenate([total_slices, calcium_slices], axis=-1)
        
        # 记录原始尺寸 (H, W) - 在 resize 之前记录
        original_size = (image.shape[0], image.shape[1])
        
        if self.mode in ["train", "val"]:
            # 读取掩码（只读取当前帧的掩码）
            mask_intra = self._read_mask(self.mask_intra_files[idx])  # [H, W]
            mask_bone = self._read_mask(self.mask_bone_files[idx])    # [H, W]
            
            # 数据增强
            if self.transform is not None:
                # Albumentations 需要 mask 字典
                masks = np.stack([mask_intra, mask_bone], axis=-1)  # [H, W, 2]
                transformed = self.transform(image=image, mask=masks)
                image = transformed["image"]           # [6, H, W]
                masks = transformed["mask"]            # [H, W, 2]
                
                # 分离两个掩码
                mask_intra = masks[..., 0]  # [H, W]
                mask_bone = masks[..., 1]   # [H, W]
            else:
                # 无增强时手动转换为 tensor
                image = torch.from_numpy(image.transpose(2, 0, 1))  # [6, H, W]
                mask_intra = torch.from_numpy(mask_intra)
                mask_bone = torch.from_numpy(mask_bone)
            
            return {
                "image": image,                    # [6, H, W]
                "mask_intracranial": mask_intra,   # [H, W]
                "mask_bone": mask_bone,            # [H, W]
                "index": idx,
                "filename": os.path.basename(self.total_files[idx]),
                "original_size": original_size   # (H, W) 原始尺寸
            }
        else:
            # 推理模式
            if self.transform is not None:
                transformed = self.transform(image=image)
                image = transformed["image"]
            else:
                image = torch.from_numpy(image.transpose(2, 0, 1))
            
            return {
                "image": image,
                "index": idx,
                "filename": os.path.basename(self.total_files[idx]),
                "original_size": original_size   # (H, W) 原始尺寸
            }


def get_transforms(
    img_size: Tuple[int, int] = (512, 512),
    augmentation: bool = True,
    mode: str = "train"
) -> A.Compose:
    """
    获取数据增强变换
    
    Args:
        img_size: 目标图像尺寸
        augmentation: 是否使用数据增强
        mode: 模式 (train/val/test)
    """
    if mode == "train" and augmentation:
        transform = A.Compose([
            A.Resize(height=img_size[0], width=img_size[1]),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.GaussNoise(var_limit=(0.001, 0.01), p=0.3),
            A.Normalize(mean=0.0, std=1.0),
            ToTensorV2()
        ], additional_targets={})  # 用于多通道图像
    else:
        transform = A.Compose([
            A.Resize(height=img_size[0], width=img_size[1]),
            A.Normalize(mean=0.0, std=1.0),
            ToTensorV2()
        ])
    
    return transform


def get_datasets(config: dict):
    """
    根据配置创建数据集
    
    Returns:
        train_dataset, val_dataset
    """
    data_cfg = config["data"]
    
    # 训练集
    train_transform = get_transforms(
        img_size=tuple(data_cfg["img_size"]),
        augmentation=data_cfg["augmentation"]["enabled"],
        mode="train"
    )
    
    train_dataset = CT2p5DDataset(
        total_dir=data_cfg["total_dir"],
        calcium_dir=data_cfg["calcium_dir"],
        mask_intracranial_dir=data_cfg["mask_intracranial_dir"],
        mask_bone_dir=data_cfg["mask_bone_dir"],
        num_slices=data_cfg["num_slices"],
        transform=train_transform,
        mode="train"
    )
    
    # 验证集（使用独立的路径）
    val_transform = get_transforms(
        img_size=tuple(data_cfg["img_size"]),
        augmentation=False,
        mode="val"
    )
    
    # 检查是否有独立的验证集路径
    val_total_dir = data_cfg.get("val_total_dir", data_cfg["total_dir"])
    val_calcium_dir = data_cfg.get("val_calcium_dir", data_cfg["calcium_dir"])
    val_mask_intra_dir = data_cfg.get("val_mask_intracranial_dir", data_cfg["mask_intracranial_dir"])
    val_mask_bone_dir = data_cfg.get("val_mask_bone_dir", data_cfg["mask_bone_dir"])
    
    val_dataset = CT2p5DDataset(
        total_dir=val_total_dir,
        calcium_dir=val_calcium_dir,
        mask_intracranial_dir=val_mask_intra_dir,
        mask_bone_dir=val_mask_bone_dir,
        num_slices=data_cfg["num_slices"],
        transform=val_transform,
        mode="val"
    )
    
    return train_dataset, val_dataset


def get_inference_dataset(total_dir: str, calcium_dir: str, config: dict):
    """创建推理数据集"""
    data_cfg = config["data"]
    
    transform = get_transforms(
        img_size=tuple(data_cfg["img_size"]),
        augmentation=False,
        mode="test"
    )
    
    dataset = CT2p5DDataset(
        total_dir=total_dir,
        calcium_dir=calcium_dir,
        num_slices=data_cfg["num_slices"],
        transform=transform,
        mode="test"
    )
    
    return dataset


# ==================== 测试代码 ====================
if __name__ == "__main__":
    # 简单测试
    import yaml
    
    # 读取配置
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # 测试数据集（需要实际数据路径）
    # dataset = CT2p5DDataset(
    #     total_dir=config["data"]["total_dir"],
    #     calcium_dir=config["data"]["calcium_dir"],
    #     mask_intracranial_dir=config["data"]["mask_intracranial_dir"],
    #     mask_bone_dir=config["data"]["mask_bone_dir"],
    #     num_slices=3,
    #     transform=get_transforms((512, 512), True, "train"),
    #     mode="train"
    # )
    # 
    # sample = dataset[0]
    # print(f"Image shape: {sample['image'].shape}")
    # print(f"Intracranial mask shape: {sample['mask_intracranial'].shape}")
    # print(f"Bone mask shape: {sample['mask_bone'].shape}")
    
    print("Dataset module loaded successfully!")
