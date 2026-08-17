#!/usr/bin/env python3
"""
快速测试训练设置是否正确
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml
from src.model import create_model
from src.dataset import CT2p5DDataset, get_transforms
from src.losses import get_loss_function

def test_model():
    """测试模型前向传播"""
    print("="*60)
    print("测试模型")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 模拟配置
    config = {
        "model": {
            "name": "unet",
            "backbone": "resnet34",
            "in_channels": 6,
            "classes_intracranial": 1,
            "classes_bone": 1,
            "encoder_weights": "imagenet"
        },
        "training": {
            "loss_weights": {
                "intracranial": 1.0,
                "bone": 1.0,
                "dice": 0.5,
                "bce": 0.5
            }
        }
    }
    
    # 创建模型
    print("\n创建模型...")
    model = create_model(config)
    model = model.to(device)
    model.train()
    
    # 测试输入
    batch_size = 2
    h, w = 512, 512
    x = torch.randn(batch_size, 6, h, w).to(device)
    
    print(f"输入尺寸: {x.shape}")
    
    # 前向传播
    try:
        outputs = model(x)
        print(f"✓ 前向传播成功")
        print(f"  Intracranial 输出: {outputs['intracranial'].shape}")
        print(f"  Bone 输出: {outputs['bone'].shape}")
        
        # 检查输出尺寸
        expected_shape = (batch_size, 1, h, w)
        if outputs['intracranial'].shape == expected_shape and outputs['bone'].shape == expected_shape:
            print(f"✓ 输出尺寸正确: {expected_shape}")
        else:
            print(f"✗ 输出尺寸错误! 期望 {expected_shape}")
            return False
        
    except Exception as e:
        print(f"✗ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试损失函数
    print("\n测试损失函数...")
    criterion = get_loss_function(config)
    
    targets = {
        'mask_intracranial': torch.randint(0, 2, (batch_size, h, w)).float().to(device),
        'mask_bone': torch.randint(0, 2, (batch_size, h, w)).float().to(device)
    }
    
    try:
        losses = criterion(outputs, targets)
        print(f"✓ 损失计算成功")
        print(f"  总损失: {losses['total'].item():.4f}")
        print(f"  颅内损失: {losses['intracranial'].item():.4f}")
        print(f"  颅骨损失: {losses['bone'].item():.4f}")
        
        # 反向传播
        losses['total'].backward()
        print(f"✓ 反向传播成功")
        
    except Exception as e:
        print(f"✗ 损失计算失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量:")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")
    
    print("\n✓ 模型测试通过!")
    return True


def test_dataset_paths():
    """测试数据集路径是否存在"""
    print("\n" + "="*60)
    print("测试数据集路径")
    print("="*60)
    
    # 尝试加载配置文件
    config_path = "configs/config.yaml"
    if not os.path.exists(config_path):
        print(f"✗ 配置文件不存在: {config_path}")
        return False
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    paths_to_check = [
        ("训练集 Total", config['data']['total_dir']),
        ("训练集 Calcium", config['data']['calcium_dir']),
        ("训练集 Intracranial", config['data']['mask_intracranial_dir']),
        ("训练集 Bone", config['data']['mask_bone_dir']),
        ("验证集 Total", config['data']['val_total_dir']),
        ("验证集 Calcium", config['data']['val_calcium_dir']),
    ]
    
    all_exist = True
    for name, path in paths_to_check:
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        count = ""
        if exists:
            try:
                n = len([f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))])
                count = f" ({n} 文件)"
            except:
                pass
        print(f"  {status} {name}: {path}{count}")
        if not exists:
            all_exist = False
    
    if all_exist:
        print("\n✓ 所有路径检查通过!")
    else:
        print("\n✗ 部分路径不存在，请检查数据准备是否完成")
    
    return all_exist


def main():
    print("\n" + "="*60)
    print("训练设置快速测试")
    print("="*60 + "\n")
    
    # 测试模型
    model_ok = test_model()
    
    # 测试数据集路径
    dataset_ok = test_dataset_paths()
    
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    print(f"  模型测试: {'✓ 通过' if model_ok else '✗ 失败'}")
    print(f"  数据集路径: {'✓ 通过' if dataset_ok else '✗ 失败'}")
    print("="*60)
    
    if model_ok and dataset_ok:
        print("\n🎉 所有测试通过，可以开始训练!")
        print("\n运行命令:")
        print("  python run.py train --config configs/config.yaml")
    else:
        print("\n⚠️ 请修复上述问题后再开始训练")


if __name__ == "__main__":
    main()
