# 训练前检查清单

## ✅ 代码检查完成

### 1. 修复的问题
- **model.py**: 修复了 `SegmentationHead` 的 `upsampling` 参数
  - 原来: `upsampling=4` ❌ (会导致输出尺寸变成 2048x2048)
  - 现在: `upsampling=1` ✅ (解码器已上采样到原始尺寸)

### 2. 关键代码逻辑验证

| 组件 | 状态 | 说明 |
|------|------|------|
| 数据加载 | ✅ | 6通道输入(3 Total + 3 Calcium), 2.5D策略正确 |
| 模型架构 | ✅ | U-Net/U-Net++ 双头输出，6通道编码器修改正确 |
| 损失函数 | ✅ | Dice+BCE组合，双分支权重可配置 |
| 优化器 | ✅ | AdamW + CosineAnnealingLR |
| 早停机制 | ✅ | 15 epoch patience |
| Checkpoint | ✅ | 自动保存 best/latest/定期 |
| 验证流程 | ✅ | 每个epoch后验证，独立val数据集 |

## 📋 开始训练前的步骤

### 1. 安装依赖
```bash
pip install torch torchvision
pip install segmentation-models-pytorch
pip install albumentations opencv-python
pip install tensorboard tqdm pyyaml scipy
```

### 2. 确认数据准备完成
```bash
python check_dataset_status.py
```
期望输出:
```
总进度: 100% (31768/31768)
✅ 数据准备基本完成！
```

### 3. 运行测试脚本验证
```bash
python test_training_setup.py
```

### 4. 开始训练
```bash
# 方式1: 前台运行
python run.py train --config configs/config.yaml

# 方式2: 后台运行 (推荐)
nohup python run.py train --config configs/config.yaml > train.log 2>&1 &
tail -f train.log
```

## 🐛 如果训练出错

### 显存不足 (OOM)
修改 `configs/config.yaml`:
```yaml
training:
  batch_size: 2  # 从4改为2
  
model:
  backbone: "resnet18"  # 或使用更小的backbone
```

### 验证集loss为nan
可能是某些mask为空，检查:
```python
# 在 dataset.py 的 __getitem__ 中添加检查
print(f"Mask range: [{mask_intra.min()}, {mask_intra.max()}]")
```

### 输出尺寸不匹配
确保 `model.py` 中的 `upsampling=1` (已修复)

## 📊 预期训练输出

```
使用设备: cuda

[1/4] 加载数据集...
  训练样本: 5000
  验证样本: 3000

[2/4] 创建模型...
[CT2p5DDualBranchModel] 创建模型: unet+resnet34
  输入通道: 6
  输出类别: Intracranial=1, Bone=1
[CustomEncoder] 修改了 conv1: 3 -> 6 通道

[3/4] 创建损失函数和优化器...
[DualBranchLoss] 配置:
  颅内分支权重: 1.0
  颅骨分支权重: 1.0
  Dice 权重: 0.5
  BCE 权重: 0.5

[4/4] 开始训练...
============================================================
Epoch [1/100]
============================================================
  Batch [0/1250] Loss: 0.8932 (Intra: 0.4456, Bone: 0.4476)
  ...
  训练结果:
    Loss: 0.5213 (Intra: 0.2601, Bone: 0.2612)
    Dice Intracranial: 0.5234
    Dice Bone: 0.5189

  验证结果:
    Loss: 0.4123 (Intra: 0.2056, Bone: 0.2067)
    Dice Intracranial: 0.6123
    Dice Bone: 0.6089

  Checkpoint saved: outputs/checkpoints/best_model.pth
```

## 🎯 训练完成标志

- Dice Intracranial > 0.85
- Dice Bone > 0.85
- 验证损失不再下降 (早停触发)

## 📂 输出文件

```
outputs/
├── checkpoints/
│   ├── best_model.pth      # 最佳模型 (按验证损失)
│   ├── latest_model.pth    # 最新模型
│   └── checkpoint_epoch_*.pth  # 定期保存
└── logs/
    └── run_*/              # TensorBoard日志
```

## 🔍 监控训练

```bash
# 终端1: 查看训练日志
tail -f train.log

# 终端2: 启动TensorBoard
tensorboard --logdir outputs/logs
# 浏览器访问: http://localhost:6006
```

---

**代码已准备就绪！等待数据准备完成后即可开始训练。**
