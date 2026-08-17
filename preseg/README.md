# 2.5D CT 双分支分割模型

针对 CT 序列的 2.5D 多输入、多分支分割模型，支持颅内区域和颅骨完整区域的同时分割。

## 项目特点

- **2.5D 策略**：每层切片结合前后帧，引入空间上下文信息
- **双输入**：同时利用 Total（灰度全能图）和 Calcium（钙通道图）序列
- **双输出**：同时分割颅内区域（Intracranial）和颅骨完整区域（Full Bone）
- **工业级设计**：滑动窗口推理、连通域后处理、完整的训练验证流程

## 项目结构

```
.
├── configs/
│   └── config.yaml          # 配置文件
├── src/
│   ├── dataset.py           # 数据加载模块（CTDataset）
│   ├── model.py             # 模型定义模块（双分支 U-Net/U-Net++）
│   ├── losses.py            # 损失函数（Dice + BCE）
│   ├── metrics.py           # 评估指标
│   ├── train.py             # 训练脚本
│   ├── inference.py         # 推理与保存脚本
│   └── validate.py          # 验证脚本
├── utils/
│   └── helpers.py           # 辅助工具
├── outputs/
│   ├── checkpoints/         # 模型检查点
│   ├── logs/                # TensorBoard 日志
│   └── predictions/         # 推理结果
├── run.py                   # 主入口脚本
├── requirements.txt         # 依赖包
└── README.md

```

## 快速开始

### 1. 环境安装

```bash
# 创建虚拟环境
conda create -n ctseg python=3.10 -y
conda activate ctseg

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

组织数据目录结构如下：

```
data/
├── Total/                   # 灰度全能图序列
│   ├── slice_001.jpg
│   ├── slice_002.jpg
│   └── ...
├── Calcium/                 # 钙通道图序列
│   ├── slice_001.jpg
│   ├── slice_002.jpg
│   └── ...
└── masks/
    ├── Intracranial/        # 颅内区域标注
    │   ├── slice_001.png
    │   └── ...
    └── Bone/                # 颅骨区域标注
        ├── slice_001.png
        └── ...
```

### 3. 修改配置

编辑 `configs/config.yaml`，设置正确的数据路径：

```yaml
data:
  total_dir: "data/Total"
  calcium_dir: "data/Calcium"
  mask_intracranial_dir: "data/masks/Intracranial"
  mask_bone_dir: "data/masks/Bone"
```

### 4. 训练模型

```bash
# 完整命令
python run.py train --config configs/config.yaml

# 或恢复训练
python run.py train --config configs/config.yaml --resume outputs/checkpoints/latest_model.pth
```

### 5. 模型推理

```bash
python run.py inference \
    --config configs/config.yaml \
    --checkpoint outputs/checkpoints/best_model.pth \
    --total_dir data/test/Total \
    --calcium_dir data/test/Calcium \
    --output_dir outputs/predictions \
    --save_prob
```

### 6. 模型验证

```bash
python run.py validate \
    --config configs/config.yaml \
    --checkpoint outputs/checkpoints/best_model.pth
```

## 技术细节

### 输入输出

| 项目 | 规格 |
|------|------|
| 输入通道 | 6 通道（Total: i-1, i, i+1 + Calcium: i-1, i, i+1） |
| 输出分支 | 2 分支（Intracranial + Bone） |
| 图像尺寸 | 可配置（默认 512×512） |

### 模型架构 

- **Backbone**: ResNet34（可配置）
- **架构**: U-Net 或 U-Net++（可配置）
- **Encoder 修改**: 第一层卷积扩展为 6 通道，权重通过复制和缩放 ImageNet 预训练权重初始化
- **Decoder 修改**: 双头分割器，分别输出两个分割结果

### 损失函数

- **组合损失**: Dice Loss + BCE Loss
- **双分支权重**: 可配置颅内和颅骨分支的权重
- **公式**: 
  ```
  Total Loss = w_intra × (w_dice × Dice + w_bce × BCE) + w_bone × (w_dice × Dice + w_bce × BCE)
  ```

### 推理策略

- **滑动窗口**: 支持大尺寸图像的切块推理
- **高斯加权**: 窗口边缘使用低权重，中心使用高权重
- **重叠融合**: 通过加权平均处理重叠区域
- **后处理**: 连通域过滤去除小噪点，形态学操作平滑边界

## 配置说明

详见 `configs/config.yaml`：

```yaml
# 关键配置项
model:
  name: "unet"              # 或 "unetplusplus"
  backbone: "resnet34"      # 编码器
  in_channels: 6            # 输入通道数

training:
  batch_size: 4
  num_epochs: 100
  learning_rate: 1e-4
  loss_weights:
    intracranial: 1.0       # 颅内分支权重
    bone: 1.0               # 颅骨分支权重
    dice: 0.5               # Dice 权重
    bce: 0.5                # BCE 权重

inference:
  window_size: [512, 512]   # 滑动窗口大小
  overlap: 0.25             # 重叠比例
  postprocess:
    min_component_size: 100 # 最小连通域大小
```

## 性能优化建议

1. **GPU 内存不足**：减小 `batch_size` 或 `window_size`
2. **训练速度慢**：增大 `num_workers`，使用 `pin_memory=True`
3. **类别不平衡**：调整损失函数中的 `dice_weight` 和 `bce_weight`
4. **边缘分割不准**：增大 `overlap` 或使用更大的 `window_size`

## 许可证

MIT License

## 致谢

- [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch)
- [albumentations](https://github.com/albumentations-team/albumentations)
