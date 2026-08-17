# QT-mouse 脑血管定量分析项目

基于波前法(Wavefront)的脑血管骨架提取与定量分析工具。

## 项目结构

```
.
├── README.md                           # 项目说明
├── run_wavefront_pipeline.py          ⭐ 主入口：一键运行完整流程
├── chapter4_pipeline/
│   ├── requirements.txt                # Python依赖
│   └── utils/
│       ├── __init__.py
│       └── io_utils.py                 # NIfTI文件读写工具
```

## 快速开始

### 1. 安装依赖

```bash
cd chapter4_pipeline
pip install -r requirements.txt

# 安装骨架提取库 (skeletor + trimesh)
pip install skeletor trimesh

# 可选：安装 osteoid-skeleton 用于骨架格式兼容
pip install osteoid-skeleton
```

### 2. 运行分析

```bash
# 单文件处理
python run_wavefront_pipeline.py -i mask.nii.gz -o ./output

# 批量处理
python run_wavefront_pipeline.py --batch /path/to/data/dir -o ./output

# 指定脑区mask计算CBV
python run_wavefront_pipeline.py -i mask.nii.gz --brain-mask brain.nii.gz -o ./output

# 保留中间文件(mesh.obj等)
python run_wavefront_pipeline.py -i mask.nii.gz -o ./output --keep-temp
```

## 输入要求

| 文件 | 格式 | 说明 |
|------|------|------|
| 血管分割 Mask | `.nii.gz` | 二值图像，血管=1，背景=0 |
| 脑区 Mask | `.nii.gz` | 可选，用于计算CBV百分比 |
| Spacing | NIfTI header | 必须包含正确的体素尺寸(mm) |

## 输出说明

```
output/
└── {case_name}/
    ├── skeleton.obj          # 骨架OBJ格式(可视化)
    ├── skeleton.pkl          # 骨架对象(后续分析)
    ├── metrics_all.json      # 完整指标(JSON)
    └── metrics_summary.md    # 论文用摘要(Markdown)
```

## 处理流程

```
血管分割 Mask (.nii.gz)
    │
    ▼
┌──────────────────┐
│ 1. 表面重建      │  Marching Cubes → mesh.obj
└──────────────────┘
    │
    ▼
┌──────────────────┐
│ 2. 骨架提取      │  skeletor.wavefront → 骨架
└──────────────────┘
    │
    ▼
┌──────────────────┐
│ 3. 定量计算      │  拓扑/几何指标 → JSON/Markdown
└──────────────────┘
```

## 定量指标

### 拓扑结构指标
- 顶点数、边数
- 端点数、分叉点数
- 总长度(mm)、网络密度

### 几何形态指标
- 血管体积(mm³)
- 脑区体积(mm³)
- CBV百分比(血管体积/脑区体积)

### 直径统计(μm)
- 平均直径、标准差
- 最小/最大直径
- 直径分布直方图

## 命令行参数

```
python run_wavefront_pipeline.py --help

可选参数:
  -i, --input       输入mask文件(.nii.gz)
  -b, --batch       批量处理目录
  -o, --output      输出目录(默认: ./output)
  --brain-mask      脑区mask文件(可选)
  --mouse-type      小鼠类型: normal/glioma(默认: normal)
  --keep-temp       保留中间文件
  --pattern         批量处理文件匹配模式(默认: *.nii.gz)
```

## 依赖项

- numpy>=1.20.0
- scipy>=1.7.0
- scikit-image>=0.18.0
- nibabel>=3.2.0
- trimesh>=3.9.0
- skeletor (骨架提取)
- pandas, matplotlib (可选，用于可视化)

---

*更新时间: 2026-04-08*
