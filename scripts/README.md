# FT-vesselFM: Multimodal Vessel Segmentation

Fine-tuning VesselFM with multimodal PCCT data for cerebral vessel segmentation.

## Project Structure

```
FT-vesselFM/
├── configs/                    # Configuration files
│   ├── train.yaml              # Base configuration
│   ├── finetune_3shot_intracranial.yaml
│   ├── finetune_full_fullvessel.yaml
│   ├── multimodal_2ch.yaml
│   └── multimodal_3ch.yaml
├── scripts/                    # Main scripts
│   ├── build_dataset.py               # Data preprocessing
│   ├── train.py                       # Training script
│   ├── multimodal_dataset.py          # Custom dataset class
│   ├── infer_and_metrics.py           # Single-channel inference
│   ├── infer_and_metrics_multichannel.py  # Multi-channel inference (2ch/3ch)
│   ├── infer_single.py                # Single image inference
│   ├── infer_single_multichannel.py   # Multi-channel single image inference
│   └── README.md                      # This file
├── checkpoints/                # Model checkpoints (auto-created)
├── vesselFM/                   # Original VesselFM repository (unchanged)
└── research_logs/              # Experiment logs and notes
```

## Data Preparation

### 1. Preprocess Raw Data

Convert nii.gz files to 128×128×128 npy patches:

```bash
# Single-modal (intracranial, No-Ca)
python scripts/build_dataset.py \
    --input_root "/mnt/d/光子项目-黄思怡数据/AAA-dataset-seg" \
    --output_root ./data_intracranial \
    --data_type intracranial

# Multimodal (full vessel, with-Ca)
python scripts/build_dataset.py \
    --input_root "/mnt/d/光子项目-黄思怡数据/AAA-dataset-seg" \
    --output_root ./data_fullvessel \
    --data_type fullvessel
```

### 2. Output Directory Structure

```
data_intracranial/          or   data_fullvessel/
├── train/                       ├── train/
│   ├── case_0001_0001/          │   ├── case_0001_0001/
│   │   ├── img_total.npy        │   │   ├── img_total.npy
│   │   └── mask.npy             │   │   ├── img_iodine.npy
│   ├── case_0001_0002/          │   │   ├── img_calcium.npy
│   └── ...                      │   │   └── mask.npy
├── val/                         ├── case_0001_0002/
└── test/                        └── ...
```

## Training

### 1. Update Configuration

Edit the config file to update paths:
- `data.path`: Path to preprocessed data
- `path_to_chkpt`: Path to VesselFM pretrained checkpoint

### 2. Run Training

```bash
# Single-modal few-shot (3-shot, intracranial)
python scripts/train.py --config configs/finetune_3shot_intracranial.yaml

# Single-modal full-shot (full vessel)
python scripts/train.py --config configs/finetune_full_fullvessel.yaml

# Multimodal dual-channel (Total + Iodine)
python scripts/train.py --config configs/multimodal_2ch.yaml

# Multimodal triple-channel (Total + Iodine + Calcium)
python scripts/train.py --config configs/multimodal_3ch.yaml
```

### 3. Checkpoint Naming

Checkpoints are saved with format:
```
{exp_type}_{data_type}_{shots}_{modalities}_{date}.ckpt
```

Examples:
- `ft_intracranial_3shot_total_20260131.ckpt`
- `ft_fullvessel_full_total_20260131.ckpt`
- `mm2_fullvessel_full_2ch_20260131.ckpt`
- `mm3_fullvessel_full_3ch_20260131.ckpt`

## Experiment Matrix

| Experiment | Config File | Data Type | Modalities | Shots |
|-----------|-------------|-----------|------------|-------|
| VesselFM-ZS | (custom) | intracranial / fullvessel | total | 0 |
| VesselFM-FT (1/3/5-shot) | finetune_*_intracranial.yaml | intracranial | total | 1/3/5 |
| VesselFM-FT (Full) | finetune_full_fullvessel.yaml | fullvessel | total | -1 |
| MM-2 | multimodal_2ch.yaml | fullvessel | total + iodine | -1 |
| MM-3 | multimodal_3ch.yaml | fullvessel | total + iodine + calcium | -1 |

## Key Features

### 1. Few-Shot Learning

- **Few-shot mode** (1/3/5-shot): Automatically filters out empty patches
- **Full-shot mode**: Uses all data including empty patches (helps model learn background)
- **Zero-shot mode**: No training, inference only

### 2. Multimodal Support

- Dynamic loading of multiple modalities
- Automatic channel stacking
- Configurable modality combinations

### 3. Minimal Code Changes

- Original `vesselFM/` repository unchanged
- Reuses VesselFM's training framework, models, and utilities
- Only custom components: Dataset class and training script

## Requirements

- Python 3.9+
- PyTorch 2.0+
- MONAI 1.0+
- PyTorch Lightning 2.0+
- Hydra-core 1.0+
- WandB (optional, for logging)

## Notes

- GPU memory: A100 (40GB) recommended, adjust batch_size accordingly
- Data normalization: Assumes images are in range [0, 1]
- Empty patch threshold: Default 0.1 (configurable)

## Troubleshooting

1. **Not enough valid samples error**: Lower the `vessel_threshold` in config
2. **CUDA out of memory**: Reduce `batch_size` or `accumulate_grad_batches`
3. **Import errors**: Make sure `vesselFM/` is in the parent directory

## Inference and Evaluation

### 1. Single-Channel Inference

For single-channel (total only) inference:

```bash
python scripts/infer_and_metrics.py \
    --data_type fullvessel \
    --shot full
```

### 2. Multi-Channel Inference

For multi-channel (2ch: total+iodine, 3ch: total+iodine+calcium) inference:

```bash
# 2-channel inference
python scripts/infer_and_metrics_multichannel.py \
    --data_type fullvessel \
    --shot full \
    --num_channels 2

# 3-channel inference
python scripts/infer_and_metrics_multichannel.py \
    --data_type fullvessel \
    --shot full \
    --num_channels 3
```

**Multi-channel data structure**:
```
infer_fullvessel/
├── images_2ch/                    # or images_3ch/
│   ├── case_001/
│   │   ├── total.nii.gz           # or total.nii
│   │   └── iodine.nii.gz          # or iodine.nii
│   └── case_002/
│       ├── total.nii.gz
│       └── iodine.nii.gz
├── masks/
│   ├── case_001.nii.gz
│   └── case_002.nii.gz
└── predictions_full_2ch/          # output directory
```

### 3. Metric Calculation

Use `post_val.py` to calculate Dice and clDice metrics:

```bash
python scripts/post_val.py
```

Edit the file first to update paths:
- `PRED`: Prediction file or directory
- `GT`: Ground truth file or directory
- `THRESHOLD`: Binarization threshold (default: 0.5)

### 2. Visualization

Generate comprehensive comparison visualizations:

```bash
# Single prediction
python scripts/visualize.py \
    --pred /path/to/pred.nii.gz \
    --gt /path/to/gt.nii.gz \
    --total /path/to/total.nii.gz \
    --calcium /path/to/calcium.nii.gz \
    --output ./comparison.png

# Batch visualization
python scripts/visualize.py \
    --pred_dir ./predictions \
    --gt_dir ./ground_truth \
    --data_dir /path/to/raw_data \
    --output_dir ./visualizations
```

**Visualization includes**:
- Row 1: Input modalities (Total, Iodine, Calcium slices)
- Row 2: GT, Prediction, Overlap, Difference, Error map
- Row 3: Skull-vessel interaction, Intracranial/Peri-skull vessels, Vessel density heatmap

### 3. Key Visualizations

- **Overlap Map**: Green=GT, Red=Pred, Yellow=Agreement
- **Error Map**: Red=False Negative, Blue=False Positive
- **Skull-Vessel Interaction**: Shows how vessels relate to skull boundaries
- **Intracranial vs Peri-skull**: Separate visualization for different vessel regions
