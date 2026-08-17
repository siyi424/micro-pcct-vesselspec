#!/bin/bash
# Simplified script for 2-channel inference with pre-configured paths

# Default paths (cluster)
IMAGES_DIR="/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/images"
MASKS_DIR="/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/masks"
CKPT="/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/checkpoints/vesselfm/finetune_full_fullvessel_ft_fullvessel_full_2ch/finetune_full_fullvessel_ft_fullvessel_full_2ch_step:4_val_DiceMetric:0.41.ckpt"
OUTPUT_DIR="/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/predictions"

# Run inference
python scripts/infer_and_metrics_multichannel.py \
    --data_type fullvessel \
    --shot full \
    --num_channels 2 \
    --images_dir "$IMAGES_DIR" \
    --masks_dir "$MASKS_DIR" \
    --ckpt "$CKPT" \
    --output_dir "$OUTPUT_DIR" \
    "$@"
