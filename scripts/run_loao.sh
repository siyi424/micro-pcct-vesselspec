#!/bin/bash
# LOAO 6 折驱动：逐折训练（animal 级视图）→ 对留出动物整鼠推理 + Dice/clDice
# 用法: bash scripts/run_loao.sh   （GPU 由 CUDA_VISIBLE_DEVICES 指定）
set -u
ROOT=/data/home/siyihuang/Seg-vessel
VFM=$ROOT/micro-pcct/ref/15-Ablation-Multi-Channel-vesselfm-cfff
VIEWS=$ROOT/Dataset/patches-v2/fullvessel/views/loao
EVAL=$ROOT/Dataset/eval_v2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for k in 1 2 3 4 5 6; do
  HELD=mouse_0$k
  RUN=ft_loao_fold$k
  CKPT_DIR=$VFM/checkpoints/v2/vesselfm/finetune_full_fullvessel_${RUN}_2ch
  echo "===== fold$k: held_out=$HELD ====="

  if ls "$CKPT_DIR"/*.ckpt >/dev/null 2>&1; then
    echo "[skip] fold$k 已有 checkpoint"
  else
    (cd "$VFM/vesselFM" && python3 vesselfm/seg/finetune_pcct.py \
      --config-name=ft_fullvessel_v2_2ch \
      data.fullvessel.path=$VIEWS/fold$k \
      run_name=$RUN) || { echo "[fail] fold$k 训练失败"; continue; }
  fi

  (cd "$VFM" && python3 scripts/infer_and_metrics_multichannel.py \
    --data_type fullvessel --shot loao --num_channels 2 \
    --images_dir $EVAL/$HELD/images --masks_dir $EVAL/$HELD/masks \
    --ckpt "$CKPT_DIR" \
    --output_dir $EVAL/$HELD/pred_loao_fold$k) 2>&1 | grep -E "Dice:|clDice:|Using checkpoint|Error|✗"
done
echo "===== LOAO 全部完成 ====="
