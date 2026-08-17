#!/bin/bash
# 3-epoch 统一预算重训：3ch / 1ch-total / 1ch-iodine（GPU 空闲后启动，断点续跑）
set -u
VFM=/data/home/siyihuang/Seg-vessel/micro-pcct/ref/15-Ablation-Multi-Channel-vesselfm-cfff
DS=/data/home/siyihuang/Seg-vessel/Dataset
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_3ep () {  # $1=config $2=run_name $3=num_channels $4=eval输入(total|iodine|multich)
  local CFG=$1 RUN=$2 NCH=$3 MODE=$4
  local SUFFIX=""
  [ $NCH -gt 1 ] && SUFFIX="_${NCH}ch"
  local CKPT_DIR=$VFM/checkpoints/v2/vesselfm/finetune_full_fullvessel_${RUN}${SUFFIX}
  echo "===== $RUN ====="
  if ls "$CKPT_DIR"/*.ckpt >/dev/null 2>&1; then
    echo "[skip] 已有 checkpoint"
  else
    (cd $VFM/vesselFM && python3 vesselfm/seg/finetune_pcct.py --config-name=$CFG) || { echo "[fail] $RUN"; return; }
  fi
  for m in mouse_07 mouse_10; do
    if [ "$MODE" = "multich" ]; then
      OUT=$DS/eval_v2/$m/pred_v2_${NCH}ch_3ep
      (cd $VFM && python3 scripts/infer_and_metrics_multichannel.py --data_type fullvessel --shot full \
        --num_channels $NCH --images_dir $DS/eval_v2/$m/images --masks_dir $DS/eval_v2/$m/masks \
        --ckpt "$CKPT_DIR" --output_dir $OUT) 2>&1 | grep -E "Dice:|clDice:"
      GT=$DS/eval_v2/$m/masks
    else
      local IN=$([ "$MODE" = total ] && echo $DS/zs/$m || echo $DS/io/$m)
      OUT=$DS/eval_v2/$m/pred_v2_1ch_${MODE}_3ep
      local BEST=$(ls "$CKPT_DIR"/*val_DiceMetric*.ckpt 2>/dev/null | head -1)
      (cd $VFM/vesselFM && python3 vesselfm/seg/inference.py --config-name=inference \
        image_path=$IN/images mask_path=$IN/masks output_folder=$OUT \
        ckpt_path="$BEST" num_channels=1 batch_size=2) 2>&1 | tail -1
      (cd $VFM && python3 scripts/calc_metrics_with_cldice.py --pred_dir $OUT --gt_dir $IN/masks --output $OUT/metrics.json) 2>&1 | grep -E "Dice:|clDice:"
      GT=$IN/masks
    fi
    (cd $VFM && python3 scripts/calc_tubedice.py --pred_dir $OUT --gt_dir $GT --output $OUT/metrics_tubedice.json) 2>&1 | grep TubeDice
  done
}

run_3ep ft_fullvessel_v2_3ch_3ep ft_fullvessel_v2_3ch_3ep 3 multich
run_3ep ft_fullvessel_v2_1ch_total_3ep ft_fullvessel_v2_1ch_total_3ep 1 total
run_3ep ft_fullvessel_v2_1ch_iodine_3ep ft_fullvessel_v2_1ch_iodine_3ep 1 iodine
echo "===== 3ep 队列全部完成 ====="
