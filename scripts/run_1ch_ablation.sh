#!/bin/bash
set -u
ROOT=/data/home/siyihuang/Seg-vessel
VFM=$ROOT/micro-pcct/ref/15-Ablation-Multi-Channel-vesselfm-cfff
EVAL=$ROOT/Dataset/eval_v2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "########## C) 1ch 消融 ##########"
# 评估输入目录：total 用 zs/（已有），iodine 新建 io/
for m in mouse_07 mouse_10; do
  mkdir -p $ROOT/Dataset/io/$m/images $ROOT/Dataset/io/$m/masks
  ln -sf $ROOT/Dataset/5-Vessel-microPCCT-all-siyi/imagesTr/$m/I_with_Ca_clip.nii.gz $ROOT/Dataset/io/$m/images/iodine.nii.gz
  ln -sf $ROOT/Dataset/5-Vessel-microPCCT-all-siyi/labelsTr/$m/result_auto_modify.nii.gz $ROOT/Dataset/io/$m/masks/iodine.nii.gz
done

run_1ch () {  # $1=config $2=tag(total|iodine)
  CKPT_DIR=$VFM/checkpoints/v2/vesselfm/finetune_full_fullvessel_ft_fullvessel_v2_1ch_$2
  if ls "$CKPT_DIR"/*.ckpt >/dev/null 2>&1; then
    echo "[skip] 1ch-$2 已有 checkpoint"
  else
    (cd "$VFM/vesselFM" && python3 vesselfm/seg/finetune_pcct.py --config-name=$1) \
      || { echo "[fail] 1ch-$2 训练失败"; return; }
  fi
  BEST=$(ls "$CKPT_DIR"/*val_DiceMetric*.ckpt 2>/dev/null | head -1)
  echo "1ch-$2 best ckpt: $BEST"
  for m in mouse_07 mouse_10; do
    IN=$([ "$2" = total ] && echo $ROOT/Dataset/zs/$m || echo $ROOT/Dataset/io/$m)
    OUT=$EVAL/$m/pred_v2_1ch_$2
    (cd "$VFM/vesselFM" && python3 vesselfm/seg/inference.py --config-name=inference \
      image_path=$IN/images mask_path=$IN/masks output_folder=$OUT \
      ckpt_path="$BEST" num_channels=1 batch_size=2) 2>&1 | tail -1
    (cd "$VFM" && python3 scripts/calc_metrics_with_cldice.py \
      --pred_dir $OUT --gt_dir $IN/masks --output $OUT/metrics.json) 2>&1 | grep -E "Dice:|clDice:"
    (cd "$VFM" && python3 scripts/calc_tubedice.py \
      --pred_dir $OUT --gt_dir $IN/masks --output $OUT/metrics_tubedice.json) 2>&1 | grep TubeDice
  done
}

run_1ch ft_fullvessel_v2_1ch_total total
run_1ch ft_fullvessel_v2_1ch_iodine iodine

echo "########## 队列全部完成 ##########"
