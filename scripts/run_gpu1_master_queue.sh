#!/bin/bash
# GPU1 总队列（务必以 CUDA_VISIBLE_DEVICES=1 启动）：
#   1) 2ch-3ep 完整重训 + 评估（此前的"3ep 结果"是半成品 ckpt，已作废清理）
#   2) 3ch-3ep / 1chT-3ep / 1chI-3ep（run_3ep_queue.sh）
#   3) scratch 对照（2ch/3ch，path_to_chkpt=null）
set -u
VFM=/data/home/siyihuang/Seg-vessel/micro-pcct/ref/15-Ablation-Multi-Channel-vesselfm-cfff
DS=/data/home/siyihuang/Seg-vessel/Dataset
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "##### 1) 2ch-3ep 完整重训 #####"
CKPT_DIR=$VFM/checkpoints/v2/vesselfm/finetune_full_fullvessel_ft_fullvessel_v2_2ch_3ep_2ch
if ls $CKPT_DIR/*val_DiceMetric*.ckpt >/dev/null 2>&1; then
  echo "[skip] 2ch-3ep 已完成"
else
  (cd $VFM/vesselFM && python3 vesselfm/seg/finetune_pcct.py --config-name=ft_fullvessel_v2_2ch_3ep) || echo "[fail] 2ch-3ep"
fi
for m in mouse_07 mouse_10; do
  (cd $VFM && python3 scripts/infer_and_metrics_multichannel.py --data_type fullvessel --shot full \
    --num_channels 2 --images_dir $DS/eval_v2/$m/images --masks_dir $DS/eval_v2/$m/masks \
    --ckpt "$CKPT_DIR" --output_dir $DS/eval_v2/$m/pred_v2_2ch_3ep) 2>&1 | grep -E "Dice:|clDice:"
  (cd $VFM && python3 scripts/calc_tubedice.py --pred_dir $DS/eval_v2/$m/pred_v2_2ch_3ep \
    --gt_dir $DS/eval_v2/$m/masks --output $DS/eval_v2/$m/pred_v2_2ch_3ep/metrics_tubedice.json) 2>&1 | grep TubeDice
done

echo "##### 2) 3ch/1ch 3ep 队列 #####"
bash $VFM/scripts/run_3ep_queue.sh

echo "##### 3) scratch 对照 #####"
for cfg in ft_fullvessel_v2_2ch ft_fullvessel_v2_3ch; do
  nch=$([ "$cfg" = ft_fullvessel_v2_2ch ] && echo 2 || echo 3)
  RUN=${cfg}_scratch
  SCKPT=$VFM/checkpoints/v2/vesselfm/finetune_full_fullvessel_${RUN}_${nch}ch
  if ls $SCKPT/*.ckpt >/dev/null 2>&1; then
    echo "[skip] $RUN"
  else
    (cd $VFM/vesselFM && python3 vesselfm/seg/finetune_pcct.py --config-name=$cfg run_name=$RUN path_to_chkpt=null) || { echo "[fail] $RUN"; continue; }
  fi
  for m in mouse_07 mouse_10; do
    (cd $VFM && python3 scripts/infer_and_metrics_multichannel.py --data_type fullvessel --shot scratch \
      --num_channels $nch --images_dir $DS/eval_v2/$m/images --masks_dir $DS/eval_v2/$m/masks \
      --ckpt "$SCKPT" --output_dir $DS/eval_v2/$m/pred_v2_${nch}ch_scratch) 2>&1 | grep -E "Dice:|clDice:"
    (cd $VFM && python3 scripts/calc_tubedice.py --pred_dir $DS/eval_v2/$m/pred_v2_${nch}ch_scratch \
      --gt_dir $DS/eval_v2/$m/masks --output $DS/eval_v2/$m/pred_v2_${nch}ch_scratch/metrics_tubedice.json) 2>&1 | grep TubeDice
  done
done
echo "##### GPU1 总队列完成 #####"
