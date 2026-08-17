#!/bin/bash
# TMI 补充：主模型 VesselSpec-3ch(3ep) 多种子重训（seed 404 为原 run，补 42/123 → 3 种子统计）
# 用法: CUDA_VISIBLE_DEVICES=<id> bash scripts/run_seeds_3ch.sh
set -u
VFM=/data/home/siyihuang/Seg-vessel/micro-pcct/ref/15-Ablation-Multi-Channel-vesselfm-cfff
DS=/data/home/siyihuang/Seg-vessel/Dataset
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_seed () {  # $1=seed
  local SEED=$1
  local RUN=ft_fullvessel_v2_3ch_3ep_s${SEED}
  local CKPT_DIR=$VFM/checkpoints/v2/vesselfm/finetune_full_fullvessel_${RUN}_3ch
  echo "===== seed $SEED ====="
  if ls "$CKPT_DIR"/*.ckpt >/dev/null 2>&1; then
    echo "[skip] 已有 checkpoint"
  else
    (cd $VFM/vesselFM && python3 vesselfm/seg/finetune_pcct.py --config-name=ft_fullvessel_v2_3ch_3ep \
      seed=$SEED run_name=$RUN) || { echo "[fail] seed $SEED 训练失败"; return; }
  fi
  for m in mouse_07 mouse_10; do
    local OUT=$DS/eval_v2/$m/pred_v2_3ch_3ep_s${SEED}
    if [ ! -f "$OUT/metrics_fullshot_3ch.json" ]; then
      (cd $VFM && python3 scripts/infer_and_metrics_multichannel.py --data_type fullvessel --shot full \
        --num_channels 3 --images_dir $DS/eval_v2/$m/images --masks_dir $DS/eval_v2/$m/masks \
        --ckpt "$CKPT_DIR" --output_dir $OUT) 2>&1 | grep -E "Dice:|clDice:"
    fi
    if [ ! -f "$OUT/metrics_tubedice.json" ]; then
      (cd $VFM && python3 scripts/calc_tubedice.py --pred_dir $OUT \
        --gt_dir $DS/eval_v2/$m/masks --output $OUT/metrics_tubedice.json) 2>&1 | grep TubeDice
    fi
    if [ ! -f "$OUT/metrics_skull.json" ]; then
      (cd $VFM && python3 scripts/calc_skull_metrics.py --pred $OUT/${m}_pred.nii.gz \
        --gt $DS/eval_v2/$m/masks/$m.nii.gz \
        --wc $DS/5-Vessel-microPCCT-all-siyi/imagesTr/$m/total_with_Ca_clip.nii.gz \
        --nc $DS/5-Vessel-microPCCT-all-siyi/imagesTr/$m/total_no_Ca_clip.nii.gz \
        --skip-tubedice) | tee $OUT/metrics_skull.txt
    fi
  done
}

run_seed 42
run_seed 123
echo "===== 种子队列全部完成 ====="
