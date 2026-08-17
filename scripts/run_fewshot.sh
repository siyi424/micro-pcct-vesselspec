#!/bin/bash
# few-shot 曲线：VesselSpec-3ch（预训练）与 3ch-scratch（从零），固定 shots.json 病例
# 用法: CUDA_VISIBLE_DEVICES=<id> bash scripts/run_fewshot.sh
set -u
VFM=/data/home/siyihuang/Seg-vessel/micro-pcct/ref/15-Ablation-Multi-Channel-vesselfm-cfff
DS=/data/home/siyihuang/Seg-vessel/Dataset
N=$DS/5-Vessel-microPCCT-all-siyi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_series () {  # $1=tag(ft|scratch)
  for shot in 1 5 10 50 100; do
    RUN=ft_fs3ch_${shot}shot$([ "$1" = scratch ] && echo _scratch)
    CKPT_DIR=$VFM/checkpoints/v2/vesselfm/finetune_${shot}shot_fullvessel_${RUN}_3ch
    echo "===== $RUN ====="
    EXTRA=""
    [ "$1" = scratch ] && EXTRA="path_to_chkpt=null"
    if ls "$CKPT_DIR"/*.ckpt >/dev/null 2>&1; then
      echo "[skip] 已有 checkpoint"
    else
      (cd $VFM/vesselFM && python3 vesselfm/seg/finetune_pcct.py --config-name=ft_fewshot_v2_3ch \
        num_shots=$shot run_name=$RUN $EXTRA) || { echo "[fail] $RUN"; continue; }
    fi
    for m in mouse_07 mouse_10; do
      OUT=$DS/eval_v2/$m/pred_fs3ch_${shot}shot$([ "$1" = scratch ] && echo _scratch)
      (cd $VFM && python3 scripts/infer_and_metrics_multichannel.py --data_type fullvessel \
        --shot ${shot}shot --num_channels 3 --images_dir $DS/eval_v2/$m/images \
        --masks_dir $DS/eval_v2/$m/masks --ckpt "$CKPT_DIR" --output_dir $OUT) 2>&1 | grep -E "Dice:|clDice:"
      (cd $VFM && python3 scripts/calc_skull_metrics.py --pred $OUT/${m}_pred.nii.gz \
        --gt $DS/eval_v2/$m/masks/$m.nii.gz --wc $N/imagesTr/$m/total_with_Ca_clip.nii.gz \
        --nc $N/imagesTr/$m/total_no_Ca_clip.nii.gz --skip-tubedice) 2>&1 | grep skull
    done
  done
}

run_series ft
run_series scratch
echo "##### few-shot 全部完成 #####"
