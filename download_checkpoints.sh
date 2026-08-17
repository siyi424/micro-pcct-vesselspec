#!/usr/bin/env bash
# Prepare and verify the local VesselSpec checkpoint directory.
#
# Checkpoints are distributed through Baidu Netdisk (Baidu does not provide a
# stable, unauthenticated command-line download API). Download and extract the
# archive manually, then run this script from the repository root.
#
# Archive: micro-pcct-vesselspec-checkpoints
# Link: https://pan.baidu.com/s/1CixI0yT_RJf-FjJ1WA0BIQ?pwd=myvr
# Extraction code: myvr
set -euo pipefail

OUT_DIR="./checkpoints"

# Manifest of fine-tuned checkpoints (mirrors checkpoints/README.md on the HF repo)
FILES=(
  README.md
  preseg_roi.pth
  nnunet_2ch_final.pth
  nnunet_3ch_final.pth
  vesselspec_3ch_3ep_best.ckpt
  vesselspec_3ch_1ep_best.ckpt
  vesselspec_2ch_1ep_best.ckpt
  vesselspec_2ch_3ep_best.ckpt
  ft_1ch_total_1ep_best.ckpt
  ft_1ch_total_3ep_best.ckpt
  ft_1ch_iodine_1ep_best.ckpt
  ft_1ch_iodine_3ep_best.ckpt
  scratch_2ch_best.ckpt
  scratch_3ch_best.ckpt
  fewshot3ch_1shot_best.ckpt
  fewshot3ch_1shot_scratch_best.ckpt
  fewshot3ch_5shot_best.ckpt
  fewshot3ch_5shot_scratch_best.ckpt
  fewshot3ch_10shot_best.ckpt
  fewshot3ch_10shot_scratch_best.ckpt
  fewshot3ch_50shot_best.ckpt
  fewshot3ch_50shot_scratch_best.ckpt
  fewshot3ch_100shot_best.ckpt
  fewshot3ch_100shot_scratch_best.ckpt
  fewshot3ch_10shot_long_best.ckpt
  fewshot3ch_100shot_long_best.ckpt
  loao_2ch_fold1_best.ckpt
  loao_2ch_fold2_best.ckpt
  loao_2ch_fold3_best.ckpt
  loao_2ch_fold4_best.ckpt
  loao_2ch_fold5_best.ckpt
  loao_2ch_fold6_best.ckpt
  loao_3ch_fold1_best.ckpt
  loao_3ch_fold2_best.ckpt
  loao_3ch_fold3_best.ckpt
  loao_3ch_fold4_best.ckpt
  loao_3ch_fold5_best.ckpt
  loao_3ch_fold6_best.ckpt
)

mkdir -p "$OUT_DIR"
echo "Checkpoint archive: https://pan.baidu.com/s/1CixI0yT_RJf-FjJ1WA0BIQ?pwd=myvr"
echo "Extraction code: myvr"
echo "Expected files: ${#FILES[@]} (34 .ckpt, 2 .pth, and a manifest README)."

missing=0
for f in "${FILES[@]}"; do
  if [ ! -f "$OUT_DIR/$f" ]; then
    echo "MISSING  $OUT_DIR/$f"
    missing=$((missing + 1))
  fi
done

if [ "$missing" -ne 0 ]; then
  echo "Checkpoint verification incomplete: ${missing} expected files are missing."
  echo "Download and extract the Baidu archive into ${OUT_DIR}/, then rerun this script."
  exit 1
fi

echo "Checkpoint verification passed: all expected files are present in ${OUT_DIR}/."
