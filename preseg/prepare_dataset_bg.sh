#!/bin/bash
# Run dataset preparation in the background.
# Optional arguments: ./prepare_dataset_bg.sh [input_dir] [output_dir]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT_DIR="${1:-${INPUT_DIR:-$SCRIPT_DIR/data/raw}}"
OUTPUT_DIR="${2:-${OUTPUT_DIR:-$SCRIPT_DIR/data/PreSeg-Dataset}}"
LOG_FILE="${LOG_FILE:-$OUTPUT_DIR/prepare_dataset.log}"

mkdir -p "$OUTPUT_DIR"
echo "开始数据准备..." > "$LOG_FILE"
echo "输入目录: $INPUT_DIR" >> "$LOG_FILE"
echo "输出目录: $OUTPUT_DIR" >> "$LOG_FILE"
echo "开始时间: $(date)" >> "$LOG_FILE"
echo "" >> "$LOG_FILE"

cd "$SCRIPT_DIR"
python prepare_dataset.py --input_dir "$INPUT_DIR" --output_dir "$OUTPUT_DIR" \
  --val_cases zehao-head2 head --seed 42 >> "$LOG_FILE" 2>&1

echo "" >> "$LOG_FILE"
echo "完成时间: $(date)" >> "$LOG_FILE"
echo "数据准备完成！"
