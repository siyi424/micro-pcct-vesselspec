#!/bin/bash
# Run all 2-channel FT-vesselFM experiments (zero-shot, 1-shot, 3-shot, 5-shot, 10-shot, 20-shot, 50-shot, 100-shot, full)
# Each experiment includes finetune + inference + metrics calculation

cd "$(dirname "$0")/.."

echo "================================================================================"
echo "FT-vesselFM 2-Channel Experiments"
echo "================================================================================"
echo ""
echo "This script will run:"
echo "  - Zero-shot evaluation"
echo "  - Few-shot finetuning: 1, 3, 5, 10, 20, 50, 100 shots"
echo "  - Full dataset finetuning"
echo ""
echo "Each experiment includes:"
echo "  1. Finetune the model"
echo "  2. Run inference on test data"
echo "  3. Calculate Dice and clDice metrics"
echo ""
echo "================================================================================"
echo ""

# Parse arguments
SKIP_FINETUNE=""
NO_SKIP_EXISTING=""
LOCAL_MODE=""
SHOTS="all"

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-finetune)
            SKIP_FINETUNE="--skip-finetune"
            shift
            ;;
        --no-skip-existing)
            NO_SKIP_EXISTING="--no-skip-existing"
            shift
            ;;
        --local)
            LOCAL_MODE="--local"
            shift
            ;;
        --shots)
            shift
            SHOTS=""
            while [[ $# -gt 0 ]] && [[ ! "$1" =~ ^-- ]]; do
                SHOTS="$SHOTS $1"
                shift
            done
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --local               Use local D: drive paths instead of cluster paths"
            echo "  --skip-finetune       Skip finetune, only run inference with existing checkpoints"
            echo "  --no-skip-existing    Force re-run finetune even if checkpoints exist"
            echo "  --shots SHOTS...      Run specific shots (default: all)"
            echo "                        Examples: --shots 1 3 5 full"
            echo "                                  --shots zero 1 3 5 10 20 50 100 full"
            echo "  --help, -h            Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0                                    # Run all experiments (cluster)"
            echo "  $0 --local                            # Run all experiments (local D: drive)"
            echo "  $0 --shots 1 3 5 full                 # Run only 1, 3, 5 shots and full"
            echo "  $0 --local --shots 1 3 5              # Run locally with specific shots"
            echo "  $0 --skip-finetune                    # Only run inference (use existing checkpoints)"
            echo "  $0 --no-skip-existing                 # Force re-run all finetuning"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Run the Python script
python scripts/run_experiments_2ch.py $LOCAL_MODE $SKIP_FINETUNE $NO_SKIP_EXISTING --shots $SHOTS

EXIT_CODE=$?

echo ""
echo "================================================================================"
if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ All experiments completed successfully!"
else
    echo "✗ Some experiments failed. Check the logs above."
fi
echo "================================================================================"

exit $EXIT_CODE
