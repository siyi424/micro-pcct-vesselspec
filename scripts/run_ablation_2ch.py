#!/usr/bin/env python3
"""
Batch runner for Ablation Study: 2-channel FT-vesselFM with RANDOM INITIALIZATION (no pre-trained weights).

This ablation study disables pre-trained weights to evaluate the impact of VesselFM pre-training.
All experiments use random weight initialization while keeping the same architecture (2-channel DynUNet).

Runs all experiments (zero-shot, 1-shot, 3-shot, 5-shot, 10-shot, 20-shot, 50-shot, 100-shot, full)
and automatically runs inference + metrics calculation after each training.

Usage:
    python scripts/run_ablation_2ch.py                    # Run all ablation experiments
    python scripts/run_ablation_2ch.py --shots 1 3 5 full # Run specific shots
    python scripts/run_ablation_2ch.py --skip-finetune    # Skip finetune, only do inference
"""

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Experiment configurations
ALL_SHOTS = ["zero", "1", "3", "5", "10", "20", "50", "100", "full"]

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
VESSELFM_ROOT = PROJECT_ROOT / "vesselFM"

# Ablation study specific paths - with "Ablation-2ch-" prefix
CHECKPOINT_BASE = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/checkpoints/ablation"


def get_experiment_config(shot):
    """Get ablation experiment configuration for a specific shot."""
    if shot == "zero":
        return {
            "config": "ablation_2ch_zero",
            "name": "Ablation-2ch-ft_fullvessel_zero",
            "num_shots": 0,
            "use_last": False,
            "use_zero_ckpt": True,  # Use special zero-shot checkpoint
        }
    elif shot == "full":
        return {
            "config": "ablation_2ch_full",
            "name": "Ablation-2ch-ft_fullvessel_full",
            "num_shots": -1,
            "use_last": False,  # Use best checkpoint
        }
    else:
        return {
            "config": f"ablation_2ch_{shot}",
            "name": f"Ablation-2ch-ft_fullvessel_{shot}",
            "num_shots": int(shot),
            "use_last": False,  # Use best checkpoint
        }


def get_best_checkpoint(ckpt_dir: Path, exp_name: str, use_zero_ckpt=False):
    """Get the checkpoint with highest validation Dice from checkpoint directory."""
    ckpt_files = list(ckpt_dir.glob("*.ckpt"))
    if not ckpt_files:
        return None

    # For zero-shot, use the special zero checkpoint
    if use_zero_ckpt:
        zero_ckpt = ckpt_dir / f"{exp_name}_zero.ckpt"
        if zero_ckpt.exists():
            return zero_ckpt
        # Fallback to any available checkpoint
        return ckpt_files[0]

    best_ckpt = None
    best_dice = -1

    for ckpt_path in ckpt_files:
        # Extract Dice value from filename: "..._val_DiceMetric:0.22.ckpt"
        match = re.search(r'val_DiceMetric:([0-9]+\.[0-9]+)', ckpt_path.name)
        if match:
            dice = float(match.group(1))
            if dice > best_dice:
                best_dice = dice
                best_ckpt = ckpt_path

    # If no step checkpoint found with Dice in name, return the latest step checkpoint
    if best_ckpt is None:
        step_ckpts = [f for f in ckpt_files if "step" in f.name and "last" not in f.name]
        if step_ckpts:
            step_ckpts.sort(key=lambda x: int(re.search(r'step:(\d+)', x.name).group(1)))
            best_ckpt = step_ckpts[-1]

    return best_ckpt


def run_finetune(exp_config, skip_if_exists=True, data_path=None, local_mode=False):
    """Run finetuning for an ablation experiment."""
    config_name = exp_config["config"]
    exp_name = exp_config["name"]
    
    ckpt_dir = Path(CHECKPOINT_BASE) / exp_name
    
    # Check if checkpoint already exists
    if skip_if_exists and ckpt_dir.exists() and list(ckpt_dir.glob("*.ckpt")):
        logger.info(f"Checkpoint directory already exists: {ckpt_dir}")
        logger.info("Skipping finetune (use --no-skip-existing to override)")
        return True

    logger.info(f"\n{'='*80}")
    logger.info(f"[ABLATION] Starting finetune: {exp_name}")
    logger.info(f"[ABLATION] Config: {config_name}")
    logger.info(f"[ABLATION] Note: Using RANDOM INITIALIZATION (no pre-trained weights)")
    logger.info(f"{'='*80}\n")

    # Build command
    cmd = [
        sys.executable, "-m", "vesselfm.seg.finetune_pcct",
        f"--config-name={config_name}"
    ]
    
    # Add Hydra override for local data path if in local mode
    if local_mode and data_path:
        # Override the data path using Hydra's override syntax
        cmd.append(f"data.fullvessel.path={data_path}")
        logger.info(f"Using local data path: {data_path}")

    # Change to vesselFM directory
    original_dir = Path.cwd()
    
    try:
        # Run finetune
        result = subprocess.run(
            cmd,
            cwd=VESSELFM_ROOT,
            capture_output=False,
            text=True,
            check=False
        )

        success = result.returncode == 0

        if success:
            logger.info(f"\n✓ [ABLATION] Finetune {exp_name} completed successfully")
        else:
            logger.error(f"\n✗ [ABLATION] Finetune {exp_name} failed with return code {result.returncode}")

        return success

    except Exception as e:
        logger.error(f"\n✗ [ABLATION] Finetune {exp_name} failed with exception: {e}")
        return False
    finally:
        import os
        os.chdir(original_dir)


def run_inference(exp_config, images_dir, masks_dir, output_dir):
    """Run inference and metrics calculation."""
    exp_name = exp_config["name"]
    use_last = exp_config.get("use_last", False)
    use_zero_ckpt = exp_config.get("use_zero_ckpt", False)
    
    ckpt_dir = Path(CHECKPOINT_BASE) / exp_name
    
    logger.info(f"\n{'='*80}")
    logger.info(f"[ABLATION] Starting inference: {exp_name}")
    logger.info(f"{'='*80}\n")

    # Find checkpoint
    if use_last:
        ckpt_files = list(ckpt_dir.glob("*_last.ckpt"))
        if not ckpt_files:
            logger.error(f"No last checkpoint found in {ckpt_dir}")
            return False
        ckpt_path = ckpt_files[0]
    else:
        ckpt_path = get_best_checkpoint(ckpt_dir, exp_name, use_zero_ckpt)
        if ckpt_path is None:
            logger.error(f"No valid checkpoint found in {ckpt_dir}")
            return False
    
    logger.info(f"Using checkpoint: {ckpt_path}")

    # Build inference command
    cmd = [
        sys.executable,
        "scripts/infer_and_metrics_multichannel.py",
        "--data_type", "fullvessel",
        "--shot", str(exp_config["num_shots"]) if exp_config["num_shots"] != -1 else "full",
        "--num_channels", "2",
        "--images_dir", str(images_dir),
        "--masks_dir", str(masks_dir),
        "--ckpt", str(ckpt_path),
        "--output_dir", str(output_dir),
    ]
    
    if use_last:
        cmd.append("--use_last")

    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=False,
            text=True,
            check=False
        )

        success = result.returncode == 0

        if success:
            logger.info(f"\n✓ [ABLATION] Inference {exp_name} completed successfully")
        else:
            logger.error(f"\n✗ [ABLATION] Inference {exp_name} failed with return code {result.returncode}")

        return success

    except Exception as e:
        logger.error(f"\n✗ [ABLATION] Inference {exp_name} failed with exception: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run Ablation Study: 2-channel FT-vesselFM with Random Initialization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
================================================================================
ABLATION STUDY: VesselFM Pre-training Impact Evaluation
================================================================================

This script runs experiments WITHOUT pre-trained weights to evaluate the 
impact of VesselFM pre-training on 2-channel vessel segmentation.

All checkpoints and results are saved with "Ablation-2ch-" prefix.

Examples:
    # Run all ablation experiments (cluster paths - default)
    python scripts/run_ablation_2ch.py
    
    # Run locally (use local D: drive paths)
    python scripts/run_ablation_2ch.py --local
    
    # Run specific shots
    python scripts/run_ablation_2ch.py --shots 1 3 5 full
    
    # Skip finetune (only run inference with existing checkpoints)
    python scripts/run_ablation_2ch.py --skip-finetune
    
    # Force re-run even if checkpoints exist
    python scripts/run_ablation_2ch.py --no-skip-existing
"""
    )
    parser.add_argument(
        "--shots",
        nargs="+",
        choices=ALL_SHOTS + ["all"],
        default=["all"],
        help="Which shot settings to run (default: all)"
    )
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Skip finetune, only run inference with existing checkpoints"
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Force re-run finetune even if checkpoints exist"
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local D: drive paths instead of cluster paths"
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Path to images directory (default: auto based on --local)"
    )
    parser.add_argument(
        "--masks_dir",
        type=str,
        default=None,
        help="Path to masks directory (default: auto based on --local)"
    )
    parser.add_argument(
        "--output_base",
        type=str,
        default=None,
        help="Base path for output predictions (default: auto based on --local)"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Override training data path (default: auto based on --local)"
    )

    args = parser.parse_args()

    # Determine which shots to run
    if "all" in args.shots:
        shots_to_run = ALL_SHOTS
    else:
        shots_to_run = args.shots

    # Set default paths based on --local flag
    if args.local:
        # Local D: drive paths
        default_images_dir = "/mnt/d/光子项目-黄思怡数据/FT-vesselfm/infer_2ch/images"
        default_masks_dir = "/mnt/d/光子项目-黄思怡数据/FT-vesselfm/infer_2ch/masks"
        default_output_base = "/mnt/d/光子项目-黄思怡数据/FT-vesselfm/infer_2ch/predictions_ablation"
        default_data_path = "/mnt/d/光子项目-黄思怡数据/FT-vesselfm/Dataset/fullvessel"
        default_chkpt_folder = "/mnt/d/光子项目-黄思怡数据/FT-vesselfm/checkpoints/ablation"
    else:
        # Cluster paths (default)
        default_images_dir = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/images"
        default_masks_dir = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/masks"
        default_output_base = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/predictions_ablation"
        default_data_path = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/Dataset/fullvessel"
        default_chkpt_folder = "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/checkpoints/ablation"

    # Use provided args or defaults
    images_dir = args.images_dir or default_images_dir
    masks_dir = args.masks_dir or default_masks_dir
    output_base = Path(args.output_base or default_output_base)
    data_path = args.data_path or default_data_path

    logger.info(f"\n{'='*80}")
    logger.info(f"ABLATION STUDY: 2-Channel FT-vesselFM (Random Initialization)")
    logger.info(f"{'='*80}")
    logger.info(f"Mode: {'LOCAL' if args.local else 'CLUSTER'}")
    logger.info(f"Starting at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Shots to run: {', '.join(shots_to_run)}")
    logger.info(f"Skip finetune: {args.skip_finetune}")
    logger.info(f"{'='*80}")
    logger.info(f"Data path: {data_path}")
    logger.info(f"Images: {images_dir}")
    logger.info(f"Masks: {masks_dir}")
    logger.info(f"Output: {output_base}")
    logger.info(f"Checkpoint: {CHECKPOINT_BASE}")
    logger.info(f"{'='*80}\n")

    # Run experiments
    results = []
    for shot in shots_to_run:
        exp_config = get_experiment_config(shot)
        shot_str = shot if shot in ["zero", "full"] else f"{shot}shot"
        output_dir = output_base / f"Ablation-2ch-{shot_str}"

        result = {
            "shot": shot,
            "config": exp_config["config"],
            "finetune_success": False,
            "inference_success": False,
        }

        # Step 1: Finetune (unless skipped)
        if not args.skip_finetune:
            result["finetune_success"] = run_finetune(
                exp_config,
                skip_if_exists=not args.no_skip_existing,
                data_path=data_path,
                local_mode=args.local
            )
            
            # If finetune failed, skip inference
            if not result["finetune_success"]:
                logger.error(f"[ABLATION] Finetune failed for {shot}, skipping inference")
                results.append(result)
                continue
        else:
            result["finetune_success"] = True  # Mark as success since we're skipping

        # Step 2: Inference and metrics
        result["inference_success"] = run_inference(
            exp_config,
            Path(images_dir),
            Path(masks_dir),
            output_dir
        )

        results.append(result)

    # Print summary
    logger.info(f"\n{'='*80}")
    logger.info("ABLATION STUDY SUMMARY")
    logger.info(f"{'='*80}\n")

    for r in results:
        finetune_status = "✓" if r["finetune_success"] else "✗"
        inference_status = "✓" if r["inference_success"] else "✗"
        logger.info(f"  {r['shot']:>6}: Finetune {finetune_status}, Inference {inference_status}")

    # Count successes
    finetune_ok = sum(1 for r in results if r["finetune_success"])
    inference_ok = sum(1 for r in results if r["inference_success"])
    
    logger.info(f"\nTotal: {len(results)} experiments")
    logger.info(f"Finetune successful: {finetune_ok}/{len(results)}")
    logger.info(f"Inference successful: {inference_ok}/{len(results)}")
    logger.info(f"\n{'='*80}\n")

    # Save results to JSON with ablation prefix
    results_file = PROJECT_ROOT / "scripts" / f"ablation_2ch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to: {results_file}")

    # Exit with error code if any failed
    if any(not r["finetune_success"] or not r["inference_success"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
