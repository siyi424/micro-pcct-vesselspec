#!/usr/bin/env python3
"""
Simplified 2-channel inference script with pre-configured paths.

Usage:
    python scripts/infer_2ch.py                    # Use cluster paths (default)
    python scripts/infer_2ch.py --local            # Use local D: drive paths
    python scripts/infer_2ch.py --custom --images_dir /path/to/images --masks_dir /path/to/masks
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Pre-configured paths - CLUSTER
CLUSTER_PATHS = {
    "images_dir": "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/images",
    "masks_dir": "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/masks",
    "ckpt": "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/checkpoints/vesselfm/finetune_full_fullvessel_ft_fullvessel_full_2ch/finetune_full_fullvessel_ft_fullvessel_full_2ch_step:4_val_DiceMetric:0.41.ckpt",
    "output_dir": "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/infer_2ch/predictions",
}

# Pre-configured paths - LOCAL (mounted D: drive)
LOCAL_PATHS = {
    "images_dir": "/mnt/d/光子项目-黄思怡数据/FT-vesselfm/infer_2ch/images",
    "masks_dir": "/mnt/d/光子项目-黄思怡数据/FT-vesselfm/infer_2ch/masks",
    "ckpt": None,  # Need to specify manually for local
    "output_dir": "/mnt/d/光子项目-黄思怡数据/FT-vesselfm/infer_2ch/predictions",
}


def main():
    parser = argparse.ArgumentParser(
        description="Simplified 2-channel inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Use cluster paths (default)
    python scripts/infer_2ch.py
    
    # Use local D: drive paths
    python scripts/infer_2ch.py --local --ckpt /path/to/local/checkpoint.ckpt
    
    # Override specific paths
    python scripts/infer_2ch.py --output_dir /custom/output/path
    
    # Use custom paths entirely
    python scripts/infer_2ch.py --custom --images_dir /path/images --masks_dir /path/masks --ckpt /path/ckpt.pt
"""
    )
    
    # Path selection
    path_group = parser.add_mutually_exclusive_group()
    path_group.add_argument("--cluster", action="store_true", default=True,
                           help="Use cluster paths (default)")
    path_group.add_argument("--local", action="store_true",
                           help="Use local D: drive paths")
    path_group.add_argument("--custom", action="store_true",
                           help="Use custom paths (must specify all)")
    
    # Override options
    parser.add_argument("--images_dir", type=str, default=None,
                       help="Override images directory")
    parser.add_argument("--masks_dir", type=str, default=None,
                       help="Override masks directory")
    parser.add_argument("--ckpt", type=str, default=None,
                       help="Override checkpoint path")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Override output directory")
    parser.add_argument("--metrics_output", type=str, default=None,
                       help="Path to save metrics JSON")
    parser.add_argument("--use_last", action="store_true",
                       help="Use last checkpoint instead of best")
    
    args = parser.parse_args()
    
    # Select base paths
    if args.local:
        paths = LOCAL_PATHS.copy()
        print("Using LOCAL paths (D: drive)")
    elif args.custom:
        paths = {
            "images_dir": args.images_dir,
            "masks_dir": args.masks_dir,
            "ckpt": args.ckpt,
            "output_dir": args.output_dir or "./predictions",
        }
        print("Using CUSTOM paths")
    else:
        paths = CLUSTER_PATHS.copy()
        print("Using CLUSTER paths")
    
    # Apply overrides
    if args.images_dir:
        paths["images_dir"] = args.images_dir
    if args.masks_dir:
        paths["masks_dir"] = args.masks_dir
    if args.ckpt:
        paths["ckpt"] = args.ckpt
    if args.output_dir:
        paths["output_dir"] = args.output_dir
    
    # Validate paths
    missing = []
    for key, value in paths.items():
        if value is None:
            missing.append(key)
    
    if missing:
        print(f"Error: Missing required paths: {', '.join(missing)}")
        print("Please specify them using command line arguments.")
        sys.exit(1)
    
    # Build command
    cmd = [
        sys.executable,
        "scripts/infer_and_metrics_multichannel.py",
        "--data_type", "fullvessel",
        "--shot", "full",
        "--num_channels", "2",
        "--images_dir", paths["images_dir"],
        "--masks_dir", paths["masks_dir"],
        "--ckpt", paths["ckpt"],
        "--output_dir", paths["output_dir"],
    ]
    
    if args.metrics_output:
        cmd.extend(["--metrics_output", args.metrics_output])
    if args.use_last:
        cmd.append("--use_last")
    
    # Print configuration
    print("\n" + "="*80)
    print("Configuration:")
    print("="*80)
    print(f"Images:   {paths['images_dir']}")
    print(f"Masks:    {paths['masks_dir']}")
    print(f"CKPT:     {paths['ckpt']}")
    print(f"Output:   {paths['output_dir']}")
    print("="*80 + "\n")
    
    # Run
    print(f"Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
