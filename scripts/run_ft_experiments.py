#!/usr/bin/env python3
"""
Batch runner for FT-vesselFM experiments.

Runs all 8 experiments (2 data types × 4 shot settings) and collects results.
"""

import os
import subprocess
import sys
from pathlib import Path
import json
import csv
from datetime import datetime


# Experiment configurations
EXPERIMENTS = [
    # Intracranial experiments
    {"config": "ft_intracranial_1", "name": "ft_intracranial_1shot"},
    {"config": "ft_intracranial_3", "name": "ft_intracranial_3shot"},
    {"config": "ft_intracranial_5", "name": "ft_intracranial_5shot"},
    {"config": "ft_intracranial_full", "name": "ft_intracranial_full"},

    # Full vessel experiments
    {"config": "ft_fullvessel_1", "name": "ft_fullvessel_1shot"},
    {"config": "ft_fullvessel_3", "name": "ft_fullvessel_3shot"},
    {"config": "ft_fullvessel_5", "name": "ft_fullvessel_5shot"},
    {"config": "ft_fullvessel_full", "name": "ft_fullvessel_full"},
]

# Paths (relative to script location)
SCRIPT_DIR = Path(__file__).parent
VESSELFM_ROOT = SCRIPT_DIR.parent / "vesselFM"
SCRIPT_PATH = VESSELFM_ROOT / "vesselfm" / "seg" / "finetune_pcct.py"
RESULTS_CSV = SCRIPT_DIR / "experiment_results.csv"


def run_experiment(exp_config):
    """Run a single experiment."""
    config_name = exp_config["config"]
    exp_name = exp_config["name"]

    print(f"\n{'='*80}")
    print(f"Starting experiment: {exp_name}")
    print(f"Config: {config_name}")
    print(f"{'='*80}\n")

    # Build command
    cmd = [
        sys.executable, "-m", "vesselfm.seg.finetune_pcct",
        f"--config-name={config_name}"
    ]

    # Change to vesselFM directory
    original_dir = os.getcwd()
    os.chdir(VESSELFM_ROOT)

    try:
        # Run experiment
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False
        )

        # Log output
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr, file=sys.stderr)

        success = result.returncode == 0

        if success:
            print(f"\n✓ Experiment {exp_name} completed successfully")
        else:
            print(f"\n✗ Experiment {exp_name} failed with return code {result.returncode}")

        return {
            "name": exp_name,
            "config": config_name,
            "success": success,
            "returncode": result.returncode,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        print(f"\n✗ Experiment {exp_name} failed with exception: {e}")
        return {
            "name": exp_name,
            "config": config_name,
            "success": False,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }
    finally:
        os.chdir(original_dir)


def save_results(results):
    """Save experiment results to CSV."""
    with open(RESULTS_CSV, "w", newline="") as f:
        fieldnames = ["name", "config", "success", "returncode", "error", "timestamp"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result)

    print(f"\nResults saved to {RESULTS_CSV}")


def print_summary(results):
    """Print experiment summary."""
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}\n")

    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    print(f"Total experiments: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}\n")

    if successful:
        print("Successful experiments:")
        for r in successful:
            print(f"  ✓ {r['name']}")

    if failed:
        print("\nFailed experiments:")
        for r in failed:
            error_info = f" (error: {r.get('error', 'N/A')})" if "error" in r else f" (returncode: {r.get('returncode', 'N/A')})"
            print(f"  ✗ {r['name']}{error_info}")

    print(f"\n{'='*80}\n")


def main():
    """Run all experiments."""
    print(f"\nFT-vesselFM Batch Experiment Runner")
    print(f"Starting at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total experiments to run: {len(EXPERIMENTS)}")

    # Check if vesselFM directory exists
    if not VESSELFM_ROOT.exists():
        print(f"Error: vesselFM directory not found at {VESSELFM_ROOT}")
        sys.exit(1)

    # Check if script exists
    if not SCRIPT_PATH.exists():
        print(f"Error: finetune_pcct.py not found at {SCRIPT_PATH}")
        sys.exit(1)

    # Ask for confirmation
    print(f"\nExperiments to run:")
    for exp in EXPERIMENTS:
        print(f"  - {exp['name']}")

    response = input("\nProceed with running all experiments? (yes/no): ")
    if response.lower() not in ["yes", "y"]:
        print("Aborted.")
        sys.exit(0)

    # Run experiments
    results = []
    for i, exp_config in enumerate(EXPERIMENTS, 1):
        print(f"\n[{i}/{len(EXPERIMENTS)}]", end=" ")
        result = run_experiment(exp_config)
        results.append(result)

        # Ask whether to continue if this experiment failed
        if not result["success"] and i < len(EXPERIMENTS):
            cont = input(f"\nExperiment {exp_config['name']} failed. Continue with remaining experiments? (yes/no): ")
            if cont.lower() not in ["yes", "y"]:
                print("Stopping batch run.")
                break

    # Save and display results
    save_results(results)
    print_summary(results)

    # Exit with error code if any experiments failed
    if any(not r["success"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
