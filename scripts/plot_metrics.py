"""
Collect metrics from experiment outputs and generate plots.

This script reads metrics from:
1. Inference output (stdout/stderr)
2. Checkpoint directories
3. WandB logs (optional)

Then generates comparison plots.
"""

import re
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ========================================================================
# Configuration
# ========================================================================
CLUSTER_DATA_ROOT = Path("/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm")
PREDICTIONS_DIR = CLUSTER_DATA_ROOT / "infer_intracranial" / "predictions"
FULLVESSEL_PRED_DIR = CLUSTER_DATA_ROOT / "infer_fullvessel" / "predictions"
METRICS_DIR = CLUSTER_DATA_ROOT / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# ========================================================================
# Parse metrics from inference output
# ========================================================================
def parse_inference_output(output_file):
    """Parse Dice and clDice from inference output."""
    if not Path(output_file).exists():
        return None

    content = Path(output_file).read_text()

    # Look for lines like "Dice: 0.7234, clDice: 0.6543"
    dice_match = re.search(r"Dice:\s*([\d.]+)", content)
    cldice_match = re.search(r"clDice:\s*([\d.]+)", content)

    if dice_match and cldice_match:
        return {
            "dice": float(dice_match.group(1)),
            "cldice": float(cldice_match.group(1)),
        }
    return None


# ========================================================================
# Manual metrics input (when parsing fails)
# ========================================================================
def get_manual_metrics():
    """
    Prompt user to manually input metrics if automatic parsing fails.
    Returns a dict with structure:
    {
        ("intracranial", "0shot"): {"dice": 0.7, "cldice": 0.65},
        ...
    }
    """
    print("\n" + "="*60)
    print("MANUAL METRICS INPUT")
    print("="*60)
    print("Please enter metrics for each experiment.")
    print("Format: dice,cldice (e.g., 0.7234,0.6543)")
    print("Press Enter to skip an experiment.\n")

    metrics = {}
    data_types = [("intracranial", "Intracranial"), ("fullvessel", "Fullvessel")]
    shots = ["0shot", "1shot", "3shot", "5shot", "full"]

    for dt_name, dt_label in data_types:
        print(f"\n--- {dt_label.upper()} ---")
        for shot in shots:
            prompt = f"{dt_label} - {shot}: "
            user_input = input(prompt).strip()

            if user_input:
                try:
                    parts = user_input.split(",")
                    dice = float(parts[0])
                    cldice = float(parts[1]) if len(parts) > 1 else None
                    metrics[(dt_name, shot)] = {"dice": dice, "cldice": cldice}
                except ValueError:
                    print(f"  Invalid format, skipping {shot}")
            else:
                print(f"  Skipping {shot}")

    return metrics


# ========================================================================
# Plotting functions
# ========================================================================
def plot_metrics_comparison(metrics_dict):
    """
    Plot metrics across different shots for both data types.

    Args:
        metrics_dict: Dict with keys like ("intracranial", "0shot")
                      and values like {"dice": 0.7, "cldice": 0.65}
    """
    # Convert to DataFrame
    data = []
    shot_order = ["0shot", "1shot", "3shot", "5shot", "full"]
    shot_labels = ["0-shot", "1-shot", "3-shot", "5-shot", "Full"]

    for (data_type, shot), metrics in metrics_dict.items():
        if metrics.get("dice") is not None:
            data.append({
                "data_type": "Intracranial" if data_type == "intracranial" else "Full vessel",
                "shot": shot,
                "shot_label": shot_labels[shot_order.index(shot)] if shot in shot_order else shot,
                "dice": metrics.get("dice"),
                "cldice": metrics.get("cldice"),
            })

    df = pd.DataFrame(data)

    if df.empty:
        print("No metrics data to plot!")
        return

    # Set plotting style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14, 6)
    plt.rcParams['font.size'] = 12

    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Plot Dice
    ax = axes[0]
    for data_type in ["Intracranial", "Full vessel"]:
        df_type = df[df["data_type"] == data_type]
        if not df_type.empty:
            ax.plot(df_type["shot_label"], df_type["dice"],
                   marker='o', linewidth=2.5, markersize=10, label=data_type)

    ax.set_xlabel("Number of Shots", fontsize=14, fontweight='bold')
    ax.set_ylabel("Dice Score", fontsize=14, fontweight='bold')
    ax.set_title("Dice Score vs Shots", fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    ax.set_xticks(range(len(shot_labels)))
    ax.set_xticklabels(shot_labels, rotation=0)

    # Add value labels on points
    for data_type in ["Intracranial", "Full vessel"]:
        df_type = df[df["data_type"] == data_type]
        if not df_type.empty:
            for x, y in zip(range(len(df_type)), df_type["dice"]):
                ax.annotate(f'{y:.3f}', (x, y), textcoords="offset points",
                           xytext=(0,10), ha='center', fontsize=10)

    # Plot clDice
    ax = axes[1]
    for data_type in ["Intracranial", "Full vessel"]:
        df_type = df[df["data_type"] == data_type]
        if not df_type.empty:
            ax.plot(df_type["shot_label"], df_type["cldice"],
                   marker='s', linewidth=2.5, markersize=10, label=data_type)

    ax.set_xlabel("Number of Shots", fontsize=14, fontweight='bold')
    ax.set_ylabel("clDice Score", fontsize=14, fontweight='bold')
    ax.set_title("clDice Score vs Shots", fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    ax.set_xticks(range(len(shot_labels)))
    ax.set_xticklabels(shot_labels, rotation=0)

    # Add value labels on points
    for data_type in ["Intracranial", "Full vessel"]:
        df_type = df[df["data_type"] == data_type]
        if not df_type.empty:
            for x, y in zip(range(len(df_type)), df_type["cldice"]):
                if y is not None:
                    ax.annotate(f'{y:.3f}', (x, y), textcoords="offset points",
                               xytext=(0,10), ha='center', fontsize=10)

    plt.tight_layout()

    # Save figure
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fig_path = METRICS_DIR / f"metrics_comparison_{timestamp}.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved metrics plot to: {fig_path}")

    # Also save CSV
    csv_path = METRICS_DIR / f"metrics_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ Saved metrics CSV to: {csv_path}")

    # Print summary table
    print("\n" + "="*60)
    print("METRICS SUMMARY")
    print("="*60)
    summary_df = df.pivot(index="shot_label", columns="data_type", values=["dice", "cldice"])
    print(summary_df.to_string())


def create_sample_plot():
    """Create a sample plot structure for reference."""
    # Sample data
    sample_data = {
        ("intracranial", "0shot"): {"dice": 0.65, "cldice": 0.60},
        ("intracranial", "1shot"): {"dice": 0.72, "cldice": 0.67},
        ("intracranial", "3shot"): {"dice": 0.78, "cldice": 0.73},
        ("intracranial", "5shot"): {"dice": 0.81, "cldice": 0.76},
        ("intracranial", "full"): {"dice": 0.85, "cldice": 0.80},
        ("fullvessel", "0shot"): {"dice": 0.60, "cldice": 0.55},
        ("fullvessel", "1shot"): {"dice": 0.68, "cldice": 0.62},
        ("fullvessel", "3shot"): {"dice": 0.75, "cldice": 0.70},
        ("fullvessel", "5shot"): {"dice": 0.79, "cldice": 0.74},
        ("fullvessel", "full"): {"dice": 0.83, "cldice": 0.78},
    }

    plot_metrics_comparison(sample_data)


# ========================================================================
# Main
# ========================================================================
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Plot metrics from experiments")
    parser.add_argument("--manual", action="store_true", help="Manually input metrics")
    parser.add_argument("--sample", action="store_true", help="Create sample plot")
    args = parser.parse_args()

    if args.sample:
        create_sample_plot()
        return

    if args.manual:
        metrics = get_manual_metrics()
        if metrics:
            plot_metrics_comparison(metrics)
        else:
            print("No metrics entered.")
    else:
        print("Please use --manual to input metrics, or --sample to create a sample plot.")


if __name__ == "__main__":
    main()
