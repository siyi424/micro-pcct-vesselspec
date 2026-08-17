#!/usr/bin/env python3
"""
Simple test to verify configs can be loaded.
"""

import sys
import os
from pathlib import Path

# Change to vesselFM directory first (relative to script location)
SCRIPT_DIR = Path(__file__).parent
VESSELFM_ROOT = SCRIPT_DIR.parent / "vesselFM"
os.chdir(VESSELFM_ROOT)
sys.path.insert(0, str(VESSELFM_ROOT))

import hydra
from omegaconf import OmegaConf
from vesselfm.seg.dataset import UnionDataset

def test_config(config_name):
    """Test a config."""
    print(f"\n{'='*60}")
    print(f"Testing: {config_name}")
    print(f"{'='*60}")

    try:
        with hydra.initialize(config_path="vesselfm/seg/configs", version_base="1.3.2"):
            cfg = hydra.compose(config_name=config_name)

        print(f"✓ Config loaded")
        print(f"  Data: {list(cfg.data.keys())}")
        print(f"  Num shots: {cfg.num_shots}")
        print(f"  LR: {cfg.lr}")
        print(f"  Run name: {cfg.run_name}")

        # Try to create dataset
        train_dataset = UnionDataset(cfg.data, "train", finetune=True)
        print(f"  Train dataset: {len(train_dataset)} samples")

        # Try to load sample
        img, mask = train_dataset[0]
        print(f"  Sample shape: img={img.shape}, mask={mask.shape}")
        print(f"✓ Test PASSED")
        return True

    except Exception as e:
        print(f"✗ Test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*60)
    print("Config Test")
    print("="*60)

    configs = [
        "ft_pcct.ft_intracranial_1",
        "ft_pcct.ft_fullvessel_1",
    ]

    results = {}
    for cfg in configs:
        results[cfg] = test_config(cfg)

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    for cfg, passed in results.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {cfg}")

    all_passed = all(results.values())
    print(f"\n{'='*60}")
    if all_passed:
        print("✓ All tests passed!")
    else:
        print("✗ Some tests failed")
    print(f"{'='*60}\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
