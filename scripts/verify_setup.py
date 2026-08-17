#!/usr/bin/env python3
"""
Verification script to check if the configuration setup is correct.
"""

import sys
from pathlib import Path

# Add paths (relative to script location)
SCRIPT_DIR = Path(__file__).parent
VESSELFM_ROOT = SCRIPT_DIR.parent / "vesselFM"
sys.path.insert(0, str(VESSELFM_ROOT))

import hydra
from omegaconf import OmegaConf

print("="*80)
print("FT-vesselFM Configuration Verification")
print("="*80)

# Check if config files exist
print("\n1. Checking data config files...")
data_configs = [
    "vesselfm/seg/configs/data/ft_pcct/default_finetune.yaml",
    "vesselfm/seg/configs/data/ft_pcct/intracranial.yaml",
    "vesselfm/seg/configs/data/ft_pcct/fullvessel.yaml",
]

for config in data_configs:
    config_path = VESSELFM_ROOT / config
    if config_path.exists():
        print(f"  ✓ {config}")
    else:
        print(f"  ✗ {config} NOT FOUND")

print("\n2. Checking experiment config files...")
exp_configs = [
    "vesselfm/seg/configs/ft_pcct/ft_intracranial_1.yaml",
    "vesselfm/seg/configs/ft_pcct/ft_intracranial_3.yaml",
    "vesselfm/seg/configs/ft_pcct/ft_intracranial_5.yaml",
    "vesselfm/seg/configs/ft_pcct/ft_intracranial_full.yaml",
    "vesselfm/seg/configs/ft_pcct/ft_fullvessel_1.yaml",
    "vesselfm/seg/configs/ft_pcct/ft_fullvessel_3.yaml",
    "vesselfm/seg/configs/ft_pcct/ft_fullvessel_5.yaml",
    "vesselfm/seg/configs/ft_pcct/ft_fullvessel_full.yaml",
]

for config in exp_configs:
    config_path = VESSELFM_ROOT / config
    if config_path.exists():
        print(f"  ✓ {config}")
    else:
        print(f"  ✗ {config} NOT FOUND")

print("\n3. Checking finetune_pcct.py...")
finetune_path = VESSELFM_ROOT / "vesselfm/seg/finetune_pcct.py"
if finetune_path.exists():
    print(f"  ✓ finetune_pcct.py found")
else:
    print(f"  ✗ finetune_pcct.py NOT FOUND")

print("\n4. Testing hydra config composition...")
try:
    from vesselfm.seg import finetune_pcct
    print("  ✓ finetune_pcct module imports successfully")
except Exception as e:
    print(f"  ✗ Failed to import finetune_pcct: {e}")

print("\n5. Checking dataset paths...")
dataset_paths = [
    "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/Dataset/intracranial",
    "/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/Dataset/fullvessel",
]

for path in dataset_paths:
    p = Path(path)
    if p.exists():
        train_exists = (p / "train").exists()
        val_exists = (p / "val").exists()
        test_exists = (p / "test").exists()
        print(f"  ✓ {path}")
        print(f"    - train: {'✓' if train_exists else '✗'}")
        print(f"    - val: {'✓' if val_exists else '✗'}")
        print(f"    - test: {'✓' if test_exists else '✗'}")
    else:
        print(f"  ✗ {path} NOT FOUND")

print("\n6. Checking checkpoint path...")
ckpt_path = VESSELFM_ROOT.parent / "checkpoints" / "vesselFM_base.pt"
if ckpt_path.exists():
    print(f"  ✓ vesselFM_base.pt found")
else:
    print(f"  ✗ vesselFM_base.pt NOT FOUND")
    print(f"    Path: {ckpt_path}")

print("\n" + "="*80)
print("Verification complete!")
print("="*80)
