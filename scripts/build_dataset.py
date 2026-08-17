"""
Build multimodal vessel segmentation dataset for FT-vesselFM.

This script:
1. Loads nii.gz files from case directories (No-Ca or with-Ca)
2. Generates 128x128x128 npy patches using sliding window
3. Splits all patches into train/val/test folders
4. Handles multimodal data (Total, Iodine, Calcium)

Usage:
    # Single-modal (intracranial, No-Ca)
    python scripts/build_dataset.py \\
        --input_root "/mnt/d/光子项目-黄思怡数据/AAA-dataset-seg" \\
        --output_root "/path/to/output" \\
        --data_type intracranial

    # Multimodal (full vessel, with-Ca)
    python scripts/build_dataset.py \\
        --input_root "/mnt/d/光子项目-黄思怡数据/AAA-dataset-seg" \\
        --output_root "/path/to/output" \\
        --data_type fullvessel
"""

import argparse
import os
import pathlib
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


# =============================================================================
# Configuration
# =============================================================================
TARGET_SHAPE = (128, 128, 128)
PATCH_STRIDE = 64

# File naming mappings
SINGLE_MODAL_FILES = {
    "img": "total_no_Ca_clip.nii.gz",
    "mask": "result_auto_modify_no_Ca.nii.gz",
}

MULTIMODAL_FILES = {
    "total": "total_with_Ca_clip.nii.gz",
    "iodine": "I_with_Ca_clip.nii.gz",
    "calcium": "HAP_with_Ca_clip.nii.gz",
    "mask": "result_auto_modify.nii.gz",
}


# =============================================================================
# Preprocessing functions
# =============================================================================
def load_nifti(path: str) -> np.ndarray:
    """Load nifti image and return data array."""
    nii = nib.load(path)
    data = nii.get_fdata()
    return data


def pad_to_min_shape(volume: np.ndarray, target_shape) -> np.ndarray:
    """对称零填充到不小于 target_shape 的尺寸"""
    pads = []
    for dim, tgt in zip(volume.shape, target_shape):
        if dim >= tgt:
            pads.append((0, 0))
        else:
            total = tgt - dim
            pad_before = total // 2
            pad_after = total - pad_before
            pads.append((pad_before, pad_after))
    return np.pad(volume, pads, mode="constant")


def get_axes_starts(shape, target_shape, stride: int):
    """Calculate sliding window start positions for each axis."""
    axes_starts = []
    for dim, tgt in zip(shape, target_shape):
        starts = list(range(0, max(dim - tgt, 0) + 1, stride))
        last = dim - tgt
        if last not in starts:
            starts.append(last)
        axes_starts.append(sorted(set(starts)))
    return axes_starts


def sliding_window_patches(volume: np.ndarray, target_shape, stride: int, axes_starts=None):
    """生成覆盖全域的滑窗 patch（末端补齐）"""
    if axes_starts is None:
        axes_starts = get_axes_starts(volume.shape, target_shape, stride)
    for z in axes_starts[0]:
        for y in axes_starts[1]:
            for x in axes_starts[2]:
                slices = (
                    slice(z, z + target_shape[0]),
                    slice(y, y + target_shape[1]),
                    slice(x, x + target_shape[2]),
                )
                yield volume[slices]


# =============================================================================
# Progress bar
# =============================================================================
class _SimplePbar:
    """Simple progress bar fallback."""
    def __init__(self, total: int, desc: str = ""):
        self.total = max(int(total), 0)
        self.desc = desc
        self.n = 0
        self.t0 = 0
        self._last_len = 0
        self._render()

    def update(self, k: int = 1):
        self.n = min(self.total, self.n + k)
        self._render()

    def close(self):
        print()

    def _render(self):
        if self.total <= 0:
            msg = f"{self.desc} 0/0"
            print(f"\r{msg}{' ' * max(0, self._last_len - len(msg))}", end="", flush=True)
            self._last_len = len(msg)
            return
        frac = self.n / self.total if self.total > 0 else 0
        bar_w = 28
        filled = int(bar_w * frac)
        bar = "#" * filled + "-" * (bar_w - filled)
        pct = frac * 100
        msg = f"{self.desc} [{bar}] {self.n}/{self.total} ({pct:5.1f}%)"
        print(f"\r{msg}{' ' * max(0, self._last_len - len(msg))}", end="", flush=True)
        self._last_len = len(msg)


def _pbar(total: int, desc: str):
    """Create progress bar."""
    if tqdm is not None:
        return tqdm(total=total, desc=desc, unit="item", dynamic_ncols=True, leave=True)
    return _SimplePbar(total=total, desc=desc)


# =============================================================================
# Splitting functions
# =============================================================================
def _split(items, train_ratio: float, val_ratio: float, seed: int):
    """Split items into train/val/test."""
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Invalid ratios: require 0<train<1, 0<=val<1, train+val<1")
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)

    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = items[:n_train]
    val = items[n_train : n_train + n_val]
    test = items[n_train + n_val :]
    return train, val, test


def _safe_rmtree(path: Path):
    """Safely remove tree or file."""
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _move_or_copy(src: Path, dst: Path, *, copy: bool = False):
    """Move or copy from src to dst."""
    if dst.exists():
        _safe_rmtree(dst)

    if copy:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        return

    try:
        src.rename(dst)
    except Exception:
        shutil.move(str(src), str(dst))


# =============================================================================
# Main processing functions
# =============================================================================
def process_single_modal_case(
    case_dir: pathlib.Path,
    pool_dir: pathlib.Path,
    case_prefix: str,
    start_index: int = 0,
    show_progress: bool = True,
) -> int:
    """Process single-modal case (No-Ca)."""
    img_path = case_dir / SINGLE_MODAL_FILES["img"]
    mask_path = case_dir / SINGLE_MODAL_FILES["mask"]

    if not (img_path.exists() and mask_path.exists()):
        print(f"Skip invalid case: {case_dir}")
        return start_index

    # Load nii.gz
    img = load_nifti(str(img_path))
    mask = load_nifti(str(mask_path))

    # Pad to minimum shape
    img = pad_to_min_shape(img, TARGET_SHAPE)
    mask = pad_to_min_shape(mask, TARGET_SHAPE)

    # Calculate sliding window positions
    axes_starts = get_axes_starts(img.shape, TARGET_SHAPE, PATCH_STRIDE)
    total = len(axes_starts[0]) * len(axes_starts[1]) * len(axes_starts[2])

    # Create progress bar
    pbar = _pbar(total, f"{case_prefix}") if show_progress else None

    # Generate and save patches
    for sample_id, (img_patch, mask_patch) in enumerate(
        zip(
            sliding_window_patches(img, TARGET_SHAPE, PATCH_STRIDE, axes_starts),
            sliding_window_patches(mask, TARGET_SHAPE, PATCH_STRIDE, axes_starts),
        ),
        start=start_index,
    ):
        sample_dir = pool_dir / f"{case_prefix}_{sample_id:04d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Save as img_total.npy (consistent with multimodal naming)
        np.save(sample_dir / "img_total.npy", img_patch.astype(np.float32))
        np.save(sample_dir / "mask.npy", mask_patch.astype(np.uint8))

        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    next_index = start_index + total
    return next_index


def process_multimodal_case(
    case_dir: pathlib.Path,
    pool_dir: pathlib.Path,
    case_prefix: str,
    start_index: int = 0,
    show_progress: bool = True,
) -> int:
    """Process multimodal case (with-Ca)."""
    # Check all required files exist
    paths = {}
    for key, filename in MULTIMODAL_FILES.items():
        path = case_dir / filename
        if not path.exists():
            print(f"Skip invalid case: {case_dir} (missing {filename})")
            return start_index
        paths[key] = path

    # Load all modalities
    volumes = {}
    for key, path in paths.items():
        volumes[key] = load_nifti(str(path))

    # Pad to minimum shape (use same padding for all modalities)
    img_shape = volumes["total"].shape
    for key in volumes:
        volumes[key] = pad_to_min_shape(volumes[key], TARGET_SHAPE)

    # Calculate sliding window positions
    axes_starts = get_axes_starts(volumes["total"].shape, TARGET_SHAPE, PATCH_STRIDE)
    total = len(axes_starts[0]) * len(axes_starts[1]) * len(axes_starts[2])

    # Create progress bar
    pbar = _pbar(total, f"{case_prefix}") if show_progress else None

    # Generate patches for all modalities
    for sample_id in range(start_index, start_index + total):
        sample_dir = pool_dir / f"{case_prefix}_{sample_id:04d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Get patch indices
        rel_idx = sample_id - start_index
        z_idx = rel_idx // (len(axes_starts[1]) * len(axes_starts[2]))
        y_idx = (rel_idx // len(axes_starts[2])) % len(axes_starts[1])
        x_idx = rel_idx % len(axes_starts[2])

        z = axes_starts[0][z_idx]
        y = axes_starts[1][y_idx]
        x = axes_starts[2][x_idx]
        slices = (slice(z, z + TARGET_SHAPE[0]), slice(y, y + TARGET_SHAPE[1]), slice(x, x + TARGET_SHAPE[2]))

        # Extract and save patches for each modality
        for key in ["total", "iodine", "calcium"]:
            patch = volumes[key][slices]
            np.save(sample_dir / f"img_{key}.npy", patch.astype(np.float32))

        # Save mask
        mask_patch = volumes["mask"][slices]
        np.save(sample_dir / "mask.npy", mask_patch.astype(np.uint8))

        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    next_index = start_index + total
    return next_index


# =============================================================================
# Main pipeline
# =============================================================================
def build_dataset(
    input_root: str | Path,
    output_root: str | Path,
    *,
    data_type: str = "fullvessel",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    workers: int = 16,
    show_progress: bool = True,
    exclude_cases: list[str] = None,
) -> None:
    """
    Build multimodal vessel segmentation dataset.

    Args:
        input_root: Root directory containing case folders
        output_root: Output directory for train/val/test folders
        data_type: 'intracranial' (No-Ca) or 'fullvessel' (with-Ca)
        train_ratio: Training set ratio (default: 0.7)
        val_ratio: Validation set ratio (default: 0.15)
        seed: Random seed for splitting (default: 42)
        workers: Thread workers for file operations
        show_progress: Show progress bar
        exclude_cases: List of case names to exclude (for inference/test)
    """
    input_root = Path(input_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()

    if not input_root.exists():
        raise FileNotFoundError(f"input_root not found: {input_root}")

    # Validate data_type
    if data_type not in ["intracranial", "fullvessel"]:
        raise ValueError(f"data_type must be 'intracranial' or 'fullvessel', got: {data_type}")

    subdir = "No-Ca" if data_type == "intracranial" else "with-Ca"

    # Create output directories
    output_root.mkdir(parents=True, exist_ok=True)
    train_dir = output_root / "train"
    val_dir = output_root / "val"
    test_dir = output_root / "test"

    for d in (train_dir, val_dir, test_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Pool directory for intermediate storage
    pool_dir = output_root / "__pool__"
    if pool_dir.exists():
        _safe_rmtree(pool_dir)
    pool_dir.mkdir(parents=True, exist_ok=True)

    # ========================================================================
    # Step 1: Find cases
    # ========================================================================
    cases = []
    excluded = []
    for case_path in sorted(input_root.iterdir()):
        if not case_path.is_dir() or case_path.name.startswith("."):
            continue
        subfolder = case_path / subdir
        if subfolder.exists():
            # Check if case should be excluded
            if exclude_cases and case_path.name in exclude_cases:
                excluded.append(case_path.name)
                continue
            cases.append((subfolder, case_path.name))

    if not cases:
        raise RuntimeError(f"No {subdir} folders found under: {input_root}")

    print(f"Found {len(cases)} case(s) with {subdir} in {input_root}")
    if excluded:
        print(f"Excluded {len(excluded)} case(s) for inference: {', '.join(excluded)}")

    # ========================================================================
    # Step 2: Preprocess - generate patches to pool
    # ========================================================================
    print(f"\n=== Step 1: Preprocessing ({data_type}) ===")
    sample_index = 0

    process_func = process_single_modal_case if data_type == "intracranial" else process_multimodal_case

    for case_path, case_name in cases:
        sample_index = process_func(
            case_path,
            pool_dir,
            case_prefix=case_name,
            start_index=sample_index,
            show_progress=show_progress,
        )

    # Collect all patches from pool
    all_samples = sorted(
        [p for p in pool_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    )

    if not all_samples:
        raise RuntimeError(f"No patches generated in pool: {pool_dir}")

    print(f"\nTotal patches generated: {len(all_samples)}")

    # ========================================================================
    # Step 3: Global split into train/val/test
    # ========================================================================
    print("\n=== Step 2: Global split (train/val/test) ===")
    train_items, val_items, test_items = _split(all_samples, train_ratio, val_ratio, seed)

    # Move samples to final destinations
    move_tasks = []
    move_tasks += [(p, train_dir / p.name) for p in train_items]
    move_tasks += [(p, val_dir / p.name) for p in val_items]
    move_tasks += [(p, test_dir / p.name) for p in test_items]

    pb = _pbar(len(move_tasks), "split") if show_progress else None
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_move_or_copy, src, dst, copy=False) for (src, dst) in move_tasks]
        for _ in as_completed(futs):
            if pb is not None:
                pb.update(1)
    if pb is not None:
        pb.close()

    # Cleanup pool directory
    try:
        if pool_dir.exists() and not any(pool_dir.iterdir()):
            pool_dir.rmdir()
    except Exception:
        pass

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 60)
    print(f"Dataset built successfully!")
    print(f"  Data type: {data_type}")
    print(f"  Total:   {len(all_samples)}")
    print(f"  Train:   {len(train_items)} -> {train_dir}")
    print(f"  Val:     {len(val_items)} -> {val_dir}")
    print(f"  Test:    {len(test_items)} -> {test_dir}")
    print(f"  Output:  {output_root}")
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser(
        description="Build multimodal vessel segmentation dataset: "
                    "preprocess nii.gz to 128^3 npy patches and split into train/val/test"
    )
    ap.add_argument(
        "--input_root",
        required=False,
        default="/cpfs01/projects-HDD/cfff-532629c3b26a_HDD/hsy_23211140002/FT-vesselfm/AAA-dataset-seg",
        help="Input directory containing case folders",
    )
    ap.add_argument(
        "--output_root",
        required=False,
        default="./data_output",
        help="Output directory for train/val/test folders",
    )
    ap.add_argument(
        "--data_type",
        type=str,
        choices=["intracranial", "fullvessel"],
        default="fullvessel",
        help="Data type: 'intracranial' (No-Ca, single modal) or 'fullvessel' (with-Ca, multimodal)",
    )
    ap.add_argument(
        "--exclude_cases",
        type=str,
        nargs="+",
        default=None,
        help="Case names to exclude from dataset (for inference/test), e.g., --exclude_cases pt-4d",
    )
    ap.add_argument("--train_ratio", type=float, default=0.7, help="Training set ratio (default: 0.7)")
    ap.add_argument("--val_ratio", type=float, default=0.15, help="Validation set ratio (default: 0.15)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for splitting (default: 42)")
    ap.add_argument(
        "--workers",
        type=int,
        default=min(32, (os.cpu_count() or 8) + 4),
        help="Thread workers for file operations",
    )
    ap.add_argument("--no_progress", action="store_true", help="Disable progress bar")

    args = ap.parse_args()

    build_dataset(
        args.input_root,
        args.output_root,
        data_type=args.data_type,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        workers=args.workers,
        show_progress=(not args.no_progress),
        exclude_cases=args.exclude_cases,
    )


if __name__ == "__main__":
    main()
