"""
build_dataset_v2.py — 重建 micro-PCCT 血管分割 patch 数据集（animal 级划分，修复泄漏）

与旧 build_dataset.py 的差异：
1. 划分单位为**动物**而非 patch——同一动物的全部 patch 只出现在一个 split（修复旧版
   patch 级随机划分 + stride 64 重叠导致的跨 split 泄漏）。
2. 训练池默认仅 6 只开发动物（mouse_01–06）；PT 鼠（pt-14d/21d）、评估鼠（mouse_07、
   mouse_10）、应用鼠（zehao4）一律不进 patch 池。
3. 输出为「pool + symlink 视图」：patch 只写一次，main split 与 6 折 LOAO 视图都是
   符号链接，零额外存储。
4. 生成 manifest.json：动物名册、split 分配、patch 计数、LOAO 折定义——论文方法学
   与公开数据的权威记录。

数据说明（用户确认）：
- 源数据为未归一化的原始 HU 值（int16 NIfTI）；归一化由训练管线在线完成
  （vesselFM: per-patch ScaleIntensity；nnU-Net: per-case z-score）。
- patch 用 with_Ca（全脑 ROI）版本：total_with_Ca / I_with_Ca / HAP_with_Ca + mask。
- 10.5 μm 动物（mouse_01、mouse_04）不重采样，与原协议保持一致（原数据集同样混合）。

用法：
    python scripts/build_dataset_v2.py \
        --src /data/home/siyihuang/Seg-vessel/Dataset/5-Vessel-microPCCT-all-siyi \
        --out /data/home/siyihuang/Seg-vessel/Dataset/patches-v2/fullvessel

输出布局：
    <out>/pool/mouse_01/mouse_01_0000/{img_total,img_iodine,img_calcium,mask}.npy
    <out>/views/main/{train,val}/<symlink 到 pool patch 目录>
    <out>/views/loao/fold{k}/{train,val}/<symlink>   # k=1..6，held-out 动物见 manifest
    <out>/manifest.json
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

TARGET_SHAPE = (128, 128, 128)
PATCH_STRIDE = 64

# 训练池（开发队列）。mouse_07/08/09/10 与 zehao4 一律排除。
DEFAULT_ANIMALS = ["mouse_01", "mouse_02", "mouse_03", "mouse_04", "mouse_05", "mouse_06"]

# 主 split：5 训 1 验（val 选 23 μm 动物，与整鼠评估鼠分辨率一致）
DEFAULT_VAL_ANIMAL = "mouse_06"

CHANNEL_FILES = {
    "total": "total_with_Ca_clip.nii.gz",
    "iodine": "I_with_Ca_clip.nii.gz",
    "calcium": "HAP_with_Ca_clip.nii.gz",
}
MASK_FILE = "result_auto_modify.nii.gz"


def get_axes_starts(shape, target_shape, stride):
    axes_starts = []
    for dim, tgt in zip(shape, target_shape):
        starts = list(range(0, max(dim - tgt, 0) + 1, stride))
        last = dim - tgt
        if last not in starts:
            starts.append(last)
        axes_starts.append(sorted(set(starts)))
    return axes_starts


def extract_animal(src: Path, animal: str, pool_dir: Path, workers: int = 8) -> int:
    """对一只动物做滑窗 patch 提取，写入 pool/<animal>/。返回 patch 数。"""
    img_dir = src / "imagesTr" / animal
    lbl_dir = src / "labelsTr" / animal
    out_dir = pool_dir / animal

    # 断点续跑：已完成则跳过
    marker = out_dir / ".done"
    if marker.exists():
        n = len([p for p in out_dir.iterdir() if p.is_dir()])
        print(f"[skip] {animal}: 已存在 {n} patches")
        return n

    paths = {k: img_dir / f for k, f in CHANNEL_FILES.items()}
    mask_path = lbl_dir / MASK_FILE
    for k, p in list(paths.items()) + [("mask", mask_path)]:
        if not p.exists():
            raise FileNotFoundError(f"{animal} 缺文件: {p}")

    # np.asanyarray(dataobj) 保持 int16，避免 get_fdata() 的 float64 内存翻倍
    vols = {k: np.asanyarray(nib.load(str(p)).dataobj) for k, p in paths.items()}
    mask = np.asanyarray(nib.load(str(mask_path)).dataobj)

    shape = vols["total"].shape
    for k, v in vols.items():
        assert v.shape == shape, f"{animal} 通道形状不一致: {k} {v.shape} vs total {shape}"
    assert mask.shape == shape, f"{animal} mask 形状不一致: {mask.shape} vs {shape}"

    axes_starts = get_axes_starts(shape, TARGET_SHAPE, PATCH_STRIDE)
    nz, ny, nx = (len(a) for a in axes_starts)
    total = nz * ny * nx

    out_dir.mkdir(parents=True, exist_ok=True)

    def write_patch(rel_idx):
        z_idx = rel_idx // (ny * nx)
        y_idx = (rel_idx // nx) % ny
        x_idx = rel_idx % nx
        z, y, x = axes_starts[0][z_idx], axes_starts[1][y_idx], axes_starts[2][x_idx]
        sl = (slice(z, z + TARGET_SHAPE[0]), slice(y, y + TARGET_SHAPE[1]), slice(x, x + TARGET_SHAPE[2]))
        d = out_dir / f"{animal}_{rel_idx:04d}"
        d.mkdir(exist_ok=True)
        for k in ("total", "iodine", "calcium"):
            np.save(d / f"img_{k}.npy", vols[k][sl].astype(np.float32))
        np.save(d / "mask.npy", (mask[sl] > 0).astype(np.uint8))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(write_patch, range(total)))
    marker.write_text(f"{total} patches, {time.time()-t0:.0f}s\n")
    print(f"[done] {animal}: {total} patches, {time.time()-t0:.0f}s")
    return total


def link_patches(pool_dir: Path, animals, dst_dir: Path):
    """把指定动物的 pool patch 目录 symlink 到视图目录。"""
    if dst_dir.exists():
        for old in dst_dir.iterdir():
            old.unlink()
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for a in animals:
        for p in sorted((pool_dir / a).iterdir()):
            if p.is_dir():
                link = dst_dir / p.name
                if not link.exists():
                    link.symlink_to(p)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="NIfTI 数据集根（含 imagesTr/labelsTr）")
    ap.add_argument("--out", required=True, help="输出根目录")
    ap.add_argument("--animals", nargs="+", default=DEFAULT_ANIMALS, help="训练池动物（默认 mouse_01–06）")
    ap.add_argument("--val-animal", default=DEFAULT_VAL_ANIMAL, help="主 split 的验证动物")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    animals = list(args.animals)
    assert args.val_animal in animals, f"{args.val_animal} 不在训练池 {animals}"

    pool_dir = out / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)

    # 1) 逐动物提取 patch
    counts = {}
    for a in animals:
        counts[a] = extract_animal(src, a, pool_dir, args.workers)

    # 2) 主 split 视图（train = 池内其余动物，val = 指定一只）
    train_animals = [a for a in animals if a != args.val_animal]
    n_tr = link_patches(pool_dir, train_animals, out / "views" / "main" / "train")
    n_va = link_patches(pool_dir, [args.val_animal], out / "views" / "main" / "val")
    print(f"[main split] train={n_tr} patches ({train_animals}), val={n_va} patches ({args.val_animal})")

    # 3) LOAO 六折视图：fold k 留出 animals[k]，val 用下一只，train 用其余
    folds = {}
    for k, held in enumerate(animals):
        val_a = animals[(k + 1) % len(animals)]
        tr = [a for a in animals if a not in (held, val_a)]
        fdir = out / "views" / "loao" / f"fold{k+1}"
        link_patches(pool_dir, tr, fdir / "train")
        link_patches(pool_dir, [val_a], fdir / "val")
        folds[f"fold{k+1}"] = {"held_out": held, "val": val_a, "train": tr}
        print(f"[loao fold{k+1}] held_out={held}, val={val_a}, train={tr}")

    # 4) manifest
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "src": str(src),
        "patch_shape": list(TARGET_SHAPE),
        "stride": PATCH_STRIDE,
        "channels": {"total": CHANNEL_FILES["total"], "iodine": CHANNEL_FILES["iodine"], "calcium": CHANNEL_FILES["calcium"]},
        "mask": MASK_FILE,
        "intensity": "raw HU (unnormalized); normalization is done online by each training pipeline",
        "resampling": "none (mouse_01/mouse_04 remain 10.5 um, others 23 um) — same as original protocol",
        "animals": animals,
        "patch_counts": counts,
        "main_split": {"train": train_animals, "val": [args.val_animal]},
        "external_holdout_whole_mouse": ["mouse_07", "mouse_10"],
        "excluded_from_pool": {
            "mouse_07": "evaluation mouse (healthy)",
            "mouse_08/mouse_09": "PT application mouse timepoints (14d/21d)",
            "mouse_10": "evaluation mouse (Ba24)",
            "zehao4-*": "GL261 application mouse timepoints",
        },
        "loao_folds": folds,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nmanifest -> {out / 'manifest.json'}")
    print(f"总计 {sum(counts.values())} patches，pool 位于 {pool_dir}")


if __name__ == "__main__":
    main()
