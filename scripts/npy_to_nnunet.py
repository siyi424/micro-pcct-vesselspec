"""
npy_to_nnunet.py — 把 patch 数据集（build_dataset_v2 布局）转为 nnU-Net v2 原始格式

用法：
    # 完整转换（main split 的 train 作为 nnU-Net 训练池）
    python scripts/npy_to_nnunet.py \
        --src /data/home/siyihuang/Seg-vessel/Dataset/patches-v2/fullvessel/views/main/train \
        --nifti-src /data/home/siyihuang/Seg-vessel/Dataset/5-Vessel-microPCCT-all-siyi \
        --out /data/home/siyihuang/Seg-vessel/Dataset/nnUNet_raw/Dataset901_microPCCT \
        --eval-mice mouse_07 mouse_10

    # 冒烟：只转 20 例
    python scripts/npy_to_nnunet.py --src ... --nifti-src ... --out ... --max-cases 20

输出（nnU-Net v2 约定）：
    <out>/imagesTr/<case>_0000.nii.gz   # total 通道（铁证：_0000=total，_0001=iodine）
    <out>/imagesTr/<case>_0001.nii.gz   # iodine 通道
    <out>/labelsTr/<case>.nii.gz        # mask（>0 即血管，已二值化 uint8）
    <out>/imagesTs/<mouse>_0000/0001.nii.gz  # 可选：留出鼠全脑，用于整鼠推理
    <out>/dataset.json

说明：
- 图像为未归一化原始 HU；nnU-Net 会按 CT 流程自行做 per-case z-score——这属于方法
  差异，写作时不要说成"与 vesselFM 相同预处理"。
- patch 的 affine 继承来源动物的 NIfTI header（spacing 10.5/23 μm 各自保留），
  nnU-Net 会据此做重采样规划。
- val 不混入：nnU-Net 训练池 = 本目录 imagesTr（即 vesselFM 的 train 动物），
  对比最公平。
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

CHANNEL_SETS = {
    2: {"0000": "img_total.npy", "0001": "img_iodine.npy"},
    3: {"0000": "img_total.npy", "0001": "img_iodine.npy", "0002": "img_calcium.npy"},
}
CHANNEL_NAMES = {2: {"0": "total", "1": "iodine"}, 3: {"0": "total", "1": "iodine", "2": "calcium"}}


def load_affines(nifti_src: Path, animals):
    """统一返回 identity affine（spacing 1.0）。

    刻意不用真实 affine：数据集混有 10.5/23 μm 两种分辨率，若写真实 spacing，
    nnU-Net 会按中位 spacing（10.5 μm）把 23 μm 的 patch 上采样到 ~278³，
    预处理产物爆炸（曾达 ~900 GB）。vesselFM 本身就在体素空间训练（不看 spacing），
    nnU-Net 用 identity 后同样在体素空间、无重采样——两边协议一致且公平。
    各动物内部均各向同性（用户确认），跨动物物理尺度差异与 vesselFM 协议相同。
    """
    return {a: np.eye(4) for a in animals}


def convert_patch(patch_dir: Path, imagesTr: Path, labelsTr: Path, affine, channels):
    case = patch_dir.name
    for suffix, fname in channels.items():
        arr = np.load(patch_dir / fname)
        nib.save(nib.Nifti1Image(arr, affine), imagesTr / f"{case}_{suffix}.nii.gz")
    mask = (np.load(patch_dir / "mask.npy") > 0).astype(np.uint8)
    nib.save(nib.Nifti1Image(mask, affine), labelsTr / f"{case}.nii.gz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, nargs="+", help="patch 目录（可多个，如 train 视图 + val 视图）")
    ap.add_argument("--nifti-src", required=True, help="NIfTI 数据集根（取 affine、导 imagesTs）")
    ap.add_argument("--out", required=True, help="nnU-Net Dataset 输出目录")
    ap.add_argument("--num-channels", type=int, default=2, choices=[2, 3], help="2=total+iodine, 3=+calcium(HAP)")
    ap.add_argument("--max-cases", type=int, default=None, help="只转前 N 例（冒烟用）")
    ap.add_argument("--eval-mice", nargs="+", default=None, help="导出整鼠 imagesTs（如 mouse_07 mouse_10）")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    nifti_src, out = Path(args.nifti_src), Path(args.out)
    channels = CHANNEL_SETS[args.num_channels]
    imagesTr, labelsTr = out / "imagesTr", out / "labelsTr"
    imagesTr.mkdir(parents=True, exist_ok=True)
    labelsTr.mkdir(parents=True, exist_ok=True)

    patches = []
    for s in args.src:
        patches += sorted([p for p in Path(s).iterdir() if p.is_dir()])
    if args.max_cases:
        patches = patches[: args.max_cases]
    animals = sorted({p.name.rsplit("_", 1)[0] for p in patches})
    affines = load_affines(nifti_src, animals)

    print(f"转换 {len(patches)} patches（动物: {animals}，{args.num_channels}ch）...")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for p in patches:
            a = p.name.rsplit("_", 1)[0]
            futs.append(ex.submit(convert_patch, p, imagesTr, labelsTr, affines[a], channels))
        for i, f in enumerate(futs, 1):
            f.result()
            if i % 500 == 0:
                print(f"  {i}/{len(patches)}")

    # dataset.json
    dataset_json = {
        "channel_names": CHANNEL_NAMES[args.num_channels],
        "labels": {"background": 0, "vessel": 1},
        "numTraining": len(patches),
        "file_ending": ".nii.gz",
        "name": "microPCCT",
        "description": f"micro-PCCT mouse cerebrovascular segmentation, {args.num_channels}ch, raw HU, animal-level split",
    }
    (out / "dataset.json").write_text(json.dumps(dataset_json, indent=2))

    # 可选：整鼠 imagesTs（带真实 affine）
    if args.eval_mice:
        imagesTs = out / "imagesTs"
        imagesTs.mkdir(exist_ok=True)
        chan_files = [("0000", "total_with_Ca_clip.nii.gz"), ("0001", "I_with_Ca_clip.nii.gz"), ("0002", "HAP_with_Ca_clip.nii.gz")][: args.num_channels]
        for m in args.eval_mice:
            d = nifti_src / "imagesTr" / m
            for suffix, fname in chan_files:
                arr = np.asanyarray(nib.load(str(d / fname)).dataobj)
                nib.save(nib.Nifti1Image(arr, np.eye(4)), imagesTs / f"{m}_{suffix}.nii.gz")
            print(f"imagesTs: {m} 已导出")

    print(f"\n完成 -> {out}")
    print(f"  imagesTr: {len(patches)} cases x{args.num_channels} 通道, labelsTr: {len(patches)}")


if __name__ == "__main__":
    main()
