#!/usr/bin/env python3
"""
数据集准备脚本 (优化版)
支持断点续传、详细进度条、快速跳过已处理文件

用法:
    python prepare_dataset.py --input_dir data/raw \
                              --output_dir data/PreSeg-Dataset \
                              --val_cases zehao-head2 head
"""

import os
import sys
import argparse
import shutil
import json
from pathlib import Path
from typing import List, Tuple, Dict, Set
from collections import defaultdict
from tqdm import tqdm
import hashlib


def get_file_hash(filepath: Path) -> str:
    """计算文件哈希值（用于快速比较）"""
    stat = filepath.stat()
    return f"{stat.st_size}_{stat.st_mtime}"


def load_progress(output_dir: str) -> Dict:
    """加载之前的进度"""
    progress_file = Path(output_dir) / ".prepare_progress.json"
    if progress_file.exists():
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {"completed_files": {}, "cases": {}}


def save_progress(output_dir: str, progress: Dict):
    """保存进度"""
    progress_file = Path(output_dir) / ".prepare_progress.json"
    try:
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress, f, indent=2)
    except Exception as e:
        print(f"  警告: 无法保存进度文件: {e}")


def get_all_cases(input_dir: str) -> List[str]:
    """获取所有包含 PreSeg 目录的病例名称"""
    cases = []
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"错误: 输入目录不存在: {input_dir}")
        sys.exit(1)
    
    for item in input_path.iterdir():
        if item.is_dir():
            preseg_dir = item / "PreSeg"
            if preseg_dir.exists() and preseg_dir.is_dir():
                required_dirs = ["inp_total", "inp_Ca", "masks_in", "masks_all"]
                if all((preseg_dir / d).exists() for d in required_dirs):
                    cases.append(item.name)
    
    return sorted(cases)


def get_slice_count(case_dir: Path) -> Dict[str, int]:
    """获取病例各目录的切片数量"""
    preseg_dir = case_dir / "PreSeg"
    
    counts = {}
    for subdir in ["inp_total", "inp_Ca", "masks_in", "masks_all"]:
        dir_path = preseg_dir / subdir
        if dir_path.exists():
            files = list(dir_path.glob("*.jpg")) + list(dir_path.glob("*.png"))
            counts[subdir] = len(files)
        else:
            counts[subdir] = 0
    
    return counts


def scan_files_to_process(
    case_name: str,
    input_dir: str,
    output_dir: str,
    split: str,
    progress: Dict
) -> List[Tuple[Path, Path, str]]:
    """
    扫描需要处理的文件列表
    
    Returns:
        列表项: (源文件路径, 目标文件路径, 文件标识)
    """
    preseg_dir = Path(input_dir) / case_name / "PreSeg"
    output_path = Path(output_dir) / split
    
    dir_mapping = {
        "inp_total": "Total",
        "inp_Ca": "Calcium",
        "masks_in": "masks/Intracranial",
        "masks_all": "masks/Bone"
    }
    
    files_to_process = []
    completed = progress.get("completed_files", {})
    
    for src_subdir, dst_subdir in dir_mapping.items():
        src_dir = preseg_dir / src_subdir
        if not src_dir.exists():
            continue
        
        dst_dir = output_path / dst_subdir
        dst_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取所有源文件
        src_files = sorted(src_dir.glob("*.jpg")) + sorted(src_dir.glob("*.png"))
        
        for src_file in src_files:
            # 生成目标文件名（添加病例前缀）
            dst_filename = f"{case_name}_{src_file.name}"
            dst_file = dst_dir / dst_filename
            
            # 文件唯一标识
            file_id = f"{split}/{dst_subdir}/{dst_filename}"
            
            # 检查是否已完成
            if file_id in completed:
                # 验证文件是否存在且大小匹配
                if dst_file.exists():
                    src_size = src_file.stat().st_size
                    dst_size = dst_file.stat().st_size
                    if src_size == dst_size:
                        continue  # 已处理且有效，跳过
            
            files_to_process.append((src_file, dst_file, file_id))
    
    return files_to_process


def copy_files_with_progress(
    files_to_process: List[Tuple[Path, Path, str]],
    progress: Dict,
    output_dir: str,
    desc: str = "复制文件"
) -> Tuple[int, int, int]:
    """
    复制文件并显示进度
    
    Returns:
        (成功数, 失败数, 跳过数)
    """
    success_count = 0
    fail_count = 0
    skip_count = 0
    completed = progress.get("completed_files", {})
    
    if not files_to_process:
        return success_count, fail_count, skip_count
    
    with tqdm(files_to_process, desc=desc, unit="file", ncols=100) as pbar:
        for src_file, dst_file, file_id in pbar:
            try:
                # 再次检查目标文件（可能在扫描后有变化）
                if dst_file.exists():
                    src_size = src_file.stat().st_size
                    dst_size = dst_file.stat().st_size
                    if src_size == dst_size:
                        skip_count += 1
                        completed[file_id] = True
                        pbar.set_postfix({"状态": "跳过", "成功": success_count, "失败": fail_count})
                        continue
                
                # 复制文件
                shutil.copy2(src_file, dst_file)
                
                # 验证复制结果
                if dst_file.exists() and dst_file.stat().st_size == src_file.stat().st_size:
                    success_count += 1
                    completed[file_id] = True
                    pbar.set_postfix({"状态": "成功", "成功": success_count, "失败": fail_count})
                else:
                    fail_count += 1
                    pbar.set_postfix({"状态": "失败", "成功": success_count, "失败": fail_count})
                
                # 每 100 个文件保存一次进度
                if (success_count + fail_count + skip_count) % 100 == 0:
                    save_progress(output_dir, progress)
                    
            except Exception as e:
                fail_count += 1
                pbar.set_postfix({"状态": f"错误", "成功": success_count, "失败": fail_count})
                # 不中断，继续处理其他文件
    
    # 最终保存进度
    save_progress(output_dir, progress)
    
    return success_count, fail_count, skip_count


def prepare_dataset(
    input_dir: str,
    output_dir: str,
    val_cases: List[str] = None,
    test_cases: List[str] = None,
    val_ratio: float = 0.0,
    test_ratio: float = 0.0,
    random_seed: int = 42,
    resume: bool = True
) -> Dict:
    """准备数据集"""
    
    print("="*70)
    print("数据集准备工具 (优化版)")
    print("="*70)
    
    # 1. 加载之前的进度
    progress = load_progress(output_dir) if resume else {"completed_files": {}, "cases": {}}
    completed_count = len(progress.get("completed_files", {}))
    
    if completed_count > 0:
        print(f"\n📋 发现之前的进度: {completed_count} 个文件已处理")
        print("   将自动跳过已完成的文件...")
    
    # 2. 扫描所有病例
    print(f"\n[1/4] 扫描输入目录: {input_dir}")
    all_cases = get_all_cases(input_dir)
    
    if not all_cases:
        print("错误: 未找到有效的病例数据！")
        sys.exit(1)
    
    print(f"  找到 {len(all_cases)} 个病例:")
    total_slices = 0
    case_info = {}
    
    for case in all_cases:
        case_dir = Path(input_dir) / case
        counts = get_slice_count(case_dir)
        count = counts.get("inp_total", 0)
        total_slices += count
        case_info[case] = count
        print(f"    - {case:20s}: {count:4d} 张切片")
    
    print(f"\n  总计: {total_slices} 张切片 × 4 文件夹 = {total_slices * 4} 个文件")
    
    # 3. 划分训练/验证/测试集
    print(f"\n[2/4] 划分数据集")
    import random
    random.seed(random_seed)
    
    if val_cases:
        val_cases = [c for c in val_cases if c in all_cases]
        train_cases = [c for c in all_cases if c not in val_cases and c not in (test_cases or [])]
    else:
        n_val = max(1, int(len(all_cases) * val_ratio))
        val_cases = random.sample(all_cases, n_val)
        train_cases = [c for c in all_cases if c not in val_cases]
    
    if test_cases:
        test_cases = [c for c in test_cases if c in all_cases]
        train_cases = [c for c in train_cases if c not in test_cases]
    else:
        n_test = max(0, int(len(all_cases) * test_ratio))
        if n_test > 0:
            test_cases = random.sample(train_cases, n_test)
            train_cases = [c for c in train_cases if c not in test_cases]
        else:
            test_cases = []
    
    # 显示划分结果
    splits = {
        "train": train_cases,
        "val": val_cases,
        "test": test_cases
    }
    
    for split_name, cases in splits.items():
        if cases:
            slice_count = sum(case_info.get(c, 0) for c in cases)
            print(f"\n  {split_name.upper()} ({len(cases)} 个病例, {slice_count} 张切片):")
            for c in cases:
                print(f"    - {c}")
    
    # 4. 扫描所有需要处理的文件
    print(f"\n[3/4] 扫描需要处理的文件...")
    
    all_files_to_process = {}
    total_to_process = 0
    
    for split_name, cases in splits.items():
        if not cases:
            continue
        
        files_for_split = []
        for case in cases:
            files = scan_files_to_process(case, input_dir, output_dir, split_name, progress)
            files_for_split.extend(files)
        
        all_files_to_process[split_name] = files_for_split
        total_to_process += len(files_for_split)
    
    already_done = (total_slices * 4) - total_to_process
    print(f"  已完成: {already_done} 个文件")
    print(f"  待处理: {total_to_process} 个文件")
    
    if total_to_process == 0:
        print("\n✅ 所有文件已处理完成！")
        return {"status": "completed", "already_done": already_done}
    
    # 5. 创建输出目录并复制数据
    print(f"\n[4/4] 开始复制数据...")
    print("="*70)
    
    stats = {
        "train": {"copied": 0, "failed": 0, "skipped": 0, "total": 0},
        "val": {"copied": 0, "failed": 0, "skipped": 0, "total": 0},
        "test": {"copied": 0, "failed": 0, "skipped": 0, "total": 0}
    }
    
    for split_name in ["train", "val", "test"]:
        files = all_files_to_process.get(split_name, [])
        if not files:
            continue
        
        print(f"\n处理 {split_name.upper()} 集 ({len(files)} 个文件)...")
        
        copied, failed, skipped = copy_files_with_progress(
            files, progress, output_dir,
            desc=f"{split_name:5s}"
        )
        
        stats[split_name]["copied"] = copied
        stats[split_name]["failed"] = failed
        stats[split_name]["skipped"] = skipped
        stats[split_name]["total"] = copied + failed + skipped
    
    # 6. 生成统计报告
    print("\n" + "="*70)
    print("📊 统计报告")
    print("="*70)
    
    total_copied = 0
    total_failed = 0
    total_skipped = 0
    
    for split in ["train", "val", "test"]:
        if stats[split]["total"] > 0:
            print(f"\n{split.upper()}:")
            print(f"  ✅ 成功复制: {stats[split]['copied']:5d} 文件")
            print(f"  ⏭️  跳过(已存在): {stats[split]['skipped']:5d} 文件")
            print(f"  ❌ 失败: {stats[split]['failed']:5d} 文件")
            print(f"  📁 总计: {stats[split]['total']:5d} 文件")
            
            total_copied += stats[split]['copied']
            total_failed += stats[split]['failed']
            total_skipped += stats[split]['skipped']
    
    print(f"\n{'='*70}")
    print(f"总计: {total_copied} 成功, {total_skipped} 跳过, {total_failed} 失败")
    print(f"{'='*70}")
    
    # 清理进度文件（如果全部完成）
    if total_to_process == total_copied + total_skipped:
        progress_file = Path(output_dir) / ".prepare_progress.json"
        if progress_file.exists():
            progress_file.unlink()
            print("\n🗑️  已清理临时进度文件")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="准备 2.5D CT 分割数据集 (优化版)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基础用法 - 所有数据作为训练集
  python prepare_dataset.py -i "D:\\光子项目-黄思怡数据\\AAA-dataset-seg" \\
                            -o "D:\\光子项目-黄思怡数据\\PreSeg-Dataset"

  # 指定验证集病例 (推荐)
  python prepare_dataset.py -i "D:\\光子项目-黄思怡数据\\AAA-dataset-seg" \\
                            -o "D:\\光子项目-黄思怡数据\\PreSeg-Dataset" \\
                            --val_cases zehao-head2 head

  # 按比例划分验证集
  python prepare_dataset.py -i "D:\\光子项目-黄思怡数据\\AAA-dataset-seg" \\
                            -o "D:\\光子项目-黄思怡数据\\PreSeg-Dataset" \\
                            --val_ratio 0.2

  # 重新开始（不恢复之前的进度）
  python prepare_dataset.py ... --no-resume
        """
    )
    
    parser.add_argument(
        "-i", "--input_dir",
        type=str,
        default="data/raw",
        help="输入目录 (AAA-dataset-seg)"
    )
    parser.add_argument(
        "-o", "--output_dir",
        type=str,
        default="data/PreSeg-Dataset",
        help="输出目录"
    )
    parser.add_argument(
        "--val_cases",
        nargs="+",
        default=None,
        help="指定验证集病例名称列表（空格分隔）"
    )
    parser.add_argument(
        "--test_cases",
        nargs="+",
        default=None,
        help="指定测试集病例名称列表（空格分隔）"
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.0,
        help="验证集比例 (0-1)，如果未指定 val_cases 则使用"
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.0,
        help="测试集比例 (0-1)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="不恢复之前的进度，重新开始"
    )
    
    args = parser.parse_args()
    
    # 执行数据准备
    stats = prepare_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        val_cases=args.val_cases,
        test_cases=args.test_cases,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
        resume=not args.no_resume
    )
    
    print("\n" + "="*70)
    print("✓ 数据准备完成！")
    print("="*70)
    
    # 显示配置建议
    print("\n💡 配置文件建议 (configs/config.yaml):")
    print("-"*70)
    print(f"data:")
    print(f"  total_dir: \"{args.output_dir}/train/Total\"")
    print(f"  calcium_dir: \"{args.output_dir}/train/Calcium\"")
    print(f"  mask_intracranial_dir: \"{args.output_dir}/train/masks/Intracranial\"")
    print(f"  mask_bone_dir: \"{args.output_dir}/train/masks/Bone\"")
    print(f"  ")
    print(f"  val_total_dir: \"{args.output_dir}/val/Total\"")
    print(f"  val_calcium_dir: \"{args.output_dir}/val/Calcium\"")
    print(f"  val_mask_intracranial_dir: \"{args.output_dir}/val/masks/Intracranial\"")
    print(f"  val_mask_bone_dir: \"{args.output_dir}/val/masks/Bone\"")
    print("-"*70)


if __name__ == "__main__":
    main()
