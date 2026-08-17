#!/usr/bin/env python3
"""
检查数据集准备进度
"""

import os
import json
import argparse
from pathlib import Path

def count_files(directory):
    """统计目录中的文件数量"""
    if not os.path.exists(directory):
        return 0
    try:
        return len([f for f in os.listdir(directory) 
                   if os.path.isfile(os.path.join(directory, f))])
    except:
        return 0

def get_progress_info(output_dir):
    """获取进度文件信息"""
    progress_file = Path(output_dir) / ".prepare_progress.json"
    if progress_file.exists():
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                progress = json.load(f)
                completed = len(progress.get("completed_files", {}))
                return completed
        except:
            pass
    return 0

def main():
    parser = argparse.ArgumentParser(description="Check PreSeg dataset preparation progress")
    parser.add_argument(
        "--data_dir",
        default="data/PreSeg-Dataset",
        help="Prepared dataset directory (default: data/PreSeg-Dataset)",
    )
    base_dir = parser.parse_args().data_dir
    
    print("="*70)
    print("📊 数据集准备进度检查")
    print("="*70)
    
    splits = ["train", "val", "test"]
    categories = {
        "Total": ("灰度全能图", ".jpg"),
        "Calcium": ("钙通道图", ".jpg"),
        "masks/Intracranial": ("颅内掩码", ".png"),
        "masks/Bone": ("颅骨掩码", ".png")
    }
    
    # 预计总数 (9个病例, 约7942张切片)
    expected_slices = 7942
    total_expected = expected_slices * 4  # 4个类别
    total_current = 0
    
    # 加载进度文件中的已完成数量
    progress_completed = get_progress_info(base_dir)
    
    for split in splits:
        print(f"\n【{split.upper()}】")
        split_exists = False
        split_total = 0
        
        for subdir, (name, ext) in categories.items():
            path = Path(base_dir) / split / subdir
            count = count_files(path)
            total_current += count
            split_total += count
            
            if count > 0:
                split_exists = True
                # 显示进度条
                expected = expected_slices if split == "train" else (2973 if split == "val" else 0)
                if expected > 0:
                    pct = min(100, count / expected * 100)
                    bar_len = 20
                    filled = int(bar_len * pct / 100)
                    bar = "█" * filled + "░" * (bar_len - filled)
                    print(f"  {name:12s}: {bar} {count:5d}/{expected:5d} ({pct:5.1f}%)")
                else:
                    print(f"  {name:12s}: {count:5d}")
        
        if not split_exists:
            print("  (暂无数据)")
        else:
            print(f"  {'合计':12s}: {split_total:5d} 个文件")
    
    print("\n" + "="*70)
    
    # 计算实际进度
    actual_pct = total_current / max(total_expected, 1) * 100
    
    # 进度条
    bar_len = 30
    filled = int(bar_len * actual_pct / 100)
    bar = "█" * filled + "░" * (bar_len - filled)
    
    print(f"\n总进度: {bar} {total_current}/{total_expected} ({actual_pct:.1f}%)")
    
    if progress_completed > 0:
        print(f"进度文件记录: {progress_completed} 个文件已处理")
    
    print("="*70)
    
    # 检查是否完成
    if actual_pct >= 99:
        print("\n✅ 数据准备基本完成！")
        print("\n下一步:")
        print("  1. 运行训练: python run.py train --config configs/config.yaml")
        print("  2. 查看数据: python utils/visualize.py --mode dataset")
    elif actual_pct > 0:
        remaining = total_expected - total_current
        print(f"\n⏳ 还需处理约 {remaining} 个文件")
        print("\n继续运行:")
        print("  python prepare_dataset.py --val_cases zehao-head2 head")
    else:
        print("\n🚀 数据尚未开始处理")
        print("\n开始运行:")
        print("  python prepare_dataset.py --val_cases zehao-head2 head")

if __name__ == "__main__":
    main()
