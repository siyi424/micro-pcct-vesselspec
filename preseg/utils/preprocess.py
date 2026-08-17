"""
数据预处理工具
用于数据格式转换、归一化、尺寸调整等
"""

import os
import argparse
from typing import Tuple, List
from tqdm import tqdm

import cv2
import numpy as np


def normalize_intensity(image: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    图像强度归一化
    
    Args:
        image: 输入图像
        method: 归一化方法 ('minmax', 'zscore', 'percentile')
    
    Returns:
        归一化后的图像
    """
    if method == 'minmax':
        img_min, img_max = image.min(), image.max()
        if img_max > img_min:
            return (image - img_min) / (img_max - img_min)
        return image
    
    elif method == 'zscore':
        mean = image.mean()
        std = image.std()
        if std > 0:
            return (image - mean) / std
        return image
    
    elif method == 'percentile':
        p2, p98 = np.percentile(image, (2, 98))
        return np.clip((image - p2) / (p98 - p2), 0, 1)
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def resize_images(
    input_dir: str,
    output_dir: str,
    target_size: Tuple[int, int] = (512, 512),
    interpolation: int = cv2.INTER_LINEAR
):
    """
    批量调整图像尺寸
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        target_size: 目标尺寸 (width, height)
        interpolation: 插值方法
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有图像文件
    extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp']
    image_files = []
    for ext in extensions:
        image_files.extend([
            f for f in os.listdir(input_dir) 
            if f.lower().endswith(ext)
        ])
    image_files = sorted(image_files)
    
    print(f"正在处理 {len(image_files)} 张图像...")
    
    for filename in tqdm(image_files):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        # 读取图像
        image = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"警告: 无法读取 {input_path}")
            continue
        
        # 调整尺寸
        resized = cv2.resize(image, target_size, interpolation=interpolation)
        
        # 保存
        cv2.imwrite(output_path, resized)
    
    print(f"处理完成，结果保存在: {output_dir}")


def check_sequence_consistency(total_dir: str, calcium_dir: str, mask_dirs: List[str] = None):
    """
    检查序列一致性
    
    Args:
        total_dir: Total 图像目录
        calcium_dir: Calcium 图像目录
        mask_dirs: 掩码目录列表（可选）
    """
    print("检查序列一致性...")
    
    def get_file_list(directory):
        files = [f for f in os.listdir(directory) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))]
        return sorted(files)
    
    total_files = get_file_list(total_dir)
    calcium_files = get_file_list(calcium_dir)
    
    print(f"  Total 序列: {len(total_files)} 张")
    print(f"  Calcium 序列: {len(calcium_files)} 张")
    
    # 检查数量
    if len(total_files) != len(calcium_files):
        print(f"  ⚠️ 警告: 序列长度不一致!")
    else:
        print(f"  ✓ 序列长度一致")
    
    # 检查文件名
    mismatches = []
    for i, (t, c) in enumerate(zip(total_files, calcium_files)):
        # 提取数字部分进行比较
        t_num = ''.join(filter(str.isdigit, t))
        c_num = ''.join(filter(str.isdigit, c))
        if t_num != c_num:
            mismatches.append((i, t, c))
    
    if mismatches:
        print(f"  ⚠️ 警告: 发现 {len(mismatches)} 个文件名不匹配:")
        for idx, t, c in mismatches[:5]:  # 只显示前5个
            print(f"    索引 {idx}: {t} vs {c}")
    else:
        print(f"  ✓ 文件名匹配")
    
    # 检查掩码
    if mask_dirs:
        for mask_dir in mask_dirs:
            if os.path.exists(mask_dir):
                mask_files = get_file_list(mask_dir)
                print(f"  掩码目录 {os.path.basename(mask_dir)}: {len(mask_files)} 张")
                if len(mask_files) != len(total_files):
                    print(f"    ⚠️ 警告: 掩码数量与图像数量不匹配!")


def extract_slice_range(
    input_dir: str,
    output_dir: str,
    start_idx: int,
    end_idx: int
):
    """
    提取指定范围的切片
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        start_idx: 起始索引（包含）
        end_idx: 结束索引（不包含）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取并排序文件
    files = sorted([f for f in os.listdir(input_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))])
    
    selected_files = files[start_idx:end_idx]
    
    print(f"提取切片 {start_idx} 到 {end_idx}，共 {len(selected_files)} 张")
    
    for filename in tqdm(selected_files):
        src = os.path.join(input_dir, filename)
        dst = os.path.join(output_dir, filename)
        
        image = cv2.imread(src, cv2.IMREAD_UNCHANGED)
        cv2.imwrite(dst, image)
    
    print(f"完成，结果保存在: {output_dir}")


def create_pseudo_masks(input_dir: str, output_dir: str, threshold: int = 128):
    """
    基于阈值创建伪掩码（用于快速测试）
    
    Args:
        input_dir: 输入图像目录
        output_dir: 输出掩码目录
        threshold: 二值化阈值
    """
    os.makedirs(output_dir, exist_ok=True)
    
    files = sorted([f for f in os.listdir(input_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"创建伪掩码，共 {len(files)} 张...")
    
    for filename in tqdm(files):
        img_path = os.path.join(input_dir, filename)
        mask_path = os.path.join(output_dir, 
                                os.path.splitext(filename)[0] + '.png')
        
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        _, mask = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
        
        cv2.imwrite(mask_path, mask)
    
    print(f"完成，掩码保存在: {output_dir}")


def compute_dataset_statistics(image_dir: str):
    """
    计算数据集统计信息
    
    Args:
        image_dir: 图像目录
    """
    files = [f for f in os.listdir(image_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))]
    
    print(f"计算 {len(files)} 张图像的统计信息...")
    
    means = []
    stds = []
    min_vals = []
    max_vals = []
    
    for filename in tqdm(files):
        img_path = os.path.join(image_dir, filename)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if image is not None:
            image = image.astype(np.float32) / 255.0
            means.append(image.mean())
            stds.append(image.std())
            min_vals.append(image.min())
            max_vals.append(image.max())
    
    print("\n统计结果:")
    print(f"  Mean: {np.mean(means):.4f} ± {np.std(means):.4f}")
    print(f"  Std:  {np.mean(stds):.4f} ± {np.std(stds):.4f}")
    print(f"  Min:  {np.min(min_vals):.4f}")
    print(f"  Max:  {np.max(max_vals):.4f}")


def main():
    parser = argparse.ArgumentParser(description='数据预处理工具')
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # resize 命令
    resize_parser = subparsers.add_parser('resize', help='调整图像尺寸')
    resize_parser.add_argument('--input', type=str, required=True, help='输入目录')
    resize_parser.add_argument('--output', type=str, required=True, help='输出目录')
    resize_parser.add_argument('--width', type=int, default=512, help='目标宽度')
    resize_parser.add_argument('--height', type=int, default=512, help='目标高度')
    
    # check 命令
    check_parser = subparsers.add_parser('check', help='检查序列一致性')
    check_parser.add_argument('--total_dir', type=str, required=True)
    check_parser.add_argument('--calcium_dir', type=str, required=True)
    check_parser.add_argument('--mask_dirs', type=str, nargs='+', default=None)
    
    # extract 命令
    extract_parser = subparsers.add_parser('extract', help='提取切片范围')
    extract_parser.add_argument('--input', type=str, required=True)
    extract_parser.add_argument('--output', type=str, required=True)
    extract_parser.add_argument('--start', type=int, required=True)
    extract_parser.add_argument('--end', type=int, required=True)
    
    # pseudo_mask 命令
    pseudo_parser = subparsers.add_parser('pseudo_mask', help='创建伪掩码')
    pseudo_parser.add_argument('--input', type=str, required=True)
    pseudo_parser.add_argument('--output', type=str, required=True)
    pseudo_parser.add_argument('--threshold', type=int, default=128)
    
    # stats 命令
    stats_parser = subparsers.add_parser('stats', help='计算数据集统计信息')
    stats_parser.add_argument('--input', type=str, required=True)
    
    args = parser.parse_args()
    
    if args.command == 'resize':
        resize_images(args.input, args.output, (args.width, args.height))
    
    elif args.command == 'check':
        check_sequence_consistency(args.total_dir, args.calcium_dir, args.mask_dirs)
    
    elif args.command == 'extract':
        extract_slice_range(args.input, args.output, args.start, args.end)
    
    elif args.command == 'pseudo_mask':
        create_pseudo_masks(args.input, args.output, args.threshold)
    
    elif args.command == 'stats':
        compute_dataset_statistics(args.input)
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
