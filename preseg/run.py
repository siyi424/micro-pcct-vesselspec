#!/usr/bin/env python3
"""
2.5D CT 分割模型 - 主入口脚本
支持训练、推理、验证三种模式
"""

import os
import sys
import argparse
import yaml

from utils.helpers import log_system_info


def main():
    parser = argparse.ArgumentParser(
        description="2.5D CT Dual-Branch Segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练模式
  python run.py train --config configs/config.yaml

  # 推理模式
  python run.py inference --config configs/config.yaml --checkpoint outputs/checkpoints/best_model.pth --total_dir data/test/Total --calcium_dir data/test/Calcium --output_dir outputs/predictions
 # 验证模式
  python run.py validate --config configs/config.yaml --checkpoint outputs/checkpoints/best_model.pth
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # ============ 训练命令 ============
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--config', type=str, default='configs/config.yaml', help='配置文件路径')
    train_parser.add_argument('--resume', type=str, default='', help='恢复训练的 checkpoint 路径')
    
    # ============ 推理命令 ============
    infer_parser = subparsers.add_parser('inference', help='推理/预测')
    infer_parser.add_argument('--config', type=str, default='configs/config.yaml', help='配置文件路径')
    infer_parser.add_argument('--checkpoint', type=str, required=True, help='模型 checkpoint 路径')
    infer_parser.add_argument('--total_dir', type=str, required=True, help='Total 图像目录')
    infer_parser.add_argument('--calcium_dir', type=str, required=True, help='Calcium 图像目录')
    infer_parser.add_argument('--output_dir', type=str, default='outputs/predictions', help='输出目录')
    infer_parser.add_argument('--save_prob', action='store_true', help='保存概率图')
    infer_parser.add_argument('--device', type=str, default='cuda', help='计算设备')
    
    # ============ 验证命令 ============
    val_parser = subparsers.add_parser('validate', help='验证模型')
    val_parser.add_argument('--config', type=str, default='configs/config.yaml', help='配置文件路径')
    val_parser.add_argument('--checkpoint', type=str, required=True, help='模型 checkpoint 路径')
    val_parser.add_argument('--device', type=str, default='cuda', help='计算设备')
    
    # ============ 测试命令 ============
    test_parser = subparsers.add_parser('test', help='运行模块测试')
    test_parser.add_argument('module', choices=['dataset', 'model', 'loss', 'metrics', 'all'], 
                            help='要测试的模块')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # 打印系统信息
    log_system_info()
    
    # 执行对应命令
    if args.command == 'train':
        from src.train import main as train_main
        
        # 更新配置中的 resume 参数
        if args.resume:
            with open(args.config, 'r') as f:
                config = yaml.safe_load(f)
            config['checkpoint']['resume'] = args.resume
            with open(args.config, 'w') as f:
                yaml.dump(config, f)
        
        train_main(args.config)
    
    elif args.command == 'inference':
        from src.inference import inference_full_sequence, get_inference_dataset
        from src.model import create_model
        
        import torch
        
        # 加载配置
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        
        # 设置设备
        device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        # 创建模型
        print("加载模型...")
        model = create_model(config)
        model = model.to(device)
        
        # 加载权重
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state_dict = checkpoint['model_state_dict']
        
        # 处理 DataParallel 保存的权重
        if list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k[7:]: v for k, v in state_dict.items()}
        
        model.load_state_dict(state_dict)
        print(f"加载 checkpoint: {args.checkpoint} (Epoch {checkpoint.get('epoch', 'N/A')})")
        
        # 创建数据集
        print("加载数据...")
        dataset = get_inference_dataset(args.total_dir, args.calcium_dir, config)
        
        # 执行推理
        inference_full_sequence(
            model, dataset, config,
            args.output_dir, device,
            save_probability=args.save_prob
        )
    
    elif args.command == 'validate':
        from src.validate import main as validate_main
        validate_main(args.config, args.checkpoint, args.device)
    
    elif args.command == 'test':
        run_tests(args.module)


def run_tests(module: str):
    """运行模块测试"""
    import subprocess
    
    test_files = {
        'dataset': 'src/dataset.py',
        'model': 'src/model.py',
        'loss': 'src/losses.py',
        'metrics': 'src/metrics.py'
    }
    
    if module == 'all':
        for name, path in test_files.items():
            print(f"\n{'='*60}")
            print(f"测试模块: {name}")
            print(f"{'='*60}")
            subprocess.run([sys.executable, path])
    else:
        subprocess.run([sys.executable, test_files[module]])


if __name__ == '__main__':
    main()
