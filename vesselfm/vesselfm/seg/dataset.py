import logging
import sys
from typing import Tuple, Optional, List
from pathlib import Path

# Add project root to path for direct script execution
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent  # vesselfm/seg/ -> vesselfm/ -> vesselFM/
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import torch
from torch.utils.data import Dataset
from monai.data import CacheDataset

from vesselfm.seg.utils.io import determine_reader_writer
from vesselfm.seg.utils.data import generate_transforms

logger = logging.getLogger(__name__)


class CachedUnionDataset(Dataset):
    """
    Cached version of UnionDataset for validation/test sets.
    Pre-loads all data into memory for fast epoch iterations.
    Supports multi-channel input (1, 2, or 3 channels).
    """
    def __init__(self, dataset_configs, mode, finetune=False, cache_rate=1.0, num_channels=1, channel_offset=0):
        self.finetune = finetune
        self.mode = mode
        self.num_channels = num_channels
        
        # Validate num_channels
        if num_channels not in [1, 2, 3]:
            raise ValueError(f"num_channels must be 1, 2, or 3, got {num_channels}")
        
        # Define channel names
        self.channel_names = ['total', 'iodine', 'calcium'][channel_offset:channel_offset + num_channels]
        logger.info(f"CachedUnionDataset using {num_channels} channel(s): {self.channel_names}")

        # Load all data into memory first
        self.data_list = []
        self.transforms = None

        for name, dataset_config in dataset_configs.items():
            data_dir = Path(dataset_config.path) / mode if finetune else Path(dataset_config.path)
            paths = sorted(list(data_dir.iterdir()))
            reader = determine_reader_writer(dataset_config.file_format)()
            self.transforms = generate_transforms(dataset_config.transforms[mode], num_channels=num_channels)

            for sample_id in paths:
                # Load mask (single channel)
                mask_path = [path for path in sample_id.iterdir() if 'mask' in path.name][0]
                mask = reader.read_images(str(mask_path))[0].astype(bool)
                
                # Load multi-channel images
                images = []
                for ch_name in self.channel_names:
                    img_filename = f'img_{ch_name}.npy'
                    img_path = sample_id / img_filename
                    
                    if not img_path.exists():
                        # Fallback: if specific channel file doesn't exist, try to find any img file
                        # This handles backward compatibility with single-channel datasets
                        img_files = [p for p in sample_id.iterdir() if 'img' in p.name and 'mask' not in p.name]
                        if len(img_files) > 0:
                            img_path = img_files[0]
                            logger.warning(f"Channel file {img_filename} not found, using {img_path.name}")
                        else:
                            raise FileNotFoundError(f"No image file found for channel '{ch_name}' in {sample_id}")
                    
                    img = reader.read_images(str(img_path))[0].astype(np.float32)
                    images.append(img)
                
                # Stack channels: [C, H, W, D]
                img_stack = np.stack(images, axis=0)
                if self.num_channels == 1:
                    # 单通道时堆叠出的 [1,D,H,W] 会被 EnsureChannelFirst(no_channel)
                    # 误判为无通道 3D 数据而再加一维 → 先压回 [D,H,W]
                    img_stack = img_stack[0]

                # Apply transform
                transformed = self.transforms({'Image': img_stack, 'Mask': mask})

                self.data_list.append({
                    'Image': transformed['Image'],
                    'Mask': transformed['Mask'] > 0,
                    'name': name,
                })

        logger.info(f"CachedUnionDataset: loaded {len(self.data_list)} samples into memory")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        item = self.data_list[index]
        return item['Image'], item['Mask']


class UnionDataset(Dataset):
    """
    Dataset that accumulates all given datasets.
    Supports multi-channel input (1, 2, or 3 channels).
    """
    def __init__(self, dataset_configs, mode, finetune=False, num_channels=1, channel_offset=0):
        super().__init__()
        # init datasets
        self.finetune = finetune
        self.num_channels = num_channels
        
        # Validate num_channels
        if num_channels not in [1, 2, 3]:
            raise ValueError(f"num_channels must be 1, 2, or 3, got {num_channels}")
        
        # Define channel names
        self.channel_names = ['total', 'iodine', 'calcium'][channel_offset:channel_offset + num_channels]
        logger.info(f"UnionDataset using {num_channels} channel(s): {self.channel_names}")
        
        self.datasets, probs = [], []
        self.len = 0
        for name, dataset_config in dataset_configs.items():
            data_dir = Path(dataset_config.path) / mode if finetune else Path(dataset_config.path)
            paths = sorted(list(data_dir.iterdir())) # ensures that we use same 1-shot sample

            self.len += len(paths)
            self.datasets.append(
                {
                    "name": name,
                    "paths": paths,
                    "reader": determine_reader_writer(dataset_config.file_format)(),
                    "transforms": generate_transforms(dataset_config.transforms[mode], num_channels=num_channels),
                    "sample_prop": dataset_config.sample_prop,
                    "filter_dataset_IDs": dataset_config.filter_dataset_IDs
                }
            )
            probs.append(dataset_config.sample_prop)

        # ensure that probs sum up to 1
        probs = torch.tensor(probs)
        self.probs = probs / probs.sum()
        
    def __len__(self):
        return self.len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # sample dataset
        dataset_id = torch.multinomial(self.probs, 1).item()
        dataset = self.datasets[dataset_id]

        # sample data sample
        while True:
            data_idx = idx if self.finetune else torch.randint(0, len(dataset["paths"]), (1,)).item()
            sample_id =  dataset["paths"][data_idx]

            if dataset['filter_dataset_IDs'] is not None:
                # Get image files for ID filtering
                img_files = [p for p in sample_id.iterdir() if 'img' in p.name and 'mask' not in p.name]
                if len(img_files) > 0:
                    img_path = img_files[0]
                    if int(img_path.stem.split("_")[-1]) in dataset['filter_dataset_IDs']:
                        continue

            # Load mask (single channel)
            mask_path = [path for path in sample_id.iterdir() if 'mask' in path.name][0]
            mask = dataset['reader'].read_images(str(mask_path))[0].astype(bool)
            
            # Load multi-channel images
            images = []
            for ch_name in self.channel_names:
                img_filename = f'img_{ch_name}.npy'
                img_path = sample_id / img_filename
                
                if not img_path.exists():
                    # Fallback: if specific channel file doesn't exist, try to find any img file
                    img_files = [p for p in sample_id.iterdir() if 'img' in p.name and 'mask' not in p.name]
                    if len(img_files) > 0:
                        img_path = img_files[0]
                    else:
                        raise FileNotFoundError(f"No image file found for channel '{ch_name}' in {sample_id}")
                
                img = dataset['reader'].read_images(str(img_path))[0].astype(np.float32)
                images.append(img)
            
            # Stack channels: [C, H, W, D]
            img_stack = np.stack(images, axis=0)
            if self.num_channels == 1:
                # 单通道时堆叠出的 [1,D,H,W] 会被 EnsureChannelFirst(no_channel)
                # 误判为无通道 3D 数据而再加一维 → 先压回 [D,H,W]
                img_stack = img_stack[0]

            transformed = dataset['transforms']({'Image': img_stack, 'Mask': mask})
            return transformed['Image'], transformed['Mask'] > 0
