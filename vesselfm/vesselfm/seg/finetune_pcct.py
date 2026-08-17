import logging
import sys
import warnings
from pathlib import Path

# Add project root to path for direct script execution
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent  # vesselfm/seg/ -> vesselfm/ -> vesselFM/
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import hydra
import torch
import torch.utils
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import RandomSampler, Subset

from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from vesselfm.seg.dataset import UnionDataset, CachedUnionDataset
from vesselfm.seg.utils.evaluation import Evaluator

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def filter_black_patches(dataset, num_shots, threshold=0.1, max_attempts_per_sample=100):
    """
    Filter out black patches efficiently.

    For few-shot: sample randomly until we find num_shots valid patches
    For full dataset: scan all samples

    Args:
        dataset: UnionDataset instance
        num_shots: number of shots (-1 for full dataset, 0 for zero-shot eval)
        threshold: intensity threshold below which a patch is considered "black"
        max_attempts_per_sample: max attempts to sample from each index

    Returns:
        List of valid indices
    """
    if num_shots == 0:
        return list(range(len(dataset)))

    if num_shots == -1:
        # Full dataset: filter all
        valid_indices = []
        total = len(dataset)
        logger.info(f"Filtering all {total} samples with threshold={threshold}...")

        for i in range(total):
            is_valid = False
            for attempt in range(max_attempts_per_sample):
                try:
                    img, mask = dataset[i]
                    if mask.sum() == 0:
                        continue
                    if img.max() <= threshold:
                        continue
                    valid_indices.append(i)
                    is_valid = True
                    break
                except:
                    continue

            if (i + 1) % 500 == 0:
                logger.info(f"  Processed {i + 1}/{total} samples, found {len(valid_indices)} valid")

        logger.info(f"Filtering complete: {len(valid_indices)}/{total} valid patches")
        return valid_indices

    else:
        # Few-shot: sample randomly until we find num_shots valid patches
        valid_indices = []
        total = len(dataset)
        tried = set()
        logger.info(f"Finding {num_shots} valid samples from {total} total (threshold={threshold})...")

        import random
        while len(valid_indices) < num_shots:
            # Pick a random index
            i = random.randint(0, total - 1)
            if i in tried:
                if len(tried) >= total:
                    logger.warning(f"Could not find {num_shots} valid samples after trying all {total}")
                    break
                continue

            tried.add(i)
            for attempt in range(max_attempts_per_sample):
                try:
                    img, mask = dataset[i]
                    if mask.sum() == 0:
                        continue
                    if img.max() <= threshold:
                        continue
                    valid_indices.append(i)
                    logger.info(f"  Found valid sample {len(valid_indices)}/{num_shots}: index {i}")
                    break
                except:
                    continue

        logger.info(f"Found {len(valid_indices)}/{num_shots} valid samples from {len(tried)} tried")
        return valid_indices


def load_checkpoint_with_channel_adaptation(model, checkpoint_path, num_channels, device='cuda:0'):
    """
    Load checkpoint with channel adaptation using the "channel preservation" method.
    
    When num_channels > 1:
    - Copy pre-trained single-channel weights to channel 0 (total/complete image)
    - Initialize additional channels with small random noise
    
    This allows the model to:
    1. Retain knowledge from pre-training on the primary channel
    2. Learn to utilize additional channels during fine-tuning
    
    Args:
        model: The model to load weights into
        checkpoint_path: Path to the checkpoint file
        num_channels: Number of input channels (1, 2, or 3)
        device: Device to load the checkpoint on
    
    Returns:
        model: The model with loaded/adapted weights
    """
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    logger.info(f"Target model has {num_channels} input channel(s)")
    
    chkpt = torch.load(checkpoint_path, map_location=device)
    
    # Handle both official checkpoint (direct state_dict) and Lightning checkpoint (wrapped)
    if "state_dict" in chkpt:
        # Lightning checkpoint format
        state_dict = chkpt["state_dict"]
        # Remove "model." prefix if present
        pretrained_state = {k.replace("model.", ""): v for k, v in state_dict.items() if "model" in k or k.startswith("model.")}
        if len(pretrained_state) == 0:
            # No "model." prefix, use all keys
            pretrained_state = state_dict
    else:
        # Official checkpoint format (direct state_dict)
        pretrained_state = chkpt
    
    model_state = model.state_dict()
    
    # Find all conv layers that need channel adaptation
    # These are layers where the input channels match num_channels
    conv_keys_to_adapt = []
    for key, param in model_state.items():
        if 'weight' in key and len(param.shape) == 5:  # 3D conv weight: [out, in, d, h, w]
            if param.shape[1] == num_channels:
                conv_keys_to_adapt.append(key)
    
    if not conv_keys_to_adapt:
        logger.warning("Could not identify any conv layers to adapt, loading weights directly")
        model.load_state_dict(pretrained_state, strict=False)
        return model
    
    logger.info(f"Found {len(conv_keys_to_adapt)} conv layer(s) to adapt: {conv_keys_to_adapt}")
    
    # Check the first layer to determine if adaptation is needed
    first_key = conv_keys_to_adapt[0]
    pretrained_in_channels = pretrained_state.get(first_key, model_state[first_key]).shape[1]
    target_in_channels = model_state[first_key].shape[1]
    
    logger.info(f"Pre-trained checkpoint has {pretrained_in_channels} input channel(s)")
    logger.info(f"Target model expects {target_in_channels} input channel(s)")
    
    # If channel counts match, load directly
    if pretrained_in_channels == target_in_channels:
        logger.info("Channel counts match, loading weights directly")
        model.load_state_dict(pretrained_state, strict=True)
        return model
    
    # Channel adaptation needed
    if num_channels == 1:
        # Target is single channel, but pre-trained has more channels
        logger.warning("Pre-trained has more channels than target, using first channel only")
        adapted_state = {}
        for key, value in pretrained_state.items():
            if key in conv_keys_to_adapt:
                # Take only the first channel
                adapted_state[key] = value[:, :1, :, :, :]
            else:
                adapted_state[key] = value
        model.load_state_dict(adapted_state, strict=False)
        return model
    
    # num_channels > 1: Apply channel preservation method to all relevant layers
    logger.info(f"Applying channel preservation: copying pre-trained weights to channel 0, "
                f"initializing channels 1-{num_channels-1} with small random noise")
    
    adapted_state = {}
    for key, value in pretrained_state.items():
        if key in conv_keys_to_adapt:
            # Create new weight tensor with target shape
            target_shape = model_state[key].shape  # [out, target_in, d, h, w]
            new_weight = torch.zeros(target_shape, dtype=value.dtype, device=value.device)
            
            # Copy pre-trained weights to channel 0
            new_weight[:, 0:1, :, :, :] = value
            
            # Initialize additional channels with small random noise
            for c in range(1, num_channels):
                noise = torch.randn_like(new_weight[:, c:c+1, :, :, :]) * 0.01
                new_weight[:, c:c+1, :, :, :] = noise
            
            adapted_state[key] = new_weight
            logger.info(f"Adapted {key}: {value.shape} -> {new_weight.shape}")
        elif key in model_state:
            # Copy other weights as-is
            adapted_state[key] = value
        else:
            logger.warning(f"Skipping {key}: not found in target model")
    
    # Load the adapted state dict
    missing_keys, unexpected_keys = model.load_state_dict(adapted_state, strict=False)
    
    if missing_keys:
        logger.warning(f"Missing keys in checkpoint: {missing_keys}")
    if unexpected_keys:
        logger.warning(f"Unexpected keys in checkpoint: {unexpected_keys}")
    
    logger.info("Checkpoint loaded successfully with channel adaptation")
    return model


@hydra.main(config_path="configs", config_name="train", version_base="1.3.2")
def main(cfg):
    seed_everything(cfg.seed, True)
    torch.set_float32_matmul_precision("medium")
    dataset_name = list(cfg.data.keys())[0]
    
    # Get number of channels from config (default to 1 for backward compatibility)
    num_channels = cfg.get('num_channels', 1)
    channel_offset = cfg.get('channel_offset', 0)
    logger.info(f"Configuration: num_channels={num_channels}, channel_offset={channel_offset}")

    # Determine run name based on num_shots
    if cfg.num_shots == -1:
        shots_str = "full"
        actual_shots = "all"
    else:
        shots_str = f"{cfg.num_shots}shot"
        actual_shots = cfg.num_shots

    run_name = f'finetune_{shots_str}_{dataset_name}_' + cfg.run_name
    if num_channels > 1:
        run_name = f'{run_name}_{num_channels}ch'

    # init logger
    wnb_logger = WandbLogger(
        project=cfg.wandb_project,
        name=run_name,
        config=OmegaConf.to_container(cfg),
        offline=cfg.offline,
    )

    # callbacks
    lr_monitor = LearningRateMonitor()
    monitor_metric = "val_DiceMetric"
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.chkpt_folder + "/" + cfg.wandb_project + "/" + run_name,
        monitor=monitor_metric,
        save_top_k=1,
        mode="max",
        filename=f"{run_name}_" + "{step}_{" + monitor_metric + ":.2f}",
        auto_insert_metric_name=True,
        save_last=True
    )
    checkpoint_callback.CHECKPOINT_EQUALS_CHAR = ":"
    checkpoint_callback.CHECKPOINT_NAME_LAST = run_name + "_last"

    # init trainer
    trainer = hydra.utils.instantiate(cfg.trainer.lightning_trainer)
    trainer_additional_kwargs = {
        "logger": wnb_logger,
        "callbacks": [lr_monitor, checkpoint_callback],
        "devices": cfg.devices
    }
    trainer = trainer(**trainer_additional_kwargs)

    # init dataloader with num_channels
    train_dataset = UnionDataset(cfg.data, "train", finetune=True, num_channels=num_channels, channel_offset=channel_offset)
    logger.info(f"Raw train dataset size: {len(train_dataset)}")

    # Apply filtering and sampling based on num_shots
    if cfg.num_shots > 0 and cfg.num_shots != -1:
        # Few-shot mode
        shots_file = cfg.get('shots_file', None)
        if shots_file:
            # 固定 shot 清单（与 nnU-Net few-shot 对比共用同一批病例，保证公平）
            import json as _json
            wanted = set(_json.load(open(shots_file))[str(cfg.num_shots)])
            paths = train_dataset.datasets[0]['paths']
            filtered_indices = [i for i, p in enumerate(paths) if p.name in wanted]
            assert len(filtered_indices) == len(wanted), \
                f"shots_file 中 {len(wanted)} 个病例只匹配到 {len(filtered_indices)} 个"
            logger.info(f"Few-shot from shots_file: {len(filtered_indices)} fixed cases")
        else:
            # Few-shot mode: find num_shots valid samples randomly
            filtered_indices = filter_black_patches(train_dataset, cfg.num_shots)
        train_dataset = Subset(train_dataset, filtered_indices)

        # Calculate num_samples based on max_steps to avoid over-training
        # num_samples = max_steps * batch_size * accumulate_grad_batches
        batch_size = cfg.dataloader.get('batch_size', 2)
        accumulate = cfg.trainer.lightning_trainer.get('accumulate_grad_batches', 1)
        max_steps = cfg.trainer.lightning_trainer.get('max_steps', 1200)
        num_samples = max_steps * batch_size * accumulate

        random_sampler = RandomSampler(train_dataset, replacement=True, num_samples=num_samples)
        train_loader = hydra.utils.instantiate(cfg.dataloader)(dataset=train_dataset, sampler=random_sampler)
        logger.info(f"Few-shot training: {len(train_dataset)} samples, max_steps={max_steps}, num_samples={num_samples}")
    elif cfg.num_shots == -1:
        # Full dataset mode: use all patches without filtering
        logger.info(f"Full dataset mode: using all {len(train_dataset)} patches without filtering")
        train_loader = hydra.utils.instantiate(cfg.dataloader)(dataset=train_dataset)
    else:
        # Zero-shot mode (evaluation only): no filtering
        train_dataset = Subset(train_dataset, range(cfg.num_shots))
        random_sampler = RandomSampler(train_dataset, replacement=True, num_samples=int(1e6))
        train_loader = hydra.utils.instantiate(cfg.dataloader)(dataset=train_dataset, sampler=random_sampler)

    logger.info(f"Final train dataset size: {len(train_dataset)} samples")

    # Use cached dataset for val/test (loads all data into memory for fast iterations)
    logger.info("Loading validation data into cache...")
    val_dataset = CachedUnionDataset(cfg.data, "val", finetune=True, cache_rate=1.0, num_channels=num_channels, channel_offset=channel_offset)
    # Filter out completely empty masks from validation set
    val_indices = []
    for i in range(len(val_dataset)):
        try:
            _, mask = val_dataset[i]
            if mask.sum() > 0:  # Only keep samples with vessels
                val_indices.append(i)
        except:
            continue
    if len(val_indices) < len(val_dataset):
        logger.warning(f"Filtered out {len(val_dataset) - len(val_indices)} empty samples from val set")
        val_dataset = Subset(val_dataset, val_indices)
    val_loader = hydra.utils.instantiate(cfg.dataloader)(dataset=val_dataset, batch_size=1)
    logger.info(f"Val dataset size: {len(val_dataset)} (cached, filtered)")

    # Note: Test data loading is skipped - inference and metrics are done separately after training
    logger.info("Skipping test data loading (inference will be done separately after training)")
    test_loader = None

    # init model
    model = hydra.utils.instantiate(cfg.model)
    
    # Load checkpoint with channel adaptation
    if cfg.path_to_chkpt is not None:
        device = f'cuda:{cfg.devices[0]}' if torch.cuda.is_available() else 'cpu'
        model = load_checkpoint_with_channel_adaptation(
            model=model,
            checkpoint_path=cfg.path_to_chkpt,
            num_channels=num_channels,
            device=device
        )

    # init lightning module
    evaluator = Evaluator()
    lightning_module = hydra.utils.instantiate(cfg.trainer.lightning_module)(
        model=model, evaluator=evaluator, dataset_name=dataset_name
    )

    # train loop and eval
    if not cfg.offline:
        wnb_logger.watch(model, log="all", log_freq=20)
    if cfg.num_shots == 0:
        # Zero-shot: validate on val set and save checkpoint
        logger.info("Zero-shot mode: validating on validation set")
        trainer.validate(lightning_module, val_loader)
        # Manually save checkpoint for zero-shot mode
        zero_ckpt_path = Path(cfg.chkpt_folder) / cfg.wandb_project / run_name / f"{run_name}_zero.ckpt"
        zero_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(zero_ckpt_path)
        logger.info(f"Zero-shot checkpoint saved at: {zero_ckpt_path}")
    else:
        logger.info("Starting training")
        trainer.validate(lightning_module, val_loader)
        trainer.fit(lightning_module, train_loader, val_loader)
        logger.info("Finished training")
    
    # Save checkpoint path for inference
    best_ckpt_path = checkpoint_callback.best_model_path
    last_ckpt_path = checkpoint_callback.last_model_path
    logger.info(f"Best checkpoint saved at: {best_ckpt_path}")
    logger.info(f"Last checkpoint saved at: {last_ckpt_path}")


if __name__ == "__main__":
    sys.stdout = open(sys.stdout.fileno(), mode="w", buffering=1)
    sys.stderr = open(sys.stderr.fileno(), mode="w", buffering=1)
    main()
