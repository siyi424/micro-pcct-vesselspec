""" Script to perform inference with vesselFM."""

import logging
import pickle
import sys
import warnings
from pathlib import Path

# Add project root to path for direct script execution
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent  # vesselfm/seg/ -> vesselfm/ -> vesselFM/
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import torch
import torch.nn.functional as F
import hydra
import numpy as np
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from monai.inferers import SlidingWindowInfererAdapt
from skimage.morphology import remove_small_objects
from skimage.exposure import equalize_hist

from vesselfm.seg.utils.data import generate_transforms
from vesselfm.seg.utils.io import determine_reader_writer
from vesselfm.seg.utils.evaluation import Evaluator, calculate_mean_metrics


warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def load_checkpoint_with_channel_adaptation(model, checkpoint_path, num_channels, device='cuda:0'):
    """
    Load checkpoint with channel adaptation for inference.
    
    When num_channels > 1:
    - Copy pre-trained single-channel weights to channel 0 (total/complete image)
    - Initialize additional channels with small random noise
    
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
    
    try:
        chkpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except pickle.UnpicklingError as e:
        logger.warning(f"Weights-only loading failed: {e}")
        logger.warning("Falling back to weights_only=False. Only do this for trusted checkpoints!")
        chkpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    model_state = model.state_dict()
    
    # Determine if checkpoint has "state_dict" wrapper (Lightning format)
    if "state_dict" in chkpt:
        state_dict = chkpt["state_dict"]
        # 只取 "model." 前缀的键（PLModule 还含 val_test_model.* / loss.*，
        # 用 "model" in k 会把 val_test_model.* 也抓进来并错误替换）
        pretrained_state = {k[len("model."):]: v for k, v in state_dict.items() if k.startswith("model.")}
        if len(pretrained_state) == 0:
            pretrained_state = state_dict
    else:
        pretrained_state = chkpt
    
    # Find all conv layers that need channel adaptation
    conv_keys_to_adapt = []
    for key, param in model_state.items():
        if 'weight' in key and len(param.shape) == 5:  # 3D conv weight: [out, in, d, h, w]
            if param.shape[1] == num_channels:
                conv_keys_to_adapt.append(key)
    
    if not conv_keys_to_adapt:
        logger.warning("Could not identify any conv layers to adapt, loading weights directly")
        model.load_state_dict(pretrained_state, strict=False)
        return model
    
    logger.info(f"Found {len(conv_keys_to_adapt)} conv layer(s) to adapt")
    
    first_key = conv_keys_to_adapt[0]
    pretrained_in_channels = pretrained_state.get(first_key, model_state[first_key]).shape[1]
    target_in_channels = model_state[first_key].shape[1]
    
    logger.info(f"Checkpoint has {pretrained_in_channels} input channel(s), model expects {target_in_channels}")
    
    # If channel counts match, load directly
    if pretrained_in_channels == target_in_channels:
        logger.info("Channel counts match, loading weights directly")
        model.load_state_dict(pretrained_state, strict=True)
        return model
    
    # Apply channel preservation to all relevant layers
    logger.info(f"Applying channel preservation for {num_channels} channels")
    
    adapted_state = {}
    for key, value in pretrained_state.items():
        if key in conv_keys_to_adapt:
            target_shape = model_state[key].shape
            new_weight = torch.zeros(target_shape, dtype=value.dtype, device=value.device)
            
            # Copy pre-trained weights to channel 0
            new_weight[:, 0:1, :, :, :] = value
            
            # Initialize additional channels with small noise
            for c in range(1, num_channels):
                noise = torch.randn_like(new_weight[:, c:c+1, :, :, :]) * 0.01
                new_weight[:, c:c+1, :, :, :] = noise
            
            adapted_state[key] = new_weight
            logger.info(f"Adapted {key}: {value.shape} -> {new_weight.shape}")
        elif key in model_state:
            adapted_state[key] = value
        else:
            logger.warning(f"Skipping {key}: not found in target model")
    
    missing_keys, unexpected_keys = model.load_state_dict(adapted_state, strict=False)
    
    if missing_keys:
        logger.warning(f"Missing keys: {missing_keys}")
    if unexpected_keys:
        logger.warning(f"Unexpected keys: {unexpected_keys}")
    
    logger.info("Checkpoint loaded successfully with channel adaptation")
    return model


def load_model(cfg, device):
    """Load model with optional channel adaptation."""
    num_channels = cfg.get('num_channels', 1)
    
    try:
        logger.info(f"Loading model from {cfg.ckpt_path}.")
        ckpt_path = Path(cfg.ckpt_path)
    except:
        logger.info(f"Loading model from Hugging Face.")
        hf_hub_download(repo_id='bwittmann/vesselFM', filename='meta.yaml')
        ckpt_path = hf_hub_download(repo_id='bwittmann/vesselFM', filename='vesselFM_base.pt')
    
    model = hydra.utils.instantiate(cfg.model)
    
    # Load with channel adaptation
    model = load_checkpoint_with_channel_adaptation(
        model=model,
        checkpoint_path=ckpt_path,
        num_channels=num_channels,
        device=device
    )
    
    return model


def get_paths(cfg):
    """Get image and mask paths."""
    image_paths = list(Path(cfg.image_path).iterdir())
    if cfg.mask_path:
        mask_paths = [Path(cfg.mask_path) / f"{p.name}" for p in image_paths]
        assert all(
            mask_path.exists() for mask_path in mask_paths
        ), "All mask paths must exist mask name has to be the same as the image name."
    else:
        mask_paths = None
    return image_paths, mask_paths


def load_multi_channel_image(image_reader_writer, image_path, num_channels, channel_names):
    """
    Load multi-channel image from single file or channel-specific files.
    
    For multi-channel inference, expects:
    - Single file with all channels: loaded directly
    - Multiple files: img_total.npy, img_iodine.npy, img_calcium.npy
    
    Args:
        image_reader_writer: IO reader/writer
        image_path: Path to image file or directory
        num_channels: Number of channels to load
        channel_names: List of channel names
    
    Returns:
        np.ndarray: Stacked image with shape [C, H, W, D]
    """
    if num_channels == 1:
        # Single channel: load directly
        return image_reader_writer.read_images(image_path)[0].astype(np.float32)
    
    # Multi-channel: look for channel-specific files
    image_path = Path(image_path)
    parent_dir = image_path.parent if image_path.is_file() else image_path
    sample_name = image_path.stem if image_path.is_file() else None
    
    images = []
    for ch_name in channel_names:
        # Try to find channel file
        if sample_name:
            ch_file = parent_dir / f"{sample_name}_{ch_name}.npy"
            if not ch_file.exists():
                ch_file = parent_dir / f"img_{ch_name}.npy"
        else:
            ch_file = parent_dir / f"img_{ch_name}.npy"
        
        if not ch_file.exists():
            # Fallback: if single channel file provided, replicate it
            if num_channels > 1 and len(images) == 0:
                logger.warning(f"Channel file {ch_file} not found, using provided image for all channels")
                img = image_reader_writer.read_images(image_path)[0].astype(np.float32)
                return img  # Return as-is, will be handled by transform
            else:
                raise FileNotFoundError(f"Channel file not found: {ch_file}")
        
        img = image_reader_writer.read_images(ch_file)[0].astype(np.float32)
        images.append(img)
    
    # Stack along channel dimension
    return np.stack(images, axis=0)


def resample(image, factor=None, target_shape=None):
    """Resample image by factor or to target shape."""
    if factor == 1:
        return image
    
    if target_shape:
        _, _, new_d, new_h, new_w = target_shape
    else:
        _, _, d, h, w = image.shape
        new_d, new_h, new_w = int(round(d / factor)), int(round(h / factor)), int(round(w / factor))
    return F.interpolate(image, size=(new_d, new_h, new_w), mode="trilinear", align_corners=False)


@hydra.main(config_path="configs", config_name="inference", version_base="1.3.2")
def main(cfg):
    # seed libraries
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    
    # Get number of channels
    num_channels = cfg.get('num_channels', 1)
    channel_names = cfg.get('channel_names', ['total', 'iodine', 'calcium'][:num_channels])
    logger.info(f"Inference with {num_channels} channel(s): {channel_names}")

    # set device
    logger.info(f"Using device {cfg.device}.")
    device = cfg.device

    # load model and ckpt
    model = load_model(cfg, device)
    model.to(device)
    model.eval()

    # init pre-processing transforms
    transforms = generate_transforms(cfg.transforms_config)

    # i/o
    output_folder = Path(cfg.output_folder)
    output_folder.mkdir(exist_ok=True)

    image_paths, mask_paths = get_paths(cfg)
    logger.info(f"Found {len(image_paths)} images in {cfg.image_path}.")

    file_ending = (cfg.image_file_ending if cfg.image_file_ending else image_paths[0].suffix)
    image_reader_writer = determine_reader_writer(file_ending)()
    save_writer = determine_reader_writer(file_ending)()

    # init sliding window inferer
    logger.debug(f"Sliding window patch size: {cfg.patch_size}")
    logger.debug(f"Sliding window batch size: {cfg.batch_size}.")
    logger.debug(f"Sliding window overlap: {cfg.overlap}.")
    inferer = SlidingWindowInfererAdapt(
        roi_size=cfg.patch_size, sw_batch_size=cfg.batch_size, overlap=cfg.overlap, 
        mode=cfg.mode, sigma_scale=cfg.sigma_scale, padding_mode=cfg.padding_mode
    )

    # loop over images
    metrics_dict = {}
    with torch.no_grad():
        for idx, image_path in tqdm(enumerate(image_paths), total=len(image_paths), desc="Processing images."):
            preds = [] # average over test time augmentations
            for scale in cfg.tta.scales:
                # Load multi-channel image
                image_np = load_multi_channel_image(
                    image_reader_writer, image_path, num_channels, channel_names
                )
                
                # Apply pre-processing transforms
                image = transforms(image_np)
                
                # Ensure correct shape: [B, C, D, H, W]
                if image.dim() == 3:
                    # [D, H, W] -> [1, 1, D, H, W]
                    image = image[None, None]
                elif image.dim() == 4:
                    # [C, D, H, W] -> [1, C, D, H, W]
                    image = image[None]
                
                image = image.to(device)
                
                # Load mask if available
                if mask_paths:
                    mask = torch.tensor(image_reader_writer.read_images(mask_paths[idx])[0]).bool()
                else:
                    mask = None
  
                # apply test time augmentation
                if cfg.tta.invert:
                    image = 1 - image if image.mean() > cfg.tta.invert_mean_thresh else image
                    
                if cfg.tta.equalize_hist:
                    image_np = image.cpu().squeeze().numpy()
                    image_equal_hist_np = equalize_hist(image_np, nbins=cfg.tta.hist_bins)
                    image = torch.from_numpy(image_equal_hist_np).to(image.device)[None][None]

                original_shape = image.shape
                image = resample(image, factor=scale)
                logits = inferer(image, model)
                logits = resample(logits, target_shape=original_shape)
                preds.append(logits.cpu().squeeze())

            # merging
            if cfg.merging.max:
                pred = torch.stack(preds).max(dim=0)[0].sigmoid()
            else:
                pred = torch.stack(preds).mean(dim=0).sigmoid()
            pred_thresh = (pred > cfg.merging.threshold).numpy()

            # post-processing
            if cfg.post.apply:
                pred_thresh = remove_small_objects(
                    pred_thresh, min_size=cfg.post.small_objects_min_size, connectivity=cfg.post.small_objects_connectivity
                )

            # save final pred
            save_writer.write_seg(
                pred_thresh.astype(np.uint8), output_folder / f"{image_path.name.split('.')[0]}_{cfg.file_app}pred.{file_ending}"
            )

            if mask_paths is not None:
                metrics = Evaluator().estimate_metrics(pred, mask, threshold=cfg.merging.threshold) # no post-processing
                logger.info(f"Dice of {image_path.name.split('.')[0]}: {metrics['dice'].item()}")
                logger.info(f"clDice of {image_path.name.split('.')[0]}: {metrics['cldice'].item()}")
                metrics_dict[image_path.name.split('.')[0]] = metrics

    if mask_paths is not None:
        mean_metrics = calculate_mean_metrics(list(metrics_dict.values()), round_to=cfg.round_to)
        logger.info(f"Mean metrics: dice {mean_metrics['dice'].item()}, cldice {mean_metrics['cldice'].item()}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
