import logging

from monai import transforms
from monai.transforms import Compose

logger = logging.getLogger(__name__)


def generate_transforms(
    transforms_config: list[dict],
    num_channels: int = 1,
) -> list[transforms.Transform]:
    """
    Generate a list of transforms from a list of transform configurations.

    Args:
        transforms_config (list[dict]): List of transform configurations.
        num_channels (int): Number of input channels. For multi-channel data (>1),
                           EnsureChannelFirstd will be split: Image uses channel_dim=0,
                           Mask uses channel_dim="no_channel".

    Returns:
        list: List of transforms.
    """

    transform_list = []
    logger.debug(f"Generating {len(transforms_config)} transforms for {num_channels} channel(s)")

    for transform_config in transforms_config:
        transform_name = next(iter(transform_config))
        transform_kwargs = transform_config[transform_name].copy()
        
        # Handle EnsureChannelFirstd for multi-channel data
        # Image already has channel dim (stacked), but Mask doesn't
        if transform_name == "EnsureChannelFirstd" and num_channels > 1:
            keys = transform_kwargs.get("keys", [])
            if "Image" in keys and "Mask" in keys:
                # Split into two transforms: one for Image, one for Mask
                # Image: channel_dim=0 (already has channel)
                img_kwargs = transform_kwargs.copy()
                img_kwargs["keys"] = ["Image"]
                img_kwargs["channel_dim"] = 0
                logger.debug(f"Creating EnsureChannelFirstd for Image with channel_dim=0")
                
                # Mask: channel_dim="no_channel" (needs channel added)
                mask_kwargs = transform_kwargs.copy()
                mask_kwargs["keys"] = ["Mask"]
                mask_kwargs["channel_dim"] = "no_channel"
                logger.debug(f"Creating EnsureChannelFirstd for Mask with channel_dim='no_channel'")
                
                # Add Image transform
                transform_img: transforms.Transform = getattr(transforms, transform_name)(**img_kwargs)
                transform_list.append(transform_img)
                
                # Add Mask transform
                transform_mask: transforms.Transform = getattr(transforms, transform_name)(**mask_kwargs)
                transform_list.append(transform_mask)
                continue  # Skip the default transform addition below
        
        logger.debug(
            f"Generating transform {transform_name} with kwargs {transform_kwargs}"
        )
        transform: transforms.Transform = getattr(transforms, transform_name)(
            **transform_kwargs
        )  # type: ignore
        transform_list.append(transform)

    return Compose(transform_list)  # type: ignore
