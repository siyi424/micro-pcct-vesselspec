import logging
import os

import torch
import torch.nn as nn
import lightning
import numpy as np
from monai.inferers.inferer import SlidingWindowInfererAdapt


logger = logging.getLogger(__name__)


class BlankSkipModelWrapper(nn.Module):
    """Model wrapper that skips blank patches to speed up inference during val/test."""

    def __init__(self, model, blank_threshold=0.07):
        super().__init__()
        self.model = model
        self.blank_threshold = blank_threshold
        self.skipped_count = 0
        self.processed_count = 0

    def forward(self, x):
        """Check if input patch is blank, skip inference if so."""
        # Check if patch is blank (mean value < threshold, robust to noise)
        if x.mean() < self.blank_threshold:
            self.skipped_count += 1
            # Return zeros prediction with correct output shape [B, 1, D, H, W]
            # Note: Model output channels (1 for segmentation) != input channels
            batch_size = x.shape[0]
            spatial_size = x.shape[2:]  # [D, H, W]
            return torch.zeros(batch_size, 1, *spatial_size, device=x.device, dtype=x.dtype)

        self.processed_count += 1
        return self.model(x)

    def reset_counts(self):
        """Reset skip/processed counters."""
        self.skipped_count = 0
        self.processed_count = 0

    def get_stats(self):
        """Get statistics about skipped patches."""
        total = self.skipped_count + self.processed_count
        skip_ratio = self.skipped_count / total if total > 0 else 0
        return {
            "total": total,
            "skipped": self.skipped_count,
            "processed": self.processed_count,
            "skip_ratio": skip_ratio
        }


class PLModule(lightning.LightningModule):
    def __init__(
        self,
        model: torch.nn.Module,
        loss,
        optimizer_factory,
        prediction_threshold: float,
        scheduler_configs=None,
        evaluator=None
    ):
        super().__init__()
        self.model = model
        self.loss = loss
        self.optimizer_factory = optimizer_factory
        self.scheduler_configs = scheduler_configs
        self.prediction_threshold = prediction_threshold
        self.rank = 0 if "LOCAL_RANK" not in os.environ else os.environ["LOCAL_RANK"]
        self.evaluator = evaluator

    def configure_optimizers(self):
        optimizer = self.optimizer_factory(params=self.parameters())

        if self.scheduler_configs is not None:
            schedulers = []
            logger.info(f"Initializing schedulers: {self.scheduler_configs}")
            for scheduler_name, scheduler_config in self.scheduler_configs.items():
                if scheduler_config is None:
                    continue    # skip empty configs during finetuning

                logger.info(f"Initializing scheduler: {scheduler_name}")
                scheduler_config["scheduler"] = scheduler_config["scheduler"](optimizer=optimizer)
                scheduler_config = dict(scheduler_config)
                schedulers.append(scheduler_config)
            return [optimizer], schedulers
        return optimizer

    def training_step(self, batch, batch_idx):
        image, mask = batch
        pred_mask = self.model(image)
        loss = self.loss(pred_mask, mask)
        self.log(f"train_loss", loss.item(), logger=(self.rank == 0))
        return loss

    def validation_step(self, batch, batch_idx):
        image, mask, name = batch
        pred_mask = self.model(image)
        loss = self.loss(pred_mask, mask)
        self.log("val_loss", loss.item(), logger=(self.rank == 0))

        metrics = self.evaluator.estimate_metrics(
            pred_mask.sigmoid().squeeze(), mask.squeeze(), threshold=self.prediction_threshold
        )
        for metric, value in metrics.items():
            value = value.item() if isinstance(value, (torch.Tensor, np.ndarray)) else value
            self.log(f"val_{name[0]}_{metric}", value, logger=(self.rank == 0))


class PLModuleFinetune(PLModule):
    def __init__(
        self,
        dataset_name: str = None,
        input_size: tuple = None,
        batch_size: int = None,
        num_shots: int = None,
        *args,
        **kwargs
    ):
        # Remove dataset_name from kwargs
        self.dataset_name = dataset_name
        logger.info(f"Dataset name: {self.dataset_name}")
        super().__init__(*args, **kwargs)
        self.sliding_window_inferer = SlidingWindowInfererAdapt(
            roi_size=input_size, sw_batch_size=batch_size, overlap=0.5,
        )
        self.num_shots = num_shots

        # Create wrapped model for val/test (don't replace self.model to avoid affecting training)
        self.val_test_model = BlankSkipModelWrapper(self.model, blank_threshold=0.05)
        logger.info("Created BlankSkipModelWrapper (threshold=0.05) for val/test")

    def validation_step(self, batch, batch_idx):
        image, mask = batch
        with torch.no_grad():
            # Reset counters at start of validation
            if batch_idx == 0:
                self.val_test_model.reset_counts()

            pred_mask = self.sliding_window_inferer(image, self.val_test_model)
            loss = self.loss(pred_mask, mask)
            self.log(f"{self.dataset_name}_val_loss", loss.item())

            metrics = self.evaluator.estimate_metrics(
                pred_mask.sigmoid().squeeze(), mask.squeeze(), threshold=self.prediction_threshold, fast=True
            )
            for name, value in metrics.items():
                value = value.item() if isinstance(value, (torch.Tensor, np.ndarray)) else value
                self.log(f"{self.dataset_name}_val_{name}", value)

                if name == "dice":
                    self.log("val_DiceMetric", value)

            # Log skip statistics at end of validation
            if batch_idx == self.trainer.num_val_batches[0] - 1:
                stats = self.val_test_model.get_stats()
                logger.info(f"Validation patches: {stats['processed']} processed, "
                           f"{stats['skipped']} skipped ({stats['skip_ratio']*100:.1f}%)")

        return loss

    def test_step(self, batch, batch_idx):
        image, mask = batch
        with torch.no_grad():
            # Reset counters at start of test
            if batch_idx == 0:
                self.val_test_model.reset_counts()

            pred_mask = self.sliding_window_inferer(image, self.val_test_model)
            loss = self.loss(pred_mask, mask)
            self.log(f"{self.dataset_name}_test_loss", loss.item())

            metrics = self.evaluator.estimate_metrics(
                pred_mask.sigmoid().squeeze(), mask.squeeze(), threshold=self.prediction_threshold
            )
            for name, value in metrics.items():
                value = value.item() if isinstance(value, (torch.Tensor, np.ndarray)) else value
                self.log(f"{self.dataset_name}_test_{name}", value)

            # Log skip statistics at end of test
            if batch_idx == self.trainer.num_test_batches[0] - 1:
                stats = self.val_test_model.get_stats()
                logger.info(f"Test patches: {stats['processed']} processed, "
                           f"{stats['skipped']} skipped ({stats['skip_ratio']*100:.1f}%)")

        return loss