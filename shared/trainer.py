"""
shared/trainer.py — Accelerate-based base trainer wrapper.

Provides a BaseTrainer class that wraps HuggingFace Accelerate for
distributed training, mixed precision, gradient accumulation, and
checkpoint management.

Subclasses override train_step() and eval_step() to implement
project-specific logic.

Usage:
    from shared.trainer import BaseTrainer
    from shared.logging_wb import DualLogger
    from accelerate import Accelerator

    class MyTrainer(BaseTrainer):
        def train_step(self, batch):
            loss = self.model(batch)
            return {"loss": loss.item()}

    trainer = MyTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        dataloader=dataloader,
        logger=logger,
        accelerator=accelerator,
        grad_accum_steps=4,
        mixed_precision="bf16",
    )
    trainer.fit(num_steps=10000, eval_every=500, save_every=2000)
"""

import json
from pathlib import Path
from typing import Optional

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from shared.logging_wb import DualLogger


class BaseTrainer:
    """
    Base training loop wrapping HuggingFace Accelerate.

    Handles:
    - Distributed training (DDP, DeepSpeed, FSDP)
    - Mixed precision (bf16, fp16)
    - Gradient accumulation
    - Gradient clipping
    - Checkpoint save/load (model, optimizer, scheduler, RNG state, step)
    - Logging via DualLogger
    - Evaluation at regular intervals

    Args:
        model: PyTorch model to train.
        optimizer: Optimizer instance.
        scheduler: Learning rate scheduler (optional).
        dataloader: Training DataLoader.
        logger: DualLogger instance for metric logging.
        accelerator: HuggingFace Accelerator instance.
        grad_accum_steps: Number of steps to accumulate gradients (default 1).
        mixed_precision: Precision mode — "bf16", "fp16", or "no" (default "bf16").
        max_grad_norm: Maximum gradient norm for clipping (default 1.0).
        eval_dataloader: Optional evaluation DataLoader.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        dataloader: Optional[DataLoader] = None,
        logger: Optional[DualLogger] = None,
        accelerator: Optional[Accelerator] = None,
        grad_accum_steps: int = 1,
        mixed_precision: str = "bf16",
        max_grad_norm: float = 1.0,
        eval_dataloader: Optional[DataLoader] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.dataloader = dataloader
        self.logger = logger
        self.grad_accum_steps = grad_accum_steps
        self.max_grad_norm = max_grad_norm
        self.eval_dataloader = eval_dataloader

        if accelerator is None:
            accelerator = Accelerator(mixed_precision=mixed_precision)
        self.accelerator = accelerator

        # Prepare everything with Accelerate
        if self.model is not None:
            self.model = self.accelerator.prepare(self.model)
        if self.optimizer is not None:
            self.optimizer = self.accelerator.prepare(self.optimizer)
        if self.scheduler is not None:
            self.scheduler = self.accelerator.prepare(self.scheduler)
        if self.dataloader is not None:
            self.dataloader = self.accelerator.prepare(self.dataloader)
        if self.eval_dataloader is not None:
            self.eval_dataloader = self.accelerator.prepare(self.eval_dataloader)

        self.global_step = 0
        self._device = self.accelerator.device

    @property
    def device(self) -> torch.device:
        return self._device

    def train_step(self, batch) -> dict[str, float]:
        """
        Perform a single training step. Must be overridden by subclasses.

        Args:
            batch: A batch of data from the dataloader.

        Returns:
            Dict of metric_name -> float value (e.g., {"loss": 0.5}).
        """
        raise NotImplementedError("Subclasses must implement train_step()")

    def eval_step(self, batch) -> dict[str, float]:
        """
        Perform a single evaluation step. Override for project-specific eval.

        Default implementation returns empty dict.

        Args:
            batch: A batch of data from the eval dataloader.

        Returns:
            Dict of metric_name -> float value.
        """
        return {}

    def _forward_backward(self, batch) -> dict[str, float]:
        """
        Internal: forward pass, loss computation, backward pass.

        Handles gradient accumulation scaling and Accelerate's
        backward() call for distributed training compatibility.
        """
        with self.accelerator.accumulate(self.model):
            metrics = self.train_step(batch)
            loss = metrics.get("loss")
            if loss is not None:
                self.accelerator.backward(loss / self.grad_accum_steps)

                if self.accelerator.sync_gradients:
                    if self.max_grad_norm > 0:
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(), self.max_grad_norm
                        )

                    self.optimizer.step()
                    if self.scheduler is not None:
                        self.scheduler.step()
                    self.optimizer.zero_grad()

        return metrics

    def save_checkpoint(self, path: str) -> None:
        """
        Save a complete checkpoint including model, optimizer, scheduler,
        RNG state, and step counter.

        Uses Accelerate's native_save_state for distributed compatibility.
        Falls back to manual torch.save on CPU when CUDA is unavailable.

        Args:
            path: Directory to save checkpoint to.
        """
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save step counter
        step_path = output_dir / "step.json"
        with open(step_path, "w") as f:
            json.dump({"global_step": self.global_step}, f)

        # Use Accelerate's native save for distributed compatibility
        # Falls back gracefully on CPU-only systems
        try:
            self.accelerator.save_state(str(output_dir))
        except RuntimeError as e:
            if "CUDA" in str(e) or "cuda" in str(e).lower():
                # CPU-only fallback: save model and optimizer manually
                torch.save({
                    "model_state_dict": self.accelerator.unwrap_model(self.model).state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "global_step": self.global_step,
                }, output_dir / "checkpoint.pt")
            else:
                raise

    def load_checkpoint(self, path: str) -> int:
        """
        Load a complete checkpoint.

        Args:
            path: Directory containing the checkpoint.

        Returns:
            The global step counter from the checkpoint.
        """
        self.accelerator.load_state(str(path))

        step_path = Path(path) / "step.json"
        if step_path.exists():
            with open(step_path, "r") as f:
                data = json.load(f)
            self.global_step = data["global_step"]
        return self.global_step

    def fit(
        self,
        num_steps: int,
        eval_every: int = 1000,
        save_every: int = 5000,
        resume_from: Optional[str] = None,
    ) -> dict:
        """
        Main training loop.

        Args:
            num_steps: Total number of training steps.
            eval_every: Run evaluation every N steps.
            save_every: Save checkpoint every N steps.
            resume_from: Path to checkpoint to resume from.

        Returns:
            Dict with final metrics.
        """
        if resume_from is not None:
            self.load_checkpoint(resume_from)

        self.model.train()
        step = self.global_step

        # Infinite data loader iterator
        if self.dataloader is not None:
            data_iter = iter(self.dataloader)
        else:
            data_iter = None

        final_metrics = {}

        while step < num_steps:
            # Get next batch
            if data_iter is not None:
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.dataloader)
                    batch = next(data_iter)
            else:
                batch = None

            # Training step
            metrics = self._forward_backward(batch)
            step += 1
            self.global_step = step

            # Log training metrics
            if self.logger is not None and step % 10 == 0:
                self.logger.log(metrics, step=step)

            # Evaluation
            if self.eval_dataloader is not None and step % eval_every == 0:
                eval_metrics = self._evaluate()
                if self.logger is not None:
                    self.logger.log(eval_metrics, step=step)
                final_metrics.update(eval_metrics)

            # Save checkpoint
            if step % save_every == 0:
                ckpt_path = f"checkpoints/step_{step}"
                self.save_checkpoint(ckpt_path)

        # Final save
        self.save_checkpoint("checkpoints/final")

        return final_metrics

    def _evaluate(self) -> dict[str, float]:
        """Run evaluation over the eval dataloader."""
        self.model.eval()
        all_metrics = {}
        total = 0

        with torch.no_grad():
            for batch in self.eval_dataloader:
                metrics = self.eval_step(batch)
                batch_size = self.accelerator.gather(batch[0]).shape[0] if isinstance(batch, (list, tuple)) else 1
                total += batch_size
                for key, value in metrics.items():
                    all_metrics[key] = all_metrics.get(key, 0.0) + value * batch_size

        # Average metrics
        for key in all_metrics:
            all_metrics[key] /= max(total, 1)

        self.model.train()
        return all_metrics
