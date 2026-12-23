"""
shared/logging_wb.py — Dual logger for wandb + TensorBoard.

Provides a unified logging interface that writes to both Weights & Biases
and TensorBoard simultaneously. Handles graceful degradation when wandb
is unavailable (WANDB_DISABLED env var or network issues).

Usage:
    from shared import DualLogger

    logger = DualLogger(
        project="a1-r1-zero-mini",
        run_name="grpo-base-2000steps",
        config=cfg.__dict__,
        use_wandb=True,
        use_tb=True,
    )

    for step in range(1000):
        metrics = {"train/loss": 0.5, "train/reward": 0.8}
        logger.log(metrics, step=step)

    logger.close()
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np


class DualLogger:
    """
    Dual logging to wandb and TensorBoard.

    Args:
        project: Project name (used for wandb run grouping and TB logdir).
        run_name: Unique run identifier.
        config: Configuration dict to log as run metadata.
        use_wandb: Whether to initialize wandb (default True).
        use_tb: Whether to initialize TensorBoard writer (default True).
        logdir: Base directory for TensorBoard logs (default "runs").

    The logger lazily initializes wandb only if WANDB_DISABLED is not set
    and the wandb package is available. TensorBoard is always initialized
    if use_tb=True.
    """

    def __init__(
        self,
        project: str,
        run_name: str,
        config: dict,
        use_wandb: bool = True,
        use_tb: bool = True,
        logdir: str = "runs",
    ):
        self.project = project
        self.run_name = run_name
        self.config = config
        self._wandb_initialized = False
        self._tb_initialized = False

        # Initialize TensorBoard
        if use_tb:
            self._init_tb(logdir)

        # Initialize wandb (lazy — only if not disabled)
        if use_wandb and not os.environ.get("WANDB_DISABLED", "0") == "1":
            self._init_wandb()

    def _init_wandb(self) -> None:
        """Lazily initialize wandb run."""
        try:
            import wandb

            wandb.init(
                project=self.project,
                name=self.run_name,
                config=self.config,
            )
            self._wandb = wandb
            self._wandb_initialized = True
        except Exception:
            # wandb not available — silently skip
            self._wandb_initialized = False

    def _flatten_config(self, d, prefix=""):
        """Flatten nested SimpleNamespace/dict config for TensorBoard hparams."""
        out = {}
        for k, v in d.items():
            full_key = f"{prefix}{k}"
            if hasattr(v, '__dict__'):
                out.update(self._flatten_config(v.__dict__, prefix=f"{full_key}."))
            elif isinstance(v, dict):
                out.update(self._flatten_config(v, prefix=f"{full_key}."))
            elif isinstance(v, (int, float, str, bool)):
                out[full_key] = v
        return out

    def _init_tb(self, logdir: str) -> None:
        """Initialize TensorBoard SummaryWriter."""
        from torch.utils.tensorboard import SummaryWriter

        log_path = Path(logdir) / self.project / self.run_name
        log_path.mkdir(parents=True, exist_ok=True)
        self._tb_writer = SummaryWriter(log_dir=str(log_path))
        flat_config = self._flatten_config(self.config)
        self._tb_writer.add_hparams(flat_config, {})
        self._tb_initialized = True

    def log(self, metrics: dict[str, float], step: int) -> None:
        """
        Log scalar metrics to both backends.

        Args:
            metrics: Dict of metric_name -> value.
            step: Global training step.
        """
        if self._tb_initialized:
            for key, value in metrics.items():
                self._tb_writer.add_scalar(key, value, step)

        if self._wandb_initialized:
            self._wandb.log(metrics, step=step)

    def log_video(
        self, key: str, frames: np.ndarray, step: int, fps: int = 30
    ) -> None:
        """
        Log a video sequence.

        Args:
            key: Metric key (e.g., "eval/rollout_video").
            frames: numpy array of shape (T, C, H, W) or (T, H, W, C).
            step: Global training step.
            fps: Frames per second for playback.
        """
        if self._wandb_initialized:
            import wandb

            # wandb expects (T, C, H, W)
            if frames.ndim == 4 and frames.shape[-1] in (3, 4):
                frames = frames.transpose(0, 3, 1, 2)
            self._wandb.log({key: wandb.Video(frames, fps=fps)}, step=step)

        if self._tb_initialized:
            # TensorBoard also expects (T, C, H, W)
            if frames.ndim == 4 and frames.shape[-1] in (3, 4):
                frames = frames.transpose(0, 3, 1, 2)
            self._tb_writer.add_video(key, frames, step, fps=fps)

    def log_image(self, key: str, image: np.ndarray, step: int) -> None:
        """
        Log a single image.

        Args:
            key: Metric key (e.g., "eval/reconstruction").
            image: numpy array of shape (C, H, W) or (H, W, C).
            step: Global training step.
        """
        if self._wandb_initialized:
            import wandb

            self._wandb.log({key: wandb.Image(image)}, step=step)

        if self._tb_initialized:
            # TensorBoard expects (C, H, W)
            if image.ndim == 3 and image.shape[0] not in (3, 4) and image.shape[-1] in (3, 4):
                image = image.transpose(2, 0, 1)
            self._tb_writer.add_image(key, image, step)

    def close(self) -> None:
        """Close all logging backends."""
        if self._tb_initialized:
            self._tb_writer.close()
        if self._wandb_initialized:
            self._wandb.finish()
