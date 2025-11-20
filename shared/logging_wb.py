"""Dual logger for wandb and TensorBoard with graceful degradation when wandb is unavailable."""

import os
from pathlib import Path
from typing import Optional

import numpy as np


class DualLogger:
    """Logs metrics to wandb and TensorBoard simultaneously."""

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

        if use_tb:
            self._init_tb(logdir)

        if use_wandb and not os.environ.get("WANDB_DISABLED", "0") == "1":
            self._init_wandb()

    def _init_wandb(self) -> None:
        """Initialize wandb run."""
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
        """Log scalar metrics to wandb and TensorBoard."""
        if self._tb_initialized:
            for key, value in metrics.items():
                self._tb_writer.add_scalar(key, value, step)

        if self._wandb_initialized:
            self._wandb.log(metrics, step=step)

    def log_video(
        self, key: str, frames: np.ndarray, step: int, fps: int = 30
    ) -> None:
        """Log a video sequence (T, C, H, W) or (T, H, W, C)."""
        if self._wandb_initialized:
            import wandb

            if frames.ndim == 4 and frames.shape[-1] in (3, 4):
                frames = frames.transpose(0, 3, 1, 2)
            self._wandb.log({key: wandb.Video(frames, fps=fps)}, step=step)

        if self._tb_initialized:
            # TensorBoard also expects (T, C, H, W)
            if frames.ndim == 4 and frames.shape[-1] in (3, 4):
                frames = frames.transpose(0, 3, 1, 2)
            self._tb_writer.add_video(key, frames, step, fps=fps)

    def log_image(self, key: str, image: np.ndarray, step: int) -> None:
        """Log a single image (C, H, W) or (H, W, C)."""
        if self._wandb_initialized:
            import wandb

            self._wandb.log({key: wandb.Image(image)}, step=step)

        if self._tb_initialized:
            if image.ndim == 3 and image.shape[0] not in (3, 4) and image.shape[-1] in (3, 4):
                image = image.transpose(2, 0, 1)
            self._tb_writer.add_image(key, image, step)

    def close(self) -> None:
        """Close all logging backends."""
        if self._tb_initialized:
            self._tb_writer.close()
        if self._wandb_initialized:
            self._wandb.finish()
