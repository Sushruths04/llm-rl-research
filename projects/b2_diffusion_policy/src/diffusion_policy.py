"""
projects/b2-diffusion-policy/src/diffusion_policy.py — Full diffusion policy.
"""

import torch
import torch.nn as nn

from projects.b2_diffusion_policy.src.unet1d import UNet1D
from projects.b2_diffusion_policy.src.noise_schedule import CosineNoiseSchedule
from projects.b2_diffusion_policy.src.ddim import DDIMSampler


class DiffusionPolicy(nn.Module):
    """
    Diffusion Policy: 1D UNet denoiser conditioned on observations.

    Args:
        action_dim: Action dimension (7)
        horizon: Action chunk length (16)
        cond_dim: Observation condition dimension (256)
        n_diffusion_steps: Number of diffusion steps (100)
        n_inference_steps: Number of DDIM inference steps (10)
    """

    def __init__(
        self,
        action_dim=7,
        horizon=16,
        cond_dim=256,
        n_diffusion_steps=100,
        n_inference_steps=10,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.n_diffusion_steps = n_diffusion_steps

        self.unet = UNet1D(
            action_dim=action_dim,
            cond_dim=cond_dim,
            time_dim=256,
            channels=(256, 512, 1024),
        )

        self.noise_schedule = CosineNoiseSchedule(n_diffusion_steps)
        self.ddim = DDIMSampler(n_inference_steps, noise_schedule=self.noise_schedule)

        # EMA for evaluation
        self.ema_model = UNet1D(
            action_dim=action_dim,
            cond_dim=cond_dim,
            time_dim=256,
            channels=(256, 512, 1024),
        )
        self.ema_model.load_state_dict(self.unet.state_dict())
        self.ema_decay = 0.999

    def update_ema(self):
        """Update EMA model weights."""
        for ema_param, param in zip(self.ema_model.parameters(), self.unet.parameters()):
            ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1 - self.ema_decay)

    def training_loss(self, actions, cond):
        """
        Compute diffusion training loss.

        actions: [batch, horizon, action_dim] — ground truth actions
        cond: [batch, cond_dim] — observation condition

        Returns: loss (MSE on predicted noise)
        """
        batch_size = actions.shape[0]

        # Sample random timesteps
        t = torch.randint(0, self.n_diffusion_steps, (batch_size,), device=actions.device)

        # Sample noise
        noise = torch.randn_like(actions)

        # Add noise
        noisy_actions = self.noise_schedule.add_noise(actions, noise, t)

        # Predict noise
        pred_noise = self.unet(noisy_actions, t, cond)

        # MSE loss
        loss = nn.functional.mse_loss(pred_noise, noise)
        return loss

    @torch.no_grad()
    def predict_action(self, cond):
        """
        Generate action chunk via DDIM sampling.

        cond: [batch, cond_dim] — observation condition

        Returns: [batch, horizon, action_dim] — action chunk
        """
        return self.ddim.sample(self.unet, cond)
