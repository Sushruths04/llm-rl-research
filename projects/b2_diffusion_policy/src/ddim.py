"""
projects/b2-diffusion-policy/src/ddim.py — DDIM sampler.
"""

import torch


class DDIMSampler:
    """
    DDIM sampler for diffusion policy.

    Samples in n_inference_steps instead of n_diffusion_steps.
    """

    def __init__(self, n_inference_steps=10, noise_schedule=None):
        self.n_steps = n_inference_steps
        self.noise_schedule = noise_schedule

    def sample(self, denoiser, cond):
        """
        Sample action chunk via DDIM.

        denoiser: UNet model
        cond: [batch, cond_dim] — observation condition

        Returns: [batch, horizon, action_dim] — denoised action chunk
        """
        batch_size = cond.shape[0]
        device = cond.device

        # Determine timesteps to use
        if self.noise_schedule is not None:
            T = self.noise_schedule.n_steps
        else:
            T = 100

        step_size = T // self.n_steps
        timesteps = list(range(0, T, step_size))
        timesteps = timesteps[::-1]  # Reverse: T → 0

        # Start from noise
        x = torch.randn(batch_size, self.noise_schedule.alpha_bar.shape[0] - 1 if self.noise_schedule else 16,
                       denoiser.unet.input_proj.in_channels if hasattr(denoiser, 'unet') else 7,
                       device=device)

        # Fix: get action_dim and horizon from denoiser
        if hasattr(denoiser, 'action_dim'):
            action_dim = denoiser.action_dim
            horizon = denoiser.horizon
        else:
            action_dim = 7
            horizon = 16

        x = torch.randn(batch_size, horizon, action_dim, device=device)

        for i, t in enumerate(timesteps):
            t_tensor = torch.full((batch_size,), t, device=device)

            # Predict noise
            pred_noise = denoiser(x, t_tensor, cond)

            # DDIM step
            if self.noise_schedule is not None:
                alpha_bar = self.noise_schedule.alpha_bar.to(device)
                alpha_bar_t = alpha_bar[t]
                alpha_bar_prev = alpha_bar[timesteps[i + 1]] if i + 1 < len(timesteps) else alpha_bar[0]

                # Predict x_0
                pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)

                # Direction pointing to x_t
                dir_xt = torch.sqrt(1 - alpha_bar_prev) * pred_noise

                # x_{t-1}
                x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt
            else:
                # Simple Euler step
                dt = 1.0 / self.n_steps
                x = x - dt * pred_noise

        return x
