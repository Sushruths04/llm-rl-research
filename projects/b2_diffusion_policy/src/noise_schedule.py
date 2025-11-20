"""
projects/b2-diffusion-policy/src/noise_schedule.py — Squared cosine noise schedule.
"""

import torch
import torch.nn as nn
import math


class CosineNoiseSchedule:
    """
    Squared cosine noise schedule (DDPM).

    alpha_bar_t = cos((t/T + s) / (1 + s) * pi/2)^2
    """

    def __init__(self, n_steps=100, s=0.008):
        self.n_steps = n_steps
        self.s = s

        # Precompute alpha_bar
        t = torch.linspace(0, n_steps, n_steps + 1) / n_steps
        alpha_bar = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]  # Normalize

        self.alpha_bar = alpha_bar
        self.alpha = alpha_bar[1:] / alpha_bar[:-1]
        self.beta = 1 - self.alpha

    def add_noise(self, x_0, noise, t):
        """
        Add noise to clean data.

        x_0: [batch, ...] — clean data
        noise: [batch, ...] — noise sample
        t: [batch] — timesteps

        Returns: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        """
        alpha_bar = self.alpha_bar.to(x_0.device)
        alpha_bar_t = alpha_bar[t].view(-1, *([1] * (x_0.dim() - 1)))
        return torch.sqrt(alpha_bar_t) * x_0 + torch.sqrt(1 - alpha_bar_t) * noise
