"""
projects/b2-diffusion-policy/src/unet1d.py — 1D temporal UNet denoiser.

Architecture:
  Input: noisy action [B, T=16, 7]
  Down: 3 residual blocks with FiLM conditioning
  Mid: 2 blocks
  Up: 3 blocks with skip connections
  Output: predicted noise [B, T=16, 7]
"""

import torch
import torch.nn as nn
import math


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding."""

    def __init__(self, dim=256):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t):
        """
        t: [batch] — timesteps
        Returns: [batch, dim]
        """
        device = t.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        return self.mlp(embeddings)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation."""

    def __init__(self, cond_dim, feature_dim):
        super().__init__()
        self.scale = nn.Linear(cond_dim, feature_dim)
        self.shift = nn.Linear(cond_dim, feature_dim)

    def forward(self, x, cond):
        """
        x: [batch, seq, feature_dim]
        cond: [batch, cond_dim]
        """
        scale = self.scale(cond).unsqueeze(1)  # [batch, 1, feature_dim]
        shift = self.shift(cond).unsqueeze(1)
        return x * (1 + scale) + shift


class ResidualBlock1D(nn.Module):
    """1D residual block with FiLM conditioning."""

    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.film = FiLM(cond_dim, out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm2 = nn.GroupNorm(8, out_channels)

        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.activation = nn.SiLU()

    def forward(self, x, cond):
        """
        x: [batch, channels, seq_len]
        cond: [batch, cond_dim]
        """
        h = self.conv1(x)
        h = self.norm1(h)
        h = h.transpose(1, 2)  # [batch, seq, channels] for FiLM
        h = self.film(h, cond)
        h = h.transpose(1, 2)  # back to [batch, channels, seq]
        h = self.activation(h)
        h = self.conv2(h)
        h = self.norm2(h)
        return self.activation(h + self.skip(x))


class UNet1D(nn.Module):
    """1D temporal UNet for diffusion policy."""

    def __init__(self, action_dim=7, cond_dim=256, time_dim=256,
                 channels=(256, 512, 1024), kernel_size=3):
        super().__init__()
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)

        # Input projection
        self.input_proj = nn.Conv1d(action_dim, channels[0], 1)

        # Down blocks
        self.down_blocks = nn.ModuleList()
        for i, (in_ch, out_ch) in enumerate(zip(channels, channels[1:])):
            self.down_blocks.append(ResidualBlock1D(in_ch, out_ch, time_dim, kernel_size))

        # Mid blocks
        self.mid_blocks = nn.ModuleList([
            ResidualBlock1D(channels[-1], channels[-1], time_dim, kernel_size),
            ResidualBlock1D(channels[-1], channels[-1], time_dim, kernel_size),
        ])

        # Up blocks
        self.up_blocks = nn.ModuleList()
        for i, (in_ch, out_ch) in enumerate(zip(reversed(channels[1:]), reversed(channels[:-1]))):
            self.up_blocks.append(ResidualBlock1D(in_ch * 2, out_ch, time_dim, kernel_size))

        # Output
        self.output = nn.Conv1d(channels[0], action_dim, 1)

    def forward(self, x, t, cond):
        """
        x: [batch, seq_len, action_dim] — noisy actions
        t: [batch] — timesteps
        cond: [batch, cond_dim] — observation condition

        Returns: [batch, seq_len, action_dim] — predicted noise
        """
        # Transpose to [batch, channels, seq]
        x = x.transpose(1, 2)  # [batch, action_dim, seq_len]
        x = self.input_proj(x)

        # Time embedding
        t_emb = self.time_embedding(t)

        # Down
        skips = []
        for block in self.down_blocks:
            x = block(x, t_emb)
            skips.append(x)
            x = nn.functional.avg_pool1d(x, 2)  # Downsample

        # Mid
        for block in self.mid_blocks:
            x = block(x, t_emb)

        # Up
        for i, block in enumerate(self.up_blocks):
            x = nn.functional.interpolate(x, scale_factor=2, mode="nearest")
            if i < len(skips):
                x = torch.cat([x, skips[-(i + 1)]], dim=1)
            x = block(x, t_emb)

        # Output
        x = self.output(x)
        return x.transpose(1, 2)  # [batch, seq_len, action_dim]
