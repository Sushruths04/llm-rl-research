"""
projects/b1-openvla-mini/src/vla_model.py — Vision-Language-Action model.

Architecture:
- Frozen DINOv2 vision encoder → 256 patch tokens × 768
- Frozen Qwen text embeddings → ≤32 text tokens → projected to 768
- Robot state → MLP → 1 state token × 768
- Cross-attention transformer (3 layers, 8 heads, 768 dim, trainable ~30M)
- Discrete action head: 8 steps × 7 dims × 256 bins
"""

import torch
import torch.nn as nn


class CrossAttentionTransformer(nn.Module):
    """Cross-attention transformer for VLA fusion."""

    def __init__(self, dim=768, n_heads=8, n_layers=3, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=n_heads, dim_feedforward=dim * 4,
                dropout=dropout, batch_first=True,
            )
            for _ in range(n_layers)
        ])
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class DiscreteActionHead(nn.Module):
    """Discrete action head: predicts action bins."""

    def __init__(self, dim=768, action_dim=7, n_bins=256, chunk_size=8):
        super().__init__()
        self.action_dim = action_dim
        self.n_bins = n_bins
        self.chunk_size = chunk_size
        self.head = nn.Linear(dim, chunk_size * action_dim * n_bins)

    def forward(self, x):
        """
        x: [batch, dim]
        Returns: [batch, chunk_size, action_dim, n_bins]
        """
        logits = self.head(x)
        return logits.view(-1, self.chunk_size, self.action_dim, self.n_bins)


class RegressionActionHead(nn.Module):
    """Regression action head: predicts continuous actions."""

    def __init__(self, dim=768, action_dim=7, chunk_size=8):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, chunk_size * action_dim),
        )
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    def forward(self, x):
        """
        x: [batch, dim]
        Returns: [batch, chunk_size, action_dim]
        """
        actions = self.head(x)
        return actions.view(-1, self.chunk_size, self.action_dim)


class VLAModel(nn.Module):
    """
    Vision-Language-Action model.

    Args:
        vision_dim: DINOv2 output dim (768)
        text_dim: Qwen embedding dim (896)
        fusion_dim: Cross-attention dim (768)
        n_fusion_layers: Number of cross-attention layers (3)
        n_heads: Number of attention heads (8)
        action_dim: Robot action dimension (7)
        n_bins: Number of discrete action bins (256)
        chunk_size: Action chunk size (8)
        action_head_type: "discrete" or "regression"
    """

    def __init__(
        self,
        vision_dim=768,
        text_dim=896,
        fusion_dim=768,
        n_fusion_layers=3,
        n_heads=8,
        action_dim=7,
        n_bins=256,
        chunk_size=8,
        action_head_type="discrete",
    ):
        super().__init__()

        # Text projection: Qwen embeddings → fusion dim
        self.text_proj = nn.Linear(text_dim, fusion_dim)

        # State projection: 7-dim robot state → fusion dim
        self.state_proj = nn.Sequential(
            nn.Linear(action_dim, fusion_dim),
            nn.SiLU(),
            nn.Linear(fusion_dim, fusion_dim),
        )

        # Cross-attention transformer
        self.fusion = CrossAttentionTransformer(
            dim=fusion_dim, n_heads=n_heads, n_layers=n_fusion_layers,
        )

        # [CLS] token for pooling
        self.cls_token = nn.Parameter(torch.randn(1, 1, fusion_dim))

        # Action head
        if action_head_type == "discrete":
            self.action_head = DiscreteActionHead(
                dim=fusion_dim, action_dim=action_dim,
                n_bins=n_bins, chunk_size=chunk_size,
            )
        else:
            self.action_head = RegressionActionHead(
                dim=fusion_dim, action_dim=action_dim, chunk_size=chunk_size,
            )

        self.fusion_dim = fusion_dim
        self.action_head_type = action_head_type

    def forward(self, vision_tokens, text_tokens, state):
        """
        vision_tokens: [batch, 256, 768] — DINOv2 patch embeddings
        text_tokens: [batch, n_text, 896] — Qwen text embeddings
        state: [batch, 7] — Robot state

        Returns:
            Discrete: [batch, 8, 7, 256] — action logits
            Regression: [batch, 8, 7] — continuous actions
        """
        batch_size = vision_tokens.shape[0]

        # Project text tokens
        text_proj = self.text_proj(text_tokens)  # [batch, n_text, 768]

        # Project state
        state_token = self.state_proj(state).unsqueeze(1)  # [batch, 1, 768]

        # Concatenate: [CLS] + vision + text + state
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        fused = torch.cat([cls_tokens, vision_tokens, text_proj, state_token], dim=1)

        # Cross-attention
        fused = self.fusion(fused)

        # Pool using CLS token
        pooled = fused[:, 0, :]  # [batch, 768]

        # Action head
        actions = self.action_head(pooled)
        return actions

    def count_trainable_params(self):
        """Count trainable parameters (vision and text are frozen)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
