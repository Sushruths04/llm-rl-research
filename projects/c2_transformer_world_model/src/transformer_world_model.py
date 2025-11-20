"""
projects/c2-transformer-world-model/src/transformer_world_model.py — Transformer-based world model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class TransformerWorldModel(nn.Module):
    """
    Transformer-based world model.

    Predicts next observation and reward given history:
    (o_1, a_1, r_1, ..., o_t, a_t) -> (o_{t+1}, r_{t+1})

    Uses separate observation and reward heads.
    """

    def __init__(self, obs_dim=64, action_dim=4, reward_dim=1,
                 embed_dim=512, n_heads=8, n_layers=6, max_seq_len=512,
                 dropout=0.1):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim

        # Embeddings
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.action_embed = nn.Embedding(action_dim, embed_dim)
        self.reward_embed = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # Positional encoding
        self.pos_embed = nn.Parameter(torch.randn(max_seq_len, embed_dim) * 0.02)

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Heads
        self.obs_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, obs_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, reward_dim),
        )

    def forward(self, obs, actions, rewards, mask=None):
        """
        Predict next observation and reward.

        Args:
            obs: [batch, seq_len, obs_dim] — observations
            actions: [batch, seq_len] — discrete actions
            rewards: [batch, seq_len, 1] — rewards
            mask: [batch, seq_len] — valid mask (1=valid, 0=padding)

        Returns:
            pred_obs: [batch, seq_len, obs_dim]
            pred_reward: [batch, seq_len, 1]
        """
        batch, seq_len = obs.shape[:2]

        # Embed inputs
        obs_emb = self.obs_encoder(obs)
        act_emb = self.action_embed(actions)
        rew_emb = self.reward_embed(rewards)

        # Interleave: [obs_0, act_0, rew_0, obs_1, act_1, rew_1, ...]
        x = torch.stack([obs_emb, act_emb, rew_emb], dim=2)
        x = rearrange(x, 'b s t d -> b (s t) d')

        # Add positional encoding
        pos_len = x.shape[1]
        x = x + self.pos_embed[:pos_len]

        # Create mask for interleaved sequence
        if mask is not None:
            mask = rearrange(mask.repeat_interleave(3, dim=1), 'b l -> b l')
            src_key_padding_mask = ~mask.bool()
        else:
            src_key_padding_mask = None

        # Causal mask to prevent future-token leakage
        seq_len = x.shape[1]
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float('-inf'), device=x.device),
            diagonal=1,
        )

        # Transformer
        h = self.transformer(x, mask=causal_mask, src_key_padding_mask=src_key_padding_mask)

        # Extract observation and reward predictions
        # obs at positions 0, 3, 6, ...; reward at positions 2, 5, 8, ...
        obs_pred = self.obs_head(h[:, 0::3])
        rew_pred = self.reward_head(h[:, 2::3])

        return obs_pred, rew_pred

    def predict_next(self, obs_history, action_history, reward_history):
        """
        Predict next observation and reward given history.

        Args:
            obs_history: [batch, seq_len, obs_dim]
            action_history: [batch, seq_len]
            reward_history: [batch, seq_len, 1]

        Returns:
            next_obs: [batch, obs_dim]
            next_reward: [batch, 1]
        """
        pred_obs, pred_reward = self.forward(obs_history, action_history, reward_history)
        return pred_obs[:, -1], pred_reward[:, -1]


class GPTWorldModel(nn.Module):
    """
    GPT-style autoregressive world model.

    Predicts next tokens in sequence: [obs, action, reward] -> next_obs
    """

    def __init__(self, vocab_size=256, obs_tokens=16, action_tokens=4,
                 embed_dim=512, n_heads=8, n_layers=6, max_seq_len=256):
        super().__init__()
        self.vocab_size = vocab_size
        self.obs_tokens = obs_tokens

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(max_seq_len, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, tokens):
        """
        Args:
            tokens: [batch, seq_len] — tokenized observations/actions/rewards

        Returns:
            logits: [batch, seq_len, vocab_size]
        """
        seq_len = tokens.shape[1]
        h = self.token_embed(tokens) + self.pos_embed[:seq_len]
        h = self.transformer(h)
        return self.head(h)
