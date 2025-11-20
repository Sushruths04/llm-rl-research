"""
projects/c1-dreamerv3-rssm/train.py — DreamerV3 RSSM training script.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
import argparse

from projects.c1_dreamerv3_rssm.src.symlog import symlog, symexp, two_hot_encode, two_hot_decode
from projects.c1_dreamerv3_rssm.src.rssm import RSSM


class DreamerV3(nn.Module):
    """
    DreamerV3 full model.

    Components:
      - Encoder: obs -> feat
      - RSSM: (h, z, a) -> h', z' (dynamics + prior + posterior)
      - Decoder: (h, z) -> obs_recon
      - Reward head: (h, z) -> reward_pred (two-hot)
      - Continue head: (h, z) -> continue_pred (binary)
      - Actor: (h, z) -> action_dist
      - Critic: (h, z) -> value_pred (two-hot)
    """

    def __init__(self, obs_dim=64, action_dim=4, state_dim=4096,
                 stochastic_dim=1024, num_classes=32, class_dim=32):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.stochastic_dim = stochastic_dim
        self.num_classes = num_classes
        self.class_dim = class_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 1024),
            nn.SiLU(),
        )

        # RSSM
        self.rssm = RSSM(state_dim, stochastic_dim, num_classes, class_dim, action_dim)

        latent_dim = num_classes * class_dim

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(state_dim + latent_dim, 512),
            nn.SiLU(),
            nn.Linear(512, obs_dim),
        )

        # Reward head (two-hot, 255 bins)
        self.reward_head = nn.Sequential(
            nn.Linear(state_dim + latent_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 255),
        )

        # Continue head (binary)
        self.continue_head = nn.Sequential(
            nn.Linear(state_dim + latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        # Actor
        self.actor = nn.Sequential(
            nn.Linear(state_dim + latent_dim, 512),
            nn.SiLU(),
            nn.Linear(512, action_dim * 2),  # mean, log_std
        )

        # Critic (two-hot, 255 bins)
        self.critic = nn.Sequential(
            nn.Linear(state_dim + latent_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 255),
        )

    def encode(self, obs):
        return self.encoder(obs)

    def decode(self, h, z):
        z_flat = z.reshape(z.shape[0], -1)
        x = torch.cat([h, z_flat], dim=-1)
        return self.decoder(x)

    def predict_reward(self, h, z):
        z_flat = z.reshape(z.shape[0], -1)
        x = torch.cat([h, z_flat], dim=-1)
        return self.reward_head(x)

    def predict_continue(self, h, z):
        z_flat = z.reshape(z.shape[0], -1)
        x = torch.cat([h, z_flat], dim=-1)
        return self.continue_head(x)

    def get_action(self, h, z):
        z_flat = z.reshape(z.shape[0], -1)
        x = torch.cat([h, z_flat], dim=-1)
        params = self.actor(x)
        mean, log_std = params.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -5, 2)
        return mean, log_std

    def get_value(self, h, z):
        z_flat = z.reshape(z.shape[0], -1)
        x = torch.cat([h, z_flat], dim=-1)
        return self.critic(x)

    def forward(self, obs, actions, rewards, masks):
        """
        Full forward pass for training.

        Args:
            obs: [batch, seq_len, obs_dim]
            actions: [batch, seq_len, action_dim]
            rewards: [batch, seq_len]
            masks: [batch, seq_len] — 1 if episode continues

        Returns:
            losses: dict of component losses
        """
        batch, seq_len = obs.shape[:2]

        # Encode observations
        feats = self.encode(obs.reshape(-1, self.obs_dim))
        feats = feats.reshape(batch, seq_len, -1)

        # RSSM forward
        h = torch.zeros(batch, self.state_dim, device=obs.device)
        losses = {
            "recon_loss": 0.0,
            "reward_loss": 0.0,
            "continue_loss": 0.0,
            "kl_loss": 0.0,
        }

        for t in range(seq_len):
            # Dynamics
            h_next = self.rssm.dynamics(h, z_prev if t > 0 else torch.zeros(batch, self.num_classes, self.class_dim, device=obs.device), actions[:, t])

            # Posterior
            post_logits = self.rssm.posterior(h_next, feats[:, t])
            z, post_dist = self.rssm.sample_z(post_logits)

            # Prior
            prior_logits = self.rssm.prior(h_next)

            # KL loss
            kl = self.rssm.kl_balance(post_logits, prior_logits)
            losses["kl_loss"] = losses["kl_loss"] + kl

            # Reconstruction
            obs_recon = self.decode(h_next, z)
            recon_loss = F.mse_loss(obs_recon, obs[:, t])
            losses["recon_loss"] = losses["recon_loss"] + recon_loss

            # Reward prediction (two-hot)
            reward_logits = self.predict_reward(h_next, z)
            reward_target = two_hot_encode(symlog(rewards[:, t]))
            reward_loss = F.cross_entropy(reward_logits, reward_target)
            losses["reward_loss"] = losses["reward_loss"] + reward_loss

            # Continue prediction
            continue_logits = self.predict_continue(h_next, z)
            continue_loss = F.binary_cross_entropy_with_logits(continue_logits.squeeze(), masks[:, t].float())
            losses["continue_loss"] = losses["continue_loss"] + continue_loss

            h = h_next
            z_prev = z

        # Average losses
        for k in losses:
            losses[k] = losses[k] / seq_len

        return losses


def train(args):
    """Train DreamerV3."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DreamerV3 on {device}")

    model = DreamerV3(
        obs_dim=args.obs_dim,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        stochastic_dim=args.stochastic_dim,
        num_classes=args.num_classes,
        class_dim=args.class_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Dummy data for demonstration
    obs = torch.randn(args.batch_size, args.seq_len, args.obs_dim).to(device)
    actions = torch.randn(args.batch_size, args.seq_len, args.action_dim).to(device)
    rewards = torch.randn(args.batch_size, args.seq_len).to(device)
    masks = torch.ones(args.batch_size, args.seq_len).to(device)

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()

        losses = model(obs, actions, rewards, masks)
        total_loss = sum(losses.values())
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1000.0)
        optimizer.step()
        scheduler.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: total_loss={total_loss.item():.4f}, "
                  f"recon={losses['recon_loss'].item():.4f}, "
                  f"reward={losses['reward_loss'].item():.4f}, "
                  f"kl={losses['kl_loss'].item():.4f}")

    # Save checkpoint
    ckpt_path = Path(args.ckpt_dir) / "dreamerv3_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs_dim", type=int, default=64)
    parser.add_argument("--action_dim", type=int, default=4)
    parser.add_argument("--state_dim", type=int, default=256)
    parser.add_argument("--stochastic_dim", type=int, default=64)
    parser.add_argument("--num_classes", type=int, default=16)
    parser.add_argument("--class_dim", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
