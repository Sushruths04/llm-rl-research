"""
projects/c2-transformer-world-model/train.py — Train transformer world model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import argparse

from projects.c2_transformer_world_model.src.transformer_world_model import TransformerWorldModel


def train(args):
    """Train transformer world model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Transformer World Model on {device}")

    model = TransformerWorldModel(
        obs_dim=args.obs_dim,
        action_dim=args.action_dim,
        embed_dim=args.embed_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Dummy data
    obs = torch.randn(32, 64, args.obs_dim).to(device)
    actions = torch.randint(0, args.action_dim, (32, 64)).to(device)
    rewards = torch.randn(32, 64, 1).to(device)

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()

        pred_obs, pred_reward = model(obs, actions, rewards)

        obs_loss = F.mse_loss(pred_obs, obs)
        reward_loss = F.mse_loss(pred_reward, rewards)
        total_loss = obs_loss + reward_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: total={total_loss.item():.4f}, "
                  f"obs={obs_loss.item():.4f}, reward={reward_loss.item():.4f}")

    ckpt_path = Path(args.ckpt_dir) / "transformer_wm_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs_dim", type=int, default=64)
    parser.add_argument("--action_dim", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
