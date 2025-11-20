"""
projects/b2-diffusion-policy/train.py — Train diffusion policy.
"""

import torch
import torch.nn as nn
from pathlib import Path
import argparse

from projects.b2_diffusion_policy.src.diffusion_policy import DiffusionPolicy


def train(args):
    """Train diffusion policy."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Diffusion Policy on {device}")

    model = DiffusionPolicy(
        action_dim=args.action_dim,
        horizon=args.horizon,
        cond_dim=args.cond_dim,
        n_diffusion_steps=args.n_diffusion_steps,
        n_inference_steps=args.n_inference_steps,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()

        # Dummy data
        actions = torch.randn(args.batch_size, args.horizon, args.action_dim).to(device)
        cond = torch.randn(args.batch_size, args.cond_dim).to(device)

        loss = model.training_loss(actions, cond)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: loss={loss.item():.4f}")

        model.update_ema()

    ckpt_path = Path(args.ckpt_dir) / "diffusion_policy_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--cond_dim", type=int, default=128)
    parser.add_argument("--n_diffusion_steps", type=int, default=50)
    parser.add_argument("--n_inference_steps", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
