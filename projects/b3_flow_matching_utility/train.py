"""
projects/b3-pi-zero-flow/train.py — Train flow matching policy.
"""

import torch
import torch.nn as nn
from pathlib import Path
import argparse

from projects.b3_flow_matching_utility.src.flow_matching import ConditionalFlowMatcher, euler_ode_solve


class FlowPolicy(nn.Module):
    """
    Flow matching policy: learns velocity field v_theta(x, t, cond).

    Args:
        action_dim: Action dimension (7)
        horizon: Action chunk length (16)
        cond_dim: Observation condition dimension (256)
    """

    def __init__(self, action_dim=7, horizon=16, cond_dim=256, hidden_dim=512):
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.cond_dim = cond_dim

        time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.network = nn.Sequential(
            nn.Linear(action_dim * horizon + hidden_dim + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim * horizon),
        )
        self.time_embed = time_embed

    def forward(self, x, t, cond):
        """
        x: [batch, horizon, action_dim] — current state
        t: [batch] — timesteps
        cond: [batch, cond_dim] — condition

        Returns: [batch, horizon, action_dim] — predicted velocity
        """
        t_emb = self.time_embed(t.unsqueeze(-1))
        x_flat = x.reshape(x.shape[0], -1)
        inp = torch.cat([x_flat, t_emb, cond], dim=-1)
        v = self.network(inp)
        return v.reshape(x.shape)


def train(args):
    """Train flow matching policy."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Flow Matching Policy on {device}")

    model = FlowPolicy(
        action_dim=args.action_dim,
        horizon=args.horizon,
        cond_dim=args.cond_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    flow_matcher = ConditionalFlowMatcher()

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()

        # Dummy data
        x_0 = torch.randn(args.batch_size, args.horizon, args.action_dim).to(device)
        x_1 = torch.randn(args.batch_size, args.horizon, args.action_dim).to(device)
        cond = torch.randn(args.batch_size, args.cond_dim).to(device)

        t, x_t, target_velocity = flow_matcher.sample_location_and_conditional_flow(x_0, x_1)

        pred_velocity = model(x_t, t, cond)
        loss = nn.functional.mse_loss(pred_velocity, target_velocity)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: loss={loss.item():.4f}")

        # Quick inference test every 500 epochs
        if epoch % 500 == 0 and epoch > 0:
            with torch.no_grad():
                x_0_test = torch.randn(1, args.horizon, args.action_dim).to(device)
                cond_test = torch.randn(1, args.cond_dim).to(device)
                x_1 = euler_ode_solve(model, x_0_test, cond_test, n_steps=args.ode_steps)
                print(f"  Inference: x_1 range=[{x_1.min():.3f}, {x_1.max():.3f}]")

    ckpt_path = Path(args.ckpt_dir) / "flow_policy_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--cond_dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ode_steps", type=int, default=5)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
