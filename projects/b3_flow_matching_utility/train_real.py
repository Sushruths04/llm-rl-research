"""
projects/b3_flow_matching_utility/train_real.py — Flow matching with real expert trajectories.

Replaces dummy random x_1 with structured PD-controller demonstrations on a
7-DOF point-mass system. Flow matching must now learn a real velocity field
(Gaussian noise → expert actions), giving genuine loss improvement.
"""

import torch
import torch.nn as nn
from pathlib import Path
import argparse

from projects.b3_flow_matching_utility.src.flow_matching import ConditionalFlowMatcher, euler_ode_solve
from projects.b3_flow_matching_utility.train import FlowPolicy


def make_expert_dataset(N: int, action_dim: int, horizon: int, cond_dim: int, device):
    """
    Generate N expert demonstrations from a 7-DOF PD controller on a simple
    point-mass system. Returns (x_1, cond) tensors.

    The controller moves 7 joints from a random start to the origin.
    cond encodes [initial_pos, initial_vel] projected to cond_dim.
    """
    torch.manual_seed(42)
    proj = torch.randn(action_dim * 2, cond_dim) * (action_dim * 2) ** -0.5
    proj = proj.to(device)

    all_x1, all_cond = [], []
    kp, kd, dt = 2.0, 1.0, 0.05

    for _ in range(N):
        pos = torch.randn(action_dim, device=device) * 1.5
        vel = torch.zeros(action_dim, device=device)
        init_state = torch.cat([pos.clone(), vel.clone()])

        actions = []
        for _ in range(horizon):
            action = -kp * pos - kd * vel + 0.05 * torch.randn(action_dim, device=device)
            action = torch.clamp(action, -3.0, 3.0)
            actions.append(action)
            vel = vel + action * dt
            pos = pos + vel * dt

        x1 = torch.stack(actions, dim=0)              # [H, A]
        cond = torch.tanh(init_state @ proj)           # [cond_dim]
        all_x1.append(x1)
        all_cond.append(cond)

    return torch.stack(all_x1), torch.stack(all_cond)  # [N,H,A], [N,cond_dim]


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Flow Matching (REAL data) on {device}")
    print(f"Generating {args.dataset_size} expert demonstrations...")

    model = FlowPolicy(
        action_dim=args.action_dim,
        horizon=args.horizon,
        cond_dim=args.cond_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    flow_matcher = ConditionalFlowMatcher()

    dataset_x1, dataset_cond = make_expert_dataset(
        args.dataset_size, args.action_dim, args.horizon, args.cond_dim, device
    )
    print(f"Dataset: x1 shape={dataset_x1.shape}, cond shape={dataset_cond.shape}")
    print(f"x1 stats: mean={dataset_x1.mean():.4f}, std={dataset_x1.std():.4f}")

    N = dataset_x1.shape[0]
    first_loss, last_loss = None, None

    for epoch in range(args.epochs):
        model.train()

        # Sample random batch from dataset
        idx = torch.randint(0, N, (args.batch_size,))
        x_1 = dataset_x1[idx].to(device)          # [B, H, A] — real expert actions
        cond = dataset_cond[idx].to(device)         # [B, cond_dim] — real state encodings
        x_0 = torch.randn_like(x_1)                # [B, H, A] — Gaussian noise source

        t, x_t, target_velocity = flow_matcher.sample_location_and_conditional_flow(x_0, x_1)

        pred_velocity = model(x_t, t, cond)
        loss = nn.functional.mse_loss(pred_velocity, target_velocity)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if first_loss is None:
            first_loss = loss.item()
        last_loss = loss.item()

        if epoch % 50 == 0:
            print(f"Epoch {epoch:4d}: loss={loss.item():.4f}", flush=True)

        if epoch % 200 == 0 and epoch > 0:
            with torch.no_grad():
                x0_test = torch.randn(1, args.horizon, args.action_dim, device=device)
                cond_test = dataset_cond[:1].to(device)
                x1_pred = euler_ode_solve(model, x0_test, cond_test, n_steps=args.ode_steps)
                print(f"  Inference sample: range=[{x1_pred.min():.3f}, {x1_pred.max():.3f}], "
                      f"mean={x1_pred.mean():.3f}")

    pct = (last_loss - first_loss) / first_loss * 100
    print(f"\nFinal: loss {first_loss:.4f} -> {last_loss:.4f}  ({pct:+.1f}%)")

    ckpt_path = Path(args.ckpt_dir) / "flow_policy_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--cond_dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ode_steps", type=int, default=5)
    parser.add_argument("--dataset_size", type=int, default=1000)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
