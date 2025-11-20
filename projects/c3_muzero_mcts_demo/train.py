"""
projects/c3-muzero/train.py — MuZero training loop.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import argparse

from projects.c3_muzero_mcts_demo.src.mcts import muzero_mcts, softmax


class MuZeroModel(nn.Module):
    """
    MuZero model with representation, dynamics, and prediction networks.

    h(o) -> s_0  (representation)
    g(s, a) -> (r, s')  (dynamics)
    f(s) -> (p, v)  (prediction)
    """

    def __init__(self, obs_dim=64, action_dim=7, state_dim=256, hidden_dim=256):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Representation: h(o) -> s_0
        self.representation = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )

        # Dynamics: g(s, a) -> (r, s')
        self.dynamics = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim + 1),  # s' + r
        )

        # Prediction: f(s) -> (p, v)
        self.prediction_policy = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.prediction_value = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def representation_fn(self, obs):
        return self.representation(obs)

    def dynamics_fn(self, state, action):
        action_tensor = torch.tensor(action, dtype=torch.long, device=state.device)
        action_one_hot = F.one_hot(action_tensor, num_classes=self.action_dim).float()
        if state.dim() == 2:
            action_one_hot = action_one_hot.unsqueeze(0).expand(state.shape[0], -1)
        x = torch.cat([state, action_one_hot], dim=-1)
        out = self.dynamics(x)
        next_state = out[:, :-1]
        reward = out[:, -1:]
        return reward, next_state

    def prediction_fn(self, state):
        policy = self.prediction_policy(state)
        value = self.prediction_value(state)
        return policy, value

    def forward(self, obs):
        """Full forward pass."""
        state = self.representation_fn(obs)
        policy, value = self.prediction_fn(state)
        return policy, value


def train(args):
    """Train MuZero."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MuZero on {device}")

    model = MuZeroModel(
        obs_dim=args.obs_dim,
        action_dim=args.action_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Dummy training loop
    for step in range(args.steps):
        # Generate dummy observations
        obs = torch.randn(args.batch_size, args.obs_dim).to(device)

        # MCTS planning
        policy_targets = []
        value_targets = []

        for i in range(args.batch_size):
            state = model.representation_fn(obs[i:i+1])
            action_probs = muzero_mcts(
                root_state=state,
                representation_fn=model.representation_fn,
                dynamics_fn=model.dynamics_fn,
                prediction_fn=model.prediction_fn,
                num_simulations=args.num_simulations,
                n_actions=args.action_dim,
            )
            policy_targets.append(torch.tensor(action_probs, device=device, dtype=torch.float32))

        policy_targets = torch.stack(policy_targets)

        # Train
        optimizer.zero_grad()
        policy_pred, value_pred = model(obs)

        policy_loss = F.cross_entropy(policy_pred, policy_targets)
        value_loss = F.mse_loss(value_pred.squeeze(), torch.zeros_like(value_pred.squeeze()))
        total_loss = policy_loss + value_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        if step % 100 == 0:
            print(f"Step {step}: total={total_loss.item():.4f}, "
                  f"policy={policy_loss.item():.4f}, value={value_loss.item():.4f}")

    ckpt_path = Path(args.ckpt_dir) / "muzero_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs_dim", type=int, default=64)
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_simulations", type=int, default=50)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
