"""
projects/d2-web-agent/train.py — Train web agent with PPO.
"""

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import argparse

from projects.d2_web_agent_toy.src.web_env import WebEnvironment, WebPage


def encode_obs(obs_text: str, dim: int) -> torch.Tensor:
    """Deterministic, lightweight encoding: bag-of-words hashed to fixed dim.

    Identical obs -> identical vector, so the policy can actually condition on
    state. No external embedding model needed for the smoke env.
    """
    v = torch.zeros(dim)
    for tok in obs_text.lower().split():
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim
        v[h] += 1.0
    n = v.norm()
    if n > 0:
        v = v / n
    return v.unsqueeze(0)


def action_id_to_str(action_id: int, env: WebEnvironment, goal: str) -> str:
    """Map integer action -> env action string. Action 0 = correct finish."""
    cur = env.current_page
    links = cur.links if cur is not None else []
    pages = list(env.pages.keys())
    table = [
        f"finish[{goal}]",                                       # 0: winning action
        "finish[wrong]",                                         # 1: losing finish
        f"click[{links[0]}]" if links else "click[none]",        # 2: navigate
        f"goto[{pages[0]}]" if pages else "goto[none]",          # 3: navigate
        "submit[none]",                                          # 4: no-op
    ]
    return table[action_id % len(table)]


class WebAgent(nn.Module):
    """
    Web agent with policy and value heads.

    Input: text observation (encoded)
    Output: action distribution + value
    """

    def __init__(self, obs_dim=512, action_dim=10, hidden_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs):
        h = self.encoder(obs)
        policy = self.policy_head(h)
        value = self.value_head(h)
        return policy, value


def train(args):
    """Train web agent with PPO."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Web Agent with PPO on {device}")

    # Create dummy web environment
    pages = {
        "https://example.com": WebPage(
            url="https://example.com",
            title="Example Domain",
            content="This is an example domain.",
            links=["https://example.com/about", "https://example.com/contact"],
            forms=[],
        ),
        "https://example.com/about": WebPage(
            url="https://example.com/about",
            title="About",
            content="About this example domain.",
            links=["https://example.com"],
            forms=[],
        ),
    }

    goal = "find information about the domain"
    env = WebEnvironment(pages, goal=goal)

    model = WebAgent(
        obs_dim=args.obs_dim,
        action_dim=args.action_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    reward_history = []
    for episode in range(args.episodes):
        obs = env.reset()
        obs_vec = encode_obs(obs, args.obs_dim).to(device)

        obs_list = []
        action_list = []
        rewards = []

        done = False
        while not done:
            policy, value = model(obs_vec)
            dist = torch.distributions.Categorical(logits=policy)
            action = dist.sample()

            obs_list.append(obs_vec)
            action_list.append(action)

            action_str = action_id_to_str(action.item(), env, goal)
            next_obs, reward, done, info = env.step(action_str)

            rewards.append(reward)
            obs_vec = encode_obs(next_obs, args.obs_dim).to(device)

        # Collect trajectory data
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + args.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, device=device)

        if len(obs_list) == 0:
            continue

        for _ in range(args.ppo_epochs):
            # Recompute log_probs and values from stored observations
            all_obs = torch.cat(obs_list)
            policy, value = model(all_obs)
            dist = torch.distributions.Categorical(logits=policy)
            log_probs = dist.log_prob(torch.cat(action_list))
            values = value.squeeze(-1)

            old_log_probs = log_probs.detach()
            advantages = returns - values.detach()

            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, returns)
            loss = policy_loss + 0.5 * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

        reward_history.append(sum(rewards))
        if episode % 50 == 0:
            recent = reward_history[-50:]
            avg = sum(recent) / len(recent)
            print(f"Episode {episode}: reward={sum(rewards):.2f}, "
                  f"avg50={avg:.2f}, policy_loss={policy_loss.item():.4f}")

    ckpt_path = Path(args.ckpt_dir) / "web_agent_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs_dim", type=int, default=512)
    parser.add_argument("--action_dim", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
