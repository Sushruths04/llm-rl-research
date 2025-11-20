"""
projects/c1-dreamerv3-full/src/rssm.py — Categorical RSSM with GRU dynamics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RSSM(nn.Module):
    """
    Recurrent State Space Model with categorical latents.

    Prior: p(z_{t+1} | h_{t+1})
    Posterior: q(z_t | h_t, feat_t)
    Dynamics: h_{t+1} = GRU(h_t, z_t, a_t)
    """

    def __init__(self, state_dim=4096, stochastic_dim=1024,
                 num_classes=32, class_dim=32, action_dim=4):
        super().__init__()
        self.state_dim = state_dim
        self.stochastic_dim = stochastic_dim
        self.num_classes = num_classes
        self.class_dim = class_dim

        # GRU dynamics: (h, z_flat, a) -> h_next
        self.gru = nn.GRUCell(num_classes * class_dim + action_dim, state_dim)

        # Prior: h -> z distribution
        self.prior_net = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.SiLU(),
            nn.Linear(state_dim, num_classes * class_dim),
        )

        # Posterior: (h, feat) -> z distribution
        self.posterior_net = nn.Sequential(
            nn.Linear(state_dim + 1024, state_dim),  # 1024 = encoder feature dim
            nn.SiLU(),
            nn.Linear(state_dim, num_classes * class_dim),
        )

    def prior(self, h):
        """p(z|h) — used during imagination."""
        logits = self.prior_net(h)
        return logits.reshape(-1, self.num_classes, self.class_dim)

    def posterior(self, h, feat):
        """q(z|h,feat) — used during training."""
        x = torch.cat([h, feat], dim=-1)
        logits = self.posterior_net(x)
        return logits.reshape(-1, self.num_classes, self.class_dim)

    def dynamics(self, h, z, a):
        """GRU: (h, z, a) -> h_next."""
        z_flat = z.reshape(z.shape[0], -1)
        x = torch.cat([z_flat, a], dim=-1)
        return self.gru(x, h)

    def sample_z(self, logits):
        """Sample from categorical with straight-through estimator."""
        dist = CategoricalDist(logits)
        z_hard = dist.sample()
        z_soft = F.softmax(logits, dim=-1)
        z = z_soft + (z_hard - z_soft).detach()
        return z, dist

    def kl_balance(self, post_logits, prior_logits, free_bits=1.0, balance=0.5):
        """
        KL with free bits and balancing.

        L_dyn = max(free_bits, KL(stop_grad(post) || prior))
        L_rep = max(free_bits, KL(post || stop_grad(prior)))
        L_KL = balance * L_dyn + (1 - balance) * L_rep
        """
        log_q = F.log_softmax(post_logits, dim=-1)
        log_p = F.log_softmax(prior_logits, dim=-1)
        q = F.softmax(post_logits, dim=-1)

        kl_dyn = (q.detach() * (log_q.detach() - log_p)).sum(-1)
        kl_rep = (q * (log_q - log_p.detach())).sum(-1)

        kl_dyn = torch.clamp(kl_dyn, min=free_bits).mean()
        kl_rep = torch.clamp(kl_rep, min=free_bits).mean()

        return balance * kl_dyn + (1 - balance) * kl_rep


class CategoricalDist:
    """Categorical distribution for straight-through estimator."""

    def __init__(self, logits):
        self.logits = logits

    def detach(self):
        return CategoricalDist(self.logits.detach())

    def sample(self):
        """Sample one-hot vector."""
        shape = self.logits.shape
        flat_logits = self.logits.reshape(-1, self.logits.shape[-1])
        dist = torch.distributions.Categorical(logits=flat_logits)
        samples = dist.sample()
        return F.one_hot(samples, num_classes=flat_logits.shape[-1]).reshape(shape)

    def entropy(self):
        flat_logits = self.logits.reshape(-1, self.logits.shape[-1])
        dist = torch.distributions.Categorical(logits=flat_logits)
        return dist.entropy().reshape(self.logits.shape[:-1])
