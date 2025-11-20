"""
projects/c1-dreamerv3-full/src/symlog.py — Symlog transform and two-hot encoding.
"""

import torch


def symlog(x):
    """symlog(x) = sign(x) * log(|x| + 1)"""
    return torch.sign(x) * torch.log(torch.abs(x) + 1)


def symexp(x):
    """symexp(x) = sign(x) * (exp(|x|) - 1)"""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


def two_hot_encode(values, n_bins=255, low=-20.0, high=20.0):
    """
    Encode values as two-hot distributions.

    values: [batch] — scalar values in symlog space
    n_bins: Number of bins (255)
    low: Minimum bin center
    high: Maximum bin center

    Returns: [batch, n_bins] — two-hot encoded distributions
    """
    # Create bin centers (symlog-spaced)
    bin_centers = torch.linspace(low, high, n_bins, device=values.device)

    # Find which bins each value falls between
    indices = torch.searchsorted(bin_centers, values)
    indices = torch.clamp(indices, 1, n_bins - 1)

    left = bin_centers[indices - 1]
    right = bin_centers[indices]

    # Interpolation weight
    w = (values - left) / (right - left + 1e-8)
    w = torch.clamp(w, 0, 1)

    # Create two-hot distribution
    batch_size = values.shape[0]
    two_hot = torch.zeros(batch_size, n_bins, device=values.device)
    two_hot.scatter_(1, (indices - 1).unsqueeze(1), (1 - w).unsqueeze(1))
    two_hot.scatter_(1, indices.unsqueeze(1), w.unsqueeze(1))

    return two_hot


def two_hot_decode(probs, n_bins=255, low=-20.0, high=20.0):
    """
    Decode two-hot distribution back to scalar value.

    probs: [batch, n_bins] — probability distribution
    Returns: [batch] — decoded values
    """
    bin_centers = torch.linspace(low, high, n_bins, device=probs.device)
    return (probs * bin_centers).sum(dim=-1)
