"""
shared/seed.py — Reproducibility utilities.

Seeds all random number generators (Python, NumPy, PyTorch CPU/CUDA)
and configures cuDNN for deterministic execution.

Usage:
    from shared import set_seed
    set_seed(42)
"""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility across all libraries.

    Args:
        seed: Integer seed value.

    This function seeds:
    - Python's built-in random module
    - NumPy's random state
    - PyTorch CPU random state
    - PyTorch CUDA random state (all GPUs)
    - Enables cuDNN deterministic mode
    - Sets PYTHONHASHSEED for hash reproducibility

    Note: Full determinism may reduce performance slightly due to
    disabled cuDNN auto-tuner. For training, this is usually acceptable.
    For benchmarking/evaluation, determinism is critical.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic cuDNN — disables auto-tuner for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
