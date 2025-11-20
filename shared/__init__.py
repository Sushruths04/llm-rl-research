"""
shared — Shared infrastructure for advanced RL/Agentic AI portfolio.

All flagship projects import from this module:
    from shared import DualLogger, BaseTrainer, load_config, push_ckpt, set_seed

Version: 0.1.0
"""

__version__ = "0.1.0"

from shared.config import load_config, merge_configs
from shared.logging_wb import DualLogger
from shared.trainer import BaseTrainer
from shared.checkpoint_manager import push_ckpt, pull_ckpt, list_ckpts
from shared.seed import set_seed

__all__ = [
    "DualLogger",
    "BaseTrainer",
    "load_config",
    "merge_configs",
    "push_ckpt",
    "pull_ckpt",
    "list_ckpts",
    "set_seed",
]
