"""
shared/config.py — YAML config loader with dotted access and merge support.

Provides two main functions:
- load_config(path): loads a YAML file and returns a SimpleNamespace with dotted access
- merge_configs(base, override): deep-merges two config dicts

Usage:
    from shared import load_config, merge_configs

    cfg = load_config("configs/base.yaml")
    print(cfg.training.lr)  # dotted access

    # CLI override
    override = {"training": {"lr": 1e-4}}
    merged = merge_configs(cfg.__dict__, override)
"""

import copy
from types import SimpleNamespace

import yaml


def _convert_value(value):
    """Try to convert string values to appropriate Python types."""
    if isinstance(value, str):
        # Try int
        try:
            return int(value)
        except ValueError:
            pass
        # Try float (including scientific notation)
        try:
            return float(value)
        except ValueError:
            pass
        # Try bool
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
    return value


def _to_namespace(d: dict) -> SimpleNamespace:
    """Recursively convert a dict to SimpleNamespace for dotted access."""
    result = {}
    for key, value in d.items():
        if isinstance(value, dict):
            result[key] = _to_namespace(value)
        elif isinstance(value, list):
            result[key] = [
                _to_namespace(item) if isinstance(item, dict) else _convert_value(item)
                for item in value
            ]
        else:
            result[key] = _convert_value(value)
    return SimpleNamespace(**result)


def load_config(path: str) -> SimpleNamespace:
    """
    Load a YAML config file and return as SimpleNamespace with dotted access.

    Args:
        path: Path to YAML file.

    Returns:
        SimpleNamespace object with dotted attribute access.

    Example:
        cfg = load_config("configs/base.yaml")
        lr = cfg.training.lr  # instead of cfg["training"]["lr"]
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return _to_namespace(raw)


def merge_configs(base: dict, override: dict) -> dict:
    """
    Deep-merge override into base config dict.

    Values in override take precedence. Nested dicts are merged recursively.
    Lists are replaced entirely (not merged element-wise).

    Args:
        base: Base configuration dict.
        override: Override configuration dict.

    Returns:
        New dict with merged values.

    Example:
        base = {"training": {"lr": 1e-3, "batch_size": 32}}
        override = {"training": {"lr": 1e-4}}
        merged = merge_configs(base, override)
        # merged["training"] = {"lr": 1e-4, "batch_size": 32}
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_dotted_override(override_str: str) -> dict:
    """
    Parse a dotted override string like 'training.lr=1e-4' into a nested dict.

    Args:
        override_str: String in format "key.subkey=value".

    Returns:
        Nested dict suitable for merge_configs.

    Example:
        parse_dotted_override("training.lr=1e-4")
        # Returns: {"training": {"lr": 1e-4}}
    """
    keys_str, value = override_str.split("=", 1)
    keys = keys_str.split(".")

    # Try to parse value as int, float, or bool
    try:
        if "." in value or "e" in value.lower():
            value = float(value)
        else:
            value = int(value)
    except ValueError:
        if value.lower() == "true":
            value = True
        elif value.lower() == "false":
            value = False

    result = {}
    current = result
    for key in keys[:-1]:
        current[key] = {}
        current = current[key]
    current[keys[-1]] = value
    return result
