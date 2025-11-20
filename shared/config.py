"""YAML config loader with dotted attribute access and deep-merge support."""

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
    """Load a YAML config file and return as SimpleNamespace with dotted access."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return _to_namespace(raw)


def merge_configs(base: dict, override: dict) -> dict:
    """Deep-merge override into base; nested dicts merged recursively, lists replaced."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_dotted_override(override_str: str) -> dict:
    """Parse 'key.subkey=value' into a nested dict for merge_configs."""
    keys_str, value = override_str.split("=", 1)
    keys = keys_str.split(".")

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
