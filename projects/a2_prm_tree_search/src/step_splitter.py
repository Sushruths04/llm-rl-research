"""Split reasoning chains into steps by double-newlines or step markers."""

import re
from typing import Optional


def split_by_newlines(text: str, min_length: int = 10) -> list[str]:
    """Split reasoning chain on double newlines, filtering very short segments."""
    raw_steps = re.split(r"\n\s*\n", text)
    steps = [s.strip() for s in raw_steps if len(s.strip()) >= min_length]

    return steps


def split_by_step_markers(text: str) -> list[str]:
    """Split reasoning chain on 'Step N:' markers."""
    pattern = r"(?=(?:^|\n)(?:#\s*)*Step\s*\d+[\s:.])"
    parts = re.split(pattern, text, flags=re.MULTILINE)

    steps = [s.strip() for s in parts if s.strip()]
    return steps


def split_reasoning_chain(
    text: str,
    method: str = "auto",
    min_length: int = 10,
) -> list[str]:
    """Split a reasoning chain into steps; auto tries markers first, falls back to newlines."""
    if method == "newlines":
        return split_by_newlines(text, min_length)
    elif method == "markers":
        return split_by_step_markers(text)
    else:
        steps = split_by_step_markers(text)
        if len(steps) >= 2:
            return steps
        return split_by_newlines(text, min_length)


def build_partial_chains(steps: list[str]) -> list[str]:
    """Build cumulative partial chains from steps: chain[i] = steps[0..i] joined."""
    partials = []
    current = ""
    for step in steps:
        if current:
            current += "\n\n" + step
        else:
            current = step
        partials.append(current)
    return partials


def extract_step_labels(text: str, steps: list[str]) -> Optional[list[int]]:
    """Extract step-level labels from Math-Shepherd \\n\\n+/- format; returns None if absent."""
    if "\n\n+" not in text and "\n\n-" not in text:
        return None

    labels = []
    for step in steps:
        idx = text.find(step)
        if idx == -1:
            labels.append(0)  # Unknown, default to bad
            continue

        after_step = text[idx + len(step):].strip()
        if after_step.startswith("+"):
            labels.append(1)
        elif after_step.startswith("-"):
            labels.append(0)
        else:
            labels.append(0)  # Unknown

    return labels
