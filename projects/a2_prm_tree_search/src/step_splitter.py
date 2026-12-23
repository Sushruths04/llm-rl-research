"""
projects/a2-prm-tree-search/src/step_splitter.py — Split reasoning chains into steps.

Splits a generation into individual reasoning steps based on markers:
- Double newlines (\n\n)
- Step markers (Step 1:, Step 2:, etc.)

Usage:
    from projects.a2_prm_tree_search.src.step_splitter import (
        split_by_newlines, split_by_step_markers, split_reasoning_chain
    )

    steps = split_reasoning_chain("First, we note that...\n\nThen, we compute...\n\nTherefore, \\boxed{42}")
    # Returns: ["First, we note that...", "Then, we compute...", "Therefore, \\boxed{42}"]
"""

import re
from typing import Optional


def split_by_newlines(text: str, min_length: int = 10) -> list[str]:
    """
    Split reasoning chain on double newlines.

    Args:
        text: Full reasoning chain text.
        min_length: Minimum character length for a step (filters noise).

    Returns:
        List of step strings.
    """
    # Split on double newlines (or more)
    raw_steps = re.split(r"\n\s*\n", text)

    # Filter very short steps (likely noise)
    steps = [s.strip() for s in raw_steps if len(s.strip()) >= min_length]

    return steps


def split_by_step_markers(text: str) -> list[str]:
    """
    Split reasoning chain on step markers like "Step 1:", "Step 2:", etc.

    Args:
        text: Full reasoning chain text.

    Returns:
        List of step strings.
    """
    # Match patterns like "Step 1:", "Step 2:", "## Step 1", etc.
    pattern = r"(?=(?:^|\n)(?:#\s*)*Step\s*\d+[\s:.])"
    parts = re.split(pattern, text, flags=re.MULTILINE)

    steps = [s.strip() for s in parts if s.strip()]
    return steps


def split_reasoning_chain(
    text: str,
    method: str = "auto",
    min_length: int = 10,
) -> list[str]:
    """
    Split a reasoning chain into individual steps.

    Strips Math-Shepherd +/- markers from step text so the model learns
    reasoning quality, not marker detection.

    Args:
        text: Full reasoning chain text.
        method: Splitting method — "newlines", "markers", or "auto".
        min_length: Minimum character length for a step.

    Returns:
        List of step strings (markers stripped).
    """
    if method == "newlines":
        steps = split_by_newlines(text, min_length)
    elif method == "markers":
        steps = split_by_step_markers(text)
    else:
        steps = split_by_step_markers(text)
        if len(steps) < 2:
            steps = split_by_newlines(text, min_length)

    return [clean_step_markers(s) for s in steps]


def clean_step_markers(step: str) -> str:
    """
    Strip trailing Math-Shepherd markers (\\n\\n+, \\n\\n-, +, -) from a step.

    Args:
        step: Raw step string potentially ending with a marker.

    Returns:
        Clean step string without markers.
    """
    # Strip trailing whitespace/newlines with + or - markers
    step = re.sub(r'\s*\+\s*$', '', step)
    step = re.sub(r'\s*-\s*$', '', step)
    return step.strip()


def build_partial_chains(steps: list[str], clean: bool = True) -> list[str]:
    """
    Build partial reasoning chains from steps.

    For step i, the partial chain is steps[0] + steps[1] + ... + steps[i].

    Args:
        steps: List of individual step strings.
        clean: If True, strip + / - markers from each step.

    Returns:
        List of partial chain strings (cumulative).
    """
    partials = []
    current = ""
    for step in steps:
        if clean:
            step = clean_step_markers(step)
        if current:
            current += "\n\n" + step
        else:
            current = step
        partials.append(current)
    return partials


def extract_step_labels(text: str, steps: list[str]) -> Optional[list[int]]:
    """
    Extract step-level labels from Math-Shepherd format.

    Math-Shepherd uses \n\n+ and \n\n- markers after each step.

    Args:
        text: Original text with labels.
        steps: List of step strings (without labels).

    Returns:
        List of labels: 1 for good step, 0 for bad step.
        Returns None if no labels found.
    """
    # Check for Math-Shepherd format: \n\n+ or \n\n-
    if "\n\n+" not in text and "\n\n-" not in text:
        return None

    labels = []
    for step in steps:
        # Find the step in the original text and check what follows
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
