"""
projects/a1-r1-zero-mini/src/reward.py — Verifiable reward function for math reasoning.

Implements:
- extract_boxed(): Extract answer from \boxed{} with nested brace support
- normalize_answer(): Canonicalize answers for comparison
- compute_reward(): Full reward computation with format bonus

Reward scheme:
- 1.0 if normalized extracted answer matches normalized gold answer
- 0.1 format bonus if \boxed{} exists but doesn't match (anti-mode-collapse)
- 0.0 otherwise

Usage:
    from projects.a1_r1_zero_mini.src.reward import compute_reward

    reward = compute_reward(
        generation="Let me think... \\boxed{42}",
        gold_answer="42",
        format_bonus=0.1,
    )
    # Returns: 1.0
"""

import re
from typing import Optional


def extract_boxed(text: str) -> Optional[str]:
    """
    Extract the content of the last \\boxed{} in the text.

    Handles nested braces: \\boxed{\\frac{1}{2}}
    Handles multiple boxes: returns the last one (final answer convention).

    Args:
        text: Model generation text.

    Returns:
        Extracted answer string, or None if no \\boxed{} found.
    """
    # Find all \boxed{...} occurrences, handling nested braces
    # Pattern: \boxed{ followed by content that may contain nested { } pairs
    pattern = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
    matches = re.findall(pattern, text)

    if not matches:
        return None

    # Return the last match (convention: final answer is last boxed)
    return matches[-1].strip()


def normalize_fraction(expr: str) -> str:
    """
    Normalize LaTeX fractions: \\frac{a}{b} -> a/b.

    Args:
        expr: LaTeX expression string.

    Returns:
        Normalized expression with fractions as a/b.
    """
    # Replace \frac{a}{b} with a/b
    frac_pattern = r"\\frac\{([^{}]*)\}\{([^{}]*)\}"
    result = re.sub(frac_pattern, r"\1/\2", expr)
    return result


def normalize_answer(answer: str) -> str:
    """
    Normalize an answer string for comparison.

    Operations:
    1. Strip whitespace
    2. Convert \frac{a}{b} to a/b (handles nested \text{})
    3. Strip \text{} wrappers
    4. Normalize spaces
    5. Lowercase
    6. Remove trailing zeros in decimals (42.0 -> 42)
    7. Remove dollar signs (common in MATH dataset)

    Args:
        answer: Answer string (extracted from \boxed{} or gold).

    Returns:
        Normalized answer string.
    """
    if answer is None:
        return ""

    # Strip whitespace
    result = answer.strip()

    # Strip \text{} wrappers first (handles nested cases)
    result = re.sub(r"\\text\{([^{}]*)\}", r"\1", result)

    # Normalize fractions (after stripping \text{})
    result = normalize_fraction(result)

    # Remove LaTeX commands that don't affect value
    result = re.sub(r"\\,", " ", result)  # thin space
    result = re.sub(r"\\;", " ", result)  # medium space
    result = re.sub(r"\\!", " ", result)  # negative space
    result = re.sub(r"\\quad", " ", result)
    result = re.sub(r"\\qquad", " ", result)

    # Remove dollar signs
    result = result.replace("$", "")

    # Normalize spaces
    result = re.sub(r"\s+", " ", result).strip()

    # Lowercase
    result = result.lower()

    # Remove trailing zeros in decimals: 42.0 -> 42, 3.50 -> 3.5
    result = re.sub(r"(\d+)\.(\d*?)0+$", r"\1.\2", result)
    result = re.sub(r"(\d+)\.$", r"\1", result)

    # Remove leading + sign
    if result.startswith("+"):
        result = result[1:]

    return result


def compute_reward(
    generation: str,
    gold_answer: str,
    format_bonus: float = 0.1,
) -> float:
    """
    Compute the reward for a model generation.

    Reward scheme:
    - 1.0 if normalized extracted answer matches normalized gold answer
    - format_bonus if \boxed{} exists but doesn't match (encourages formatting)
    - 0.0 if no \boxed{} found

    Args:
        generation: Full model generation text.
        gold_answer: Ground truth answer string.
        format_bonus: Bonus reward for using \boxed{} format (default 0.1).

    Returns:
        Reward value in [0, 1 + format_bonus].
    """
    # Extract answer from generation
    extracted = extract_boxed(generation)

    if extracted is None:
        return 0.0

    # Normalize both answers
    norm_extracted = normalize_answer(extracted)
    norm_gold = normalize_answer(gold_answer)

    # Exact match after normalization
    if norm_extracted == norm_gold:
        return 1.0

    # Format bonus: model used \boxed{} but got wrong answer
    return format_bonus


def compute_reward_with_length_penalty(
    generation: str,
    gold_answer: str,
    format_bonus: float = 0.1,
    length_penalty: float = 0.0,
) -> float:
    """
    Compute reward with optional length penalty.

    Length penalty discourages overly verbose responses.

    Args:
        generation: Full model generation text.
        gold_answer: Ground truth answer string.
        format_bonus: Bonus for using \boxed{} format.
        length_penalty: Penalty per token over a threshold.

    Returns:
        Reward value.
    """
    base_reward = compute_reward(generation, gold_answer, format_bonus)

    if length_penalty > 0:
        # Simple length penalty: penalize very long generations
        token_count = len(generation.split())
        if token_count > 500:
            base_reward -= length_penalty * (token_count - 500) / 500

    return max(0.0, base_reward)
