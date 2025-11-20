"""Verifiable reward function for math reasoning with \\boxed{} extraction."""

import re
from typing import Optional


def extract_boxed(text: str) -> Optional[str]:
    """Extract the last \\boxed{} content, handling nested braces."""
    pattern = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
    matches = re.findall(pattern, text)

    if not matches:
        return None

    return matches[-1].strip()


def normalize_fraction(expr: str) -> str:
    """Normalize \\frac{a}{b} -> a/b."""
    frac_pattern = r"\\frac\{([^{}]*)\}\{([^{}]*)\}"
    result = re.sub(frac_pattern, r"\1/\2", expr)
    return result


def normalize_answer(answer: str) -> str:
    """Canonicalize an answer string for comparison (strips LaTeX, lowercases, normalizes decimals)."""
    if answer is None:
        return ""

    result = answer.strip()
    result = re.sub(r"\\text\{([^{}]*)\}", r"\1", result)
    result = normalize_fraction(result)
    result = re.sub(r"\\,", " ", result)
    result = re.sub(r"\\;", " ", result)
    result = re.sub(r"\\!", " ", result)
    result = re.sub(r"\\quad", " ", result)
    result = re.sub(r"\\qquad", " ", result)
    result = result.replace("$", "")
    result = re.sub(r"\s+", " ", result).strip()
    result = result.lower()
    # remove trailing decimal zeros: 42.0 -> 42, 3.50 -> 3.5
    result = re.sub(r"(\d+)\.(\d*?)0+$", r"\1.\2", result)
    result = re.sub(r"(\d+)\.$", r"\1", result)
    if result.startswith("+"):
        result = result[1:]

    return result


def compute_reward(
    generation: str,
    gold_answer: str,
    format_bonus: float = 0.1,
) -> float:
    """1.0 on correct boxed answer, format_bonus if boxed but wrong, 0.0 otherwise."""
    extracted = extract_boxed(generation)

    if extracted is None:
        return 0.0

    norm_extracted = normalize_answer(extracted)
    norm_gold = normalize_answer(gold_answer)

    if norm_extracted == norm_gold:
        return 1.0

    return format_bonus


def compute_reward_with_length_penalty(
    generation: str,
    gold_answer: str,
    format_bonus: float = 0.1,
    length_penalty: float = 0.0,
) -> float:
    """Reward with optional length penalty to discourage verbose responses."""
    base_reward = compute_reward(generation, gold_answer, format_bonus)

    if length_penalty > 0:
        token_count = len(generation.split())
        if token_count > 500:
            base_reward -= length_penalty * (token_count - 500) / 500

    return max(0.0, base_reward)
