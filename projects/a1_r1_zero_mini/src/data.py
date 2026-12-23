"""
projects/a1-r1-zero-mini/src/data.py — GSM8K + MATH data pipeline.

Loads GSM8K and MATH datasets from HuggingFace, formats them into
prompts using the Qwen chat template, and creates train/held-out splits.

Usage:
    from projects.a1_r1_zero_mini.src.data import create_datasets

    train_prompts, train_answers, held_out = create_datasets(
        datasets=["gsm8k", "math"],
        total_examples=13500,
        max_length=1024,
        held_out_size=200,
    )
"""

import random
from typing import Optional

from datasets import load_dataset


# Prompt templates
SYSTEM_PROMPT = (
    "You are a math reasoning assistant. Think step by step and "
    "put your final answer inside \\boxed{}."
)

USER_TEMPLATE = "{question}"


def apply_chat_template(tokenizer, question: str) -> str:
    """
    Apply Qwen chat template to a math question.

    Args:
        tokenizer: Qwen tokenizer with chat template support.
        question: Math problem text.

    Returns:
        Formatted prompt string.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(question=question)},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_gsm8k(split: str = "train") -> list[dict]:
    """
    Load GSM8K dataset.

    Args:
        split: "train" or "test".

    Returns:
        List of dicts with keys: "question", "answer".
    """
    ds = load_dataset("openai/gsm8k", "main", split=split)
    examples = []
    for item in ds:
        # GSM8K answers have format: "#### 42" at the end
        answer = item["answer"].split("####")[-1].strip()
        examples.append({
            "question": item["question"],
            "answer": answer,
            "source": "gsm8k",
        })
    return examples


def load_math(split: str = "train") -> list[dict]:
    """
    Load MATH dataset (competition_math).

    Args:
        split: "train" or "test".

    Returns:
        List of dicts with keys: "question", "answer", "level", "type".
    """
    ds = load_dataset("hendrycks/competition_math", split=split)
    examples = []
    for item in ds:
        examples.append({
            "question": item["problem"],
            "answer": item["solution"],
            "level": item.get("level", "unknown"),
            "type": item.get("type", "unknown"),
            "source": "math",
        })
    return examples


def extract_math_answer(solution: str) -> str:
    """
    Extract the final answer from a MATH solution.

    MATH solutions are full reasoning chains ending with \boxed{answer}.
    We extract the boxed content.

    Args:
        solution: Full solution text.

    Returns:
        Extracted answer string, or the full solution if no box found.
    """
    import re

    # Find \boxed{...} — handle nested braces
    pattern = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
    match = re.search(pattern, solution)
    if match:
        return match.group(1).strip()
    return solution.strip()


def create_datasets(
    datasets: list[str] = None,
    total_examples: int = 13500,
    max_length: int = 1024,
    held_out_size: int = 200,
    seed: int = 42,
    tokenizer=None,
) -> tuple[list[str], list[str], list[dict]]:
    """
    Create train and held-out datasets from GSM8K and MATH.

    Args:
        datasets: List of dataset names ("gsm8k", "math").
        total_examples: Total number of training examples.
        max_length: Max prompt length (for filtering).
        held_out_size: Number of held-out examples for monitoring.
        seed: Random seed for shuffling.
        tokenizer: Optional tokenizer for length filtering.

    Returns:
        train_prompts: List of formatted prompt strings.
        train_answers: List of gold answer strings.
        held_out: List of dicts with "prompt", "answer", "source".
    """
    if datasets is None:
        datasets = ["gsm8k", "math"]

    random.seed(seed)

    # Load datasets
    all_examples = []
    for ds_name in datasets:
        if ds_name == "gsm8k":
            all_examples.extend(load_gsm8k("train"))
        elif ds_name == "math":
            examples = load_math("train")
            # Extract answers from MATH solutions
            for ex in examples:
                ex["answer"] = extract_math_answer(ex["answer"])
            all_examples.extend(examples)

    # Shuffle
    random.shuffle(all_examples)

    # Filter by length if tokenizer provided
    if tokenizer is not None:
        filtered = []
        for ex in all_examples:
            prompt = apply_chat_template(tokenizer, ex["question"])
            tokens = tokenizer.encode(prompt)
            if len(tokens) < max_length:
                filtered.append(ex)
        all_examples = filtered

    # Split into train and held-out
    held_out = all_examples[:held_out_size]
    train_examples = all_examples[held_out_size:held_out_size + total_examples]

    # Format prompts
    if tokenizer is not None:
        train_prompts = [
            apply_chat_template(tokenizer, ex["question"])
            for ex in train_examples
        ]
        held_out_prompts = [
            apply_chat_template(tokenizer, ex["question"])
            for ex in held_out
        ]
    else:
        train_prompts = [ex["question"] for ex in train_examples]
        held_out_prompts = [ex["question"] for ex in held_out]

    train_answers = [ex["answer"] for ex in train_examples]
    held_out_formatted = [
        {"prompt": p, "answer": ex["answer"], "source": ex["source"]}
        for p, ex in zip(held_out_prompts, held_out)
    ]

    return train_prompts, train_answers, held_out_formatted


def create_prompt_dataset(
    prompts: list[str],
    answers: list[str],
) -> list[dict]:
    """
    Create a simple list-of-dicts dataset for training.

    Args:
        prompts: List of formatted prompt strings.
        answers: List of gold answer strings.

    Returns:
        List of dicts with "prompt" and "answer" keys.
    """
    return [
        {"prompt": p, "answer": a}
        for p, a in zip(prompts, answers)
    ]
