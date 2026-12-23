"""
projects/a2-prm-tree-search/src/data_prm800k.py — Math-Shepherd data pipeline.

Loads the Math-Shepherd dataset from HuggingFace, splits reasoning chains
into steps, and creates (partial_chain, label) pairs for PRM training.

Usage:
    from projects.a2_prm_tree_search.src.data_prm800k import load_prm_dataset

    train_data, val_data = load_prm_dataset(
        dataset_name="RLHFlow/Math-Shepherd",
        max_steps=20,
        max_length=4096,
        val_split=0.05,
    )
"""

import random
from typing import Optional

from datasets import load_dataset

from projects.a2_prm_tree_search.src.step_splitter import (
    build_partial_chains,
    extract_step_labels,
    split_reasoning_chain,
)


def load_prm_dataset(
    dataset_name: str = "RLHFlow/Math-Shepherd",
    max_steps: int = 20,
    max_length: int = 4096,
    val_split: float = 0.05,
    seed: int = 42,
    tokenizer=None,
) -> tuple[list[dict], list[dict]]:
    """
    Load and preprocess the Math-Shepherd dataset for PRM training.

    Each sample is a (partial_reasoning_chain, step_label) pair.

    Args:
        dataset_name: HuggingFace dataset name.
        max_steps: Maximum number of steps per reasoning chain.
        max_length: Maximum token length for partial chains.
        val_split: Fraction of data to use for validation.
        seed: Random seed for splitting.
        tokenizer: Optional tokenizer for length filtering.

    Returns:
        (train_data, val_data) — lists of dicts with keys:
            "prompt": The problem statement + partial reasoning
            "label": 1 if step is correct, 0 otherwise
    """
    random.seed(seed)

    print(f"Loading {dataset_name}...")
    ds = load_dataset(dataset_name, split="train")

    all_samples = []
    skipped = 0

    for item in ds:
        # Math-Shepherd dataset has 'input' (problem + partial reasoning) and 'label' (full reasoning with +/- markers)
        full_text = item.get("label", "") or item.get("text", "") or item.get("response", "")
        if not full_text:
            skipped += 1
            continue

        # Split into steps
        steps = split_reasoning_chain(full_text, method="auto")

        if len(steps) < 2 or len(steps) > max_steps:
            skipped += 1
            continue

        # Extract labels
        labels = extract_step_labels(full_text, steps)
        if labels is None:
            # No labels found — skip or use heuristic
            skipped += 1
            continue

        # Build partial chains
        partials = build_partial_chains(steps)

        # Truncate to max_steps
        partials = partials[:max_steps]
        labels = labels[:max_steps]

        # Filter by length if tokenizer provided
        if tokenizer is not None:
            valid_partials = []
            valid_labels = []
            for p, l in zip(partials, labels):
                tokens = tokenizer.encode(p)
                if len(tokens) <= max_length:
                    valid_partials.append(p)
                    valid_labels.append(l)
            partials = valid_partials
            labels = valid_labels

        if not partials:
            skipped += 1
            continue

        # Create samples
        for partial, label in zip(partials, labels):
            all_samples.append({
                "prompt": partial,
                "label": label,
            })

    print(f"  Loaded {len(all_samples)} step-level samples")
    print(f"  Skipped {skipped} items")

    # Split into train/val
    random.shuffle(all_samples)
    val_size = int(len(all_samples) * val_split)
    val_data = all_samples[:val_size]
    train_data = all_samples[val_size:]

    print(f"  Train: {len(train_data)}, Val: {len(val_data)}")

    return train_data, val_data


def create_prm_prompt(
    problem: str,
    partial_reasoning: str,
    system_prompt: str = None,
) -> str:
    """
    Create a PRM input prompt: problem + partial reasoning.

    Args:
        problem: The math problem statement.
        partial_reasoning: Partial reasoning chain up to current step.
        system_prompt: Optional system prompt.

    Returns:
        Formatted prompt string for the PRM.
    """
    if system_prompt is None:
        system_prompt = (
            "You are evaluating the quality of mathematical reasoning steps. "
            "Rate whether each step is correct and logically sound."
        )

    return f"{system_prompt}\n\nProblem: {problem}\n\nReasoning: {partial_reasoning}"
