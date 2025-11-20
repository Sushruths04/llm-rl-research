"""Math-Shepherd data pipeline: loads HF dataset and creates (partial_chain, label) pairs."""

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
    """Load Math-Shepherd and build (partial_chain, label) pairs for PRM training."""
    random.seed(seed)

    print(f"Loading {dataset_name}...")
    ds = load_dataset(dataset_name, split="train")

    all_samples = []
    skipped = 0

    for item in ds:
        full_text = item.get("text", "") or item.get("response", "")
        if not full_text:
            skipped += 1
            continue

        steps = split_reasoning_chain(full_text, method="auto")

        if len(steps) < 2 or len(steps) > max_steps:
            skipped += 1
            continue

        labels = extract_step_labels(full_text, steps)
        if labels is None:
            skipped += 1
            continue

        partials = build_partial_chains(steps)
        partials = partials[:max_steps]
        labels = labels[:max_steps]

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

        for partial, label in zip(partials, labels):
            all_samples.append({
                "prompt": partial,
                "label": label,
            })

    print(f"  Loaded {len(all_samples)} step-level samples")
    print(f"  Skipped {skipped} items")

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
    """Format a PRM input prompt from a problem and partial reasoning chain."""
    if system_prompt is None:
        system_prompt = (
            "You are evaluating the quality of mathematical reasoning steps. "
            "Rate whether each step is correct and logically sound."
        )

    return f"{system_prompt}\n\nProblem: {problem}\n\nReasoning: {partial_reasoning}"
