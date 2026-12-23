"""
projects/a2-prm-tree-search/src/best_of_n.py — PRM-scored Best-of-N sampling.

Generates N completions for a prompt, scores each with the PRM,
and returns the best one.

Usage:
    from projects.a2_prm_tree_search.src.best_of_n import prm_best_of_n

    result = prm_best_of_n(
        prompt="What is 2+2?",
        policy_model=policy,
        prm_model=prm,
        tokenizer=tokenizer,
        n=16,
    )
"""

import torch

from projects.a1_r1_zero_mini.src.reward import extract_boxed, normalize_answer


def prm_best_of_n(
    prompt: str,
    policy_model,
    prm_model,
    tokenizer,
    n: int = 16,
    temperature: float = 0.8,
    max_tokens: int = 2048,
) -> dict:
    """
    Best-of-N sampling with PRM scoring.

    Args:
        prompt: The math problem prompt.
        policy_model: Language model for generation.
        prm_model: Process Reward Model for scoring.
        tokenizer: Tokenizer.
        n: Number of samples.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens per generation.

    Returns:
        Dict with "answer", "best_score", "all_scores", "generations".
    """
    generations = []
    scores = []

    for _ in range(n):
        # Generate
        inputs = tokenizer(prompt, return_tensors="pt")
        if hasattr(policy_model, 'device'):
            inputs = {k: v.to(policy_model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output = policy_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        generations.append(generated)

        # Score with PRM
        prm_input = tokenizer(prompt + "\n\n" + generated, return_tensors="pt")
        if hasattr(prm_model, 'device'):
            prm_input = {k: v.to(prm_model.device) for k, v in prm_input.items()}

        with torch.no_grad():
            score = prm_model(**prm_input).item()
        scores.append(score)

    # Find best by PRM score
    best_idx = scores.index(max(scores))
    best_generation = generations[best_idx]
    best_score = scores[best_idx]
    answer = extract_boxed(best_generation)

    return {
        "answer": answer,
        "best_score": best_score,
        "all_scores": scores,
        "generations": generations,
        "best_generation": best_generation,
    }
