"""
projects/a2-prm-tree-search/src/beam_search.py — PRM-guided step-level beam search.

At inference, generates candidate next steps, scores them with the PRM,
and keeps the top-B beams. Repeats until \boxed{} or max depth.

Algorithm:
    beams = [empty_prefix]
    for depth in range(max_depth):
        candidates = []
        for prefix in beams:
            new_steps = sample K next-steps from policy(prompt + prefix)
            for s in new_steps:
                score = prm_score(prompt + prefix + s)
                candidates.append((prefix + s, score))
        beams = top-B candidates by PRM score
        if all beams have \boxed{}: break
    return majority_vote(beams)

Usage:
    from projects.a2_prm_tree_search.src.beam_search import prm_beam_search

    answer = prm_beam_search(
        prompt="What is 2+2?",
        policy_model=policy,
        prm_model=prm,
        tokenizer=tokenizer,
        beam_width=4,
        branch_factor=4,
        max_depth=10,
    )
"""

import torch
from typing import Optional

from projects.a1_r1_zero_mini.src.reward import extract_boxed, normalize_answer


class Beam:
    """A single beam in the search."""

    def __init__(self, text: str, score: float = 0.0):
        self.text = text
        self.score = score  # Cumulative PRM score

    def __repr__(self):
        return f"Beam(score={self.score:.3f}, text={self.text[:50]}...)"


def prm_beam_search(
    prompt: str,
    policy_model,
    prm_model,
    tokenizer,
    beam_width: int = 4,
    branch_factor: int = 4,
    max_depth: int = 10,
    temperature: float = 0.8,
    max_tokens_per_step: int = 256,
) -> dict:
    """
    PRM-guided step-level beam search.

    Args:
        prompt: The math problem prompt.
        policy_model: Language model for generating next steps.
        prm_model: Process Reward Model for scoring steps.
        tokenizer: Tokenizer for both models.
        beam_width: Number of beams to keep at each step (B).
        branch_factor: Number of candidates per beam (K).
        max_depth: Maximum number of reasoning steps.
        temperature: Sampling temperature for diversity.
        max_tokens_per_step: Max tokens per generated step.

    Returns:
        Dict with "answer", "beams", "scores", "depth".
    """
    # Initialize with empty beam
    beams = [Beam(text="", score=0.0)]

    for depth in range(max_depth):
        candidates = []

        for beam in beams:
            # Generate K candidate next steps
            full_prompt = prompt + "\n\n" + beam.text if beam.text else prompt

            for _ in range(branch_factor):
                # Generate next step
                inputs = tokenizer(full_prompt, return_tensors="pt")
                if hasattr(policy_model, 'device'):
                    inputs = {k: v.to(policy_model.device) for k, v in inputs.items()}

                with torch.no_grad():
                    output = policy_model.generate(
                        **inputs,
                        max_new_tokens=max_tokens_per_step,
                        temperature=temperature,
                        top_p=0.95,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                generated = tokenizer.decode(
                    output[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )

                # Score with PRM
                new_text = beam.text + "\n\n" + generated if beam.text else generated
                prm_input = tokenizer(prompt + "\n\n" + new_text, return_tensors="pt")
                if hasattr(prm_model, 'device'):
                    prm_input = {k: v.to(prm_model.device) for k, v in prm_input.items()}

                with torch.no_grad():
                    score = prm_model(**prm_input).item()

                candidates.append(Beam(text=new_text, score=score))

                # Early exit if we found a boxed answer
                if extract_boxed(new_text) is not None:
                    return {
                        "answer": extract_boxed(new_text),
                        "beams": [Beam(text=new_text, score=score)],
                        "scores": [score],
                        "depth": depth + 1,
                    }

        # Keep top-B beams
        candidates.sort(key=lambda b: b.score, reverse=True)
        beams = candidates[:beam_width]

        if not beams:
            break

    # Final: take best beam and extract answer
    best_beam = beams[0]
    answer = extract_boxed(best_beam.text)

    return {
        "answer": answer,
        "beams": beams,
        "scores": [b.score for b in beams],
        "depth": max_depth,
    }
