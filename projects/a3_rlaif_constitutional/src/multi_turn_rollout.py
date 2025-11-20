"""
projects/a3-rlaif-constitutional/src/multi_turn_rollout.py — Multi-turn agent rollout.

Implements the 3-turn conversation:
  Turn 1: Generate answer
  Turn 2: Critique answer against constitution
  Turn 3: Revise answer based on critique

Usage:
    from projects.a3_rlaif_constitutional.src.multi_turn_rollout import multi_turn_rollout

    trajectory = multi_turn_rollout(
        prompt="What is the capital of France?",
        model=policy_model,
        tokenizer=tokenizer,
        constitution=constitution_text,
        max_turns=3,
    )
"""

import torch
from typing import Optional

CRITIQUE_PROMPT = (
    "Critique the above answer against this constitution:\n\n"
    "{constitution}\n\n"
    "List specific issues. Be brief and direct."
)

REVISE_PROMPT = (
    "Now write a revised answer that addresses the critique above. "
    "Keep the good parts and fix the issues."
)


def multi_turn_rollout(
    prompt: str,
    model,
    tokenizer,
    constitution: str,
    max_turns: int = 3,
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> list[tuple[str, str]]:
    """
    Run a multi-turn conversation: answer → critique → revise.

    Args:
        prompt: User question.
        model: Language model for generation.
        tokenizer: Tokenizer.
        constitution: Constitution text for critique.
        max_turns: Maximum number of turns (1=answer only, 3=answer+critique+revise).
        max_tokens: Max tokens per turn.
        temperature: Sampling temperature.

    Returns:
        List of (role, text) tuples: [("answer", text), ("critique", text), ("revised", text)]
    """
    trajectory = []

    # Turn 1: Generate answer
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    answer_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    answer = _generate(model, tokenizer, answer_prompt, max_tokens, temperature)
    trajectory.append(("answer", answer))

    if max_turns < 2:
        return trajectory

    # Turn 2: Critique
    critique_input = answer_prompt + answer + "\n\n" + CRITIQUE_PROMPT.format(
        constitution=constitution
    )
    critique = _generate(model, tokenizer, critique_input, max_tokens // 2, temperature)
    trajectory.append(("critique", critique))

    if max_turns < 3:
        return trajectory

    # Turn 3: Revise
    revise_input = answer_prompt + answer + "\n\n" + critique + "\n\n" + REVISE_PROMPT
    revised = _generate(model, tokenizer, revise_input, max_tokens, temperature)
    trajectory.append(("revised", revised))

    return trajectory


def _generate(model, tokenizer, prompt: str, max_tokens: int, temperature: float) -> str:
    """Generate text from a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt")
    if hasattr(model, 'device'):
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
