"""PRM-guided step-level beam search: sample K next-steps, score with PRM, keep top-B."""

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
    """PRM-guided beam search; returns dict with answer, beams, scores, depth."""
    beams = [Beam(text="", score=0.0)]

    for depth in range(max_depth):
        candidates = []

        for beam in beams:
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

                new_text = beam.text + "\n\n" + generated if beam.text else generated
                prm_input = tokenizer(prompt + "\n\n" + new_text, return_tensors="pt")
                if hasattr(prm_model, 'device'):
                    prm_input = {k: v.to(prm_model.device) for k, v in prm_input.items()}

                with torch.no_grad():
                    score = prm_model(**prm_input).item()

                candidates.append(Beam(text=new_text, score=score))

                if extract_boxed(new_text) is not None:
                    return {
                        "answer": extract_boxed(new_text),
                        "beams": [Beam(text=new_text, score=score)],
                        "scores": [score],
                        "depth": depth + 1,
                    }

        candidates.sort(key=lambda b: b.score, reverse=True)
        beams = candidates[:beam_width]

        if not beams:
            break

    best_beam = beams[0]
    answer = extract_boxed(best_beam.text)

    return {
        "answer": answer,
        "beams": beams,
        "scores": [b.score for b in beams],
        "depth": max_depth,
    }
