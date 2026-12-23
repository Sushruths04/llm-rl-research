"""
projects/a2-prm-tree-search/eval/math500_beam.py — PRM-guided beam search on MATH-500.

Evaluates step-level beam search with PRM scoring for beam=2, 4, 8.

Usage:
    python -m projects.a2_prm_tree_search.eval.math500_beam \
        --prm_path checkpoints/a2/prm_final \
        --beam_width 4 \
        --output results/a2-prm-tree-search/math500_beam.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from projects.a1_r1_zero_mini.src.reward import extract_boxed, normalize_answer
from projects.a2_prm_tree_search.src.beam_search import prm_beam_search


def evaluate_beam(
    prm_path: str,
    base_model_id: str = "Qwen/Qwen2.5-Math-1.5B-Instruct",
    beam_width: int = 4,
    branch_factor: int = 4,
    max_depth: int = 10,
    n_problems: int = 100,
) -> dict:
    """Evaluate PRM-guided beam search on MATH-500 subset."""
    print(f"Loading policy model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    policy.eval()

    print(f"Loading PRM from: {prm_path}")
    from projects.a2_prm_tree_search.src.prm_model import PRMModel
    prm = PRMModel.__new__(PRMModel)
    from accelerate import load_checkpoint_and_dispatch
    load_checkpoint_and_dispatch(prm, prm_path, device_map="auto")
    prm.eval()

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    ds = ds.select(range(min(n_problems, len(ds))))

    system_prompt = (
        "You are a math reasoning assistant. Think step by step and "
        "put your final answer inside \\boxed{}."
    )

    correct = 0
    results = []

    for i, item in enumerate(ds):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["problem"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        result = prm_beam_search(
            prompt=prompt,
            policy_model=policy,
            prm_model=prm,
            tokenizer=tokenizer,
            beam_width=beam_width,
            branch_factor=branch_factor,
            max_depth=max_depth,
            temperature=0.8,
        )

        gold = item["answer"]
        is_correct = (result["answer"] is not None and
                     normalize_answer(result["answer"]) == normalize_answer(gold))
        if is_correct:
            correct += 1

        results.append({
            "gold": gold, "predicted": result["answer"],
            "beam_scores": result["scores"], "depth": result["depth"],
            "correct": is_correct,
        })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i+1}/{n_problems}, accuracy: {correct/(i+1):.2%}")

    accuracy = correct / max(n_problems, 1)
    return {"accuracy": accuracy, "n_samples": n_problems, "correct": correct,
            "beam_width": beam_width, "branch_factor": branch_factor, "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prm_path", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--beam_width", type=int, default=4)
    parser.add_argument("--branch_factor", type=int, default=4)
    parser.add_argument("--output", default="results/a2-prm-tree-search/math500_beam.json")
    parser.add_argument("--n_problems", type=int, default=100)
    args = parser.parse_args()

    result = evaluate_beam(args.prm_path, args.base_model, args.beam_width,
                          args.branch_factor, n_problems=args.n_problems)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump({
            "project": "a2-prm-tree-search",
            "benchmark": "math500_beam",
            "metrics": {
                "accuracy": result["accuracy"],
                "n_samples": result["n_samples"],
                "beam_width": result["beam_width"],
            },
            "baselines": {"greedy": 0.30, "bon16": 0.35},
        }, f, indent=2)

    print(f"Beam (B={args.beam_width}, K={args.branch_factor}): "
          f"{result['accuracy']:.2%} ({result['correct']}/{result['n_samples']})")


if __name__ == "__main__":
    main()
