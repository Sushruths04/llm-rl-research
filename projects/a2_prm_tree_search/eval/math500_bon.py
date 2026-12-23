"""
projects/a2-prm-tree-search/eval/math500_bon.py — Best-of-N with PRM scoring.

Evaluates PRM-scored Best-of-N on MATH-500 for N=4, 8, 16, 32.

Usage:
    python -m projects.a2_prm_tree_search.eval.math500_bon \
        --prm_path checkpoints/a2/prm_final \
        --n_samples 16 \
        --output results/a2-prm-tree-search/math500_bon.json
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
from projects.a2_prm_tree_search.src.best_of_n import prm_best_of_n


def evaluate_bon(
    prm_path: str,
    base_model_id: str = "Qwen/Qwen2.5-Math-1.5B-Instruct",
    n_samples: int = 16,
    max_new_tokens: int = 2048,
    n_problems: int = 100,  # Subset for speed
) -> dict:
    """Evaluate PRM-scored Best-of-N on MATH-500 subset."""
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
    # Load full checkpoint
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

        result = prm_best_of_n(
            prompt=prompt,
            policy_model=policy,
            prm_model=prm,
            tokenizer=tokenizer,
            n=n_samples,
            temperature=0.8,
            max_tokens=max_new_tokens,
        )

        gold = item["answer"]
        is_correct = (result["answer"] is not None and
                     normalize_answer(result["answer"]) == normalize_answer(gold))
        if is_correct:
            correct += 1

        results.append({
            "gold": gold, "predicted": result["answer"],
            "best_score": result["best_score"], "correct": is_correct,
        })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i+1}/{n_problems}, accuracy: {correct/(i+1):.2%}")

    accuracy = correct / max(n_problems, 1)
    return {"accuracy": accuracy, "n_samples": n_problems, "correct": correct,
            "n_per_problem": n_samples, "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prm_path", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--n_samples", type=int, default=16)
    parser.add_argument("--output", default="results/a2-prm-tree-search/math500_bon.json")
    parser.add_argument("--n_problems", type=int, default=100)
    args = parser.parse_args()

    result = evaluate_bon(args.prm_path, args.base_model, args.n_samples, n_problems=args.n_problems)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump({
            "project": "a2-prm-tree-search",
            "benchmark": "math500_bon",
            "metrics": {
                "accuracy": result["accuracy"],
                "n_samples": result["n_samples"],
                "n_per_problem": result["n_per_problem"],
            },
            "baselines": {"greedy": 0.30},
        }, f, indent=2)

    print(f"BoN-{args.n_samples}: {result['accuracy']:.2%} ({result['correct']}/{result['n_samples']})")


if __name__ == "__main__":
    main()
