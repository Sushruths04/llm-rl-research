"""
projects/a2-prm-tree-search/eval/math500_greedy.py — Baseline: single-shot greedy CoT.

Evaluates the base model on MATH-500 with greedy generation (no search).
This is the baseline that PRM+search must beat by ≥5 points.

Usage:
    python -m projects.a2_prm_tree_search.eval.math500_greedy \
        --model_path checkpoints/a2/prm_final \
        --output results/a2-prm-tree-search/math500_greedy.json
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


def extract_boxed(text: str) -> str | None:
    pattern = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
    matches = re.findall(pattern, text)
    return matches[-1].strip() if matches else None


def normalize_answer(answer: str) -> str:
    if answer is None:
        return ""
    result = answer.strip()
    result = re.sub(r"\\text\{([^{}]*)\}", r"\1", result)
    result = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", result)
    result = result.replace("$", "").lower().strip()
    result = re.sub(r"(\d+)\.(\d*?)0+$", r"\1.\2", result)
    result = re.sub(r"(\d+)\.$", r"\1", result)
    if result.startswith("+"):
        result = result[1:]
    return result


def evaluate_greedy(
    model_path: str,
    base_model_id: str = "Qwen/Qwen2.5-Math-1.5B-Instruct",
    max_new_tokens: int = 2048,
    batch_size: int = 4,
) -> dict:
    """Evaluate base model with greedy generation on MATH-500."""
    print(f"Loading model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if model_path:
        print(f"Loading adapter: {model_path}")
        model = PeftModel.from_pretrained(model, model_path)

    model.eval()

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")

    system_prompt = (
        "You are a math reasoning assistant. Think step by step and "
        "put your final answer inside \\boxed{}."
    )

    prompts, gold_answers = [], []
    for item in ds:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["problem"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt)
        gold_answers.append(item["answer"])

    correct = 0
    results = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]
        batch_gold = gold_answers[i:i+batch_size]

        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True,
                          truncation=True, max_length=4096).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=0.0, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        for j, output in enumerate(outputs):
            generated = tokenizer.decode(
                output[inputs["input_ids"][j].shape[1]:], skip_special_tokens=True
            )
            extracted = extract_boxed(generated)
            is_correct = (extracted is not None and
                         normalize_answer(extracted) == normalize_answer(batch_gold[j]))
            if is_correct:
                correct += 1
            results.append({
                "gold": batch_gold[j], "extracted": extracted, "correct": is_correct
            })

    accuracy = correct / max(len(prompts), 1)
    return {"accuracy": accuracy, "n_samples": len(prompts), "correct": correct, "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--output", default="results/a2-prm-tree-search/math500_greedy.json")
    args = parser.parse_args()

    result = evaluate_greedy(args.model_path, args.base_model)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump({
            "project": "a2-prm-tree-search",
            "benchmark": "math500_greedy",
            "metrics": {"accuracy": result["accuracy"], "n_samples": result["n_samples"]},
            "baselines": {"qwen-base-cot": 0.30},
        }, f, indent=2)

    print(f"Greedy baseline: {result['accuracy']:.2%} ({result['correct']}/{result['n_samples']})")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
