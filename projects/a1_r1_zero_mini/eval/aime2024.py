"""
projects/a1-r1-zero-mini/eval/aime2024.py — AIME 2024 evaluation.

Evaluates the model on AIME 2024 (30 problems) using Best-of-N majority voting.
AIME problems are integer answers in [0, 999].

Usage:
    python -m projects.a1_r1_zero_mini.eval.aime2024 \
        --model_path checkpoints/a1/final/adapter \
        --n_samples 8 \
        --output results/a1-r1-zero-mini/aime2024.json
"""

import argparse
import json
import re
import sys
from collections import Counter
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


def extract_integer(text: str) -> int | None:
    """Extract integer answer from text (AIME answers are integers 0-999)."""
    # Try boxed first
    boxed = extract_boxed(text)
    if boxed is not None:
        # Extract just the number
        match = re.search(r"(\d+)", boxed)
        if match:
            return int(match.group(1))

    # Fallback: find any integer in the text
    match = re.search(r"(\d+)", text)
    if match:
        return int(match.group(1))

    return None


def majority_vote(predictions: list[int | None]) -> int | None:
    """
    Return the most common prediction (majority vote).

    Args:
        predictions: List of predictions from N samples.

    Returns:
        Most common prediction, or None if no valid predictions.
    """
    valid = [p for p in predictions if p is not None]
    if not valid:
        return None
    counter = Counter(valid)
    return counter.most_common(1)[0][0]


def evaluate_aime2024(
    model_path: str,
    base_model_id: str = "Qwen/Qwen2.5-Math-1.5B",
    max_new_tokens: int = 4096,
    n_samples: int = 8,
    batch_size: int = 4,
) -> dict:
    """
    Evaluate model on AIME 2024 using Best-of-N majority voting.

    Args:
        model_path: Path to LoRA adapter.
        base_model_id: HuggingFace base model ID.
        max_new_tokens: Maximum tokens to generate.
        n_samples: Number of samples per problem for majority voting.
        batch_size: Batch size for evaluation.

    Returns:
        Dict with accuracy, per-problem results.
    """
    print(f"Loading base model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if model_path is not None:
        print(f"Loading adapter from: {model_path}")
        model = PeftModel.from_pretrained(model, model_path)

    model.eval()

    # Load AIME 2024
    print("Loading AIME 2024 dataset...")
    ds = load_dataset("Maxwell-Jia/AIME_2024", split="test")

    system_prompt = (
        "You are a math reasoning assistant. Think step by step and "
        "put your final answer inside \\boxed{}. The answer is an integer between 0 and 999."
    )

    prompts = []
    gold_answers = []

    for item in ds:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["problem"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt)
        gold_answers.append(int(item["answer"]))

    # Evaluate with Best-of-N
    print(f"Evaluating {len(prompts)} problems with BoN-{n_samples}...")
    correct = 0
    results = []

    for i in range(len(prompts)):
        prompt = prompts[i]
        gold = gold_answers[i]

        # Generate N samples
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        predictions = []
        generations = []

        with torch.no_grad():
            for _ in range(n_samples):
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,  # Temperature for diversity
                    top_p=0.95,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                )

                generated = tokenizer.decode(
                    output[0][inputs["input_ids"].shape[1] :],
                    skip_special_tokens=True,
                )
                generations.append(generated)

                pred = extract_integer(generated)
                predictions.append(pred)

        # Majority vote
        final_pred = majority_vote(predictions)
        is_correct = final_pred is not None and final_pred == gold

        if is_correct:
            correct += 1

        results.append({
            "problem": prompts[i][:200],
            "gold": gold,
            "prediction": final_pred,
            "correct": is_correct,
            "predictions": predictions,
            "generations": [g[:200] for g in generations],
        })

        print(f"  Problem {i+1}: gold={gold}, pred={final_pred}, correct={is_correct}")

    accuracy = correct / max(len(prompts), 1)

    return {
        "accuracy": accuracy,
        "n_samples": len(prompts),
        "correct": correct,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate on AIME 2024")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--output", default="results/a1-r1-zero-mini/aime2024.json")
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--n_samples", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=1)

    args = parser.parse_args()

    result = evaluate_aime2024(
        model_path=args.model_path,
        base_model_id=args.base_model,
        max_new_tokens=args.max_tokens,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "project": "a1-r1-zero-mini",
        "benchmark": "aime2024",
        "checkpoint": args.model_path or "base",
        "metrics": {
            "accuracy": result["accuracy"],
            "n_samples": result["n_samples"],
            "correct": result["correct"],
            "n_samples_per_problem": args.n_samples,
        },
        "baselines": {"qwen-base-cot": 0.0},
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nAIME 2024 Results:")
    print(f"  Accuracy: {result['accuracy']:.2%}")
    print(f"  Correct: {result['correct']}/{result['n_samples']}")
    print(f"  Results saved to: {output_path}")


if __name__ == "__main__":
    main()
