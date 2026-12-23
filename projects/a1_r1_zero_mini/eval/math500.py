"""
projects/a1-r1-zero-mini/eval/math500.py — MATH-500 evaluation.

Evaluates the model on the MATH-500 subset (HuggingFaceH4/MATH-500).
Uses greedy generation for deterministic evaluation.

Usage:
    python -m projects.a1_r1_zero_mini.eval.math500 \
        --model_path checkpoints/a1/final/adapter \
        --output results/a1-r1-zero-mini/math500.json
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


def evaluate_math500(
    model_path: str,
    base_model_id: str = "Qwen/Qwen2.5-Math-1.5B",
    max_new_tokens: int = 2048,
    batch_size: int = 4,
) -> dict:
    """
    Evaluate model on MATH-500 subset.

    Args:
        model_path: Path to LoRA adapter or full model.
        base_model_id: HuggingFace base model ID.
        max_new_tokens: Maximum tokens to generate.
        batch_size: Batch size for evaluation.

    Returns:
        Dict with accuracy, per-level accuracy, and detailed results.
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

    # Load MATH-500
    print("Loading MATH-500 dataset...")
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")

    system_prompt = (
        "You are a math reasoning assistant. Think step by step and "
        "put your final answer inside \\boxed{}."
    )

    prompts = []
    gold_answers = []
    levels = []
    types = []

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
        levels.append(item.get("level", "unknown"))
        types.append(item.get("type", "unknown"))

    # Evaluate
    print(f"Evaluating {len(prompts)} problems...")
    correct = 0
    level_correct = {}
    level_total = {}
    results = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        batch_gold = gold_answers[i : i + batch_size]
        batch_levels = levels[i : i + batch_size]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        for j, output in enumerate(outputs):
            generated = tokenizer.decode(
                output[inputs["input_ids"][j].shape[0] :],
                skip_special_tokens=True,
            )

            extracted = extract_boxed(generated)
            gold = batch_gold[j]
            level = batch_levels[j]

            is_correct = (
                extracted is not None
                and normalize_answer(extracted) == normalize_answer(gold)
            )

            if is_correct:
                correct += 1
                level_correct[level] = level_correct.get(level, 0) + 1
            level_total[level] = level_total.get(level, 0) + 1

            results.append({
                "problem": batch_prompts[j][:200],
                "gold": gold,
                "extracted": extracted,
                "correct": is_correct,
                "level": level,
            })

        if (i + batch_size) % 100 == 0:
            print(f"  Processed {min(i + batch_size, len(prompts))}/{len(prompts)}")

    accuracy = correct / max(len(prompts), 1)

    # Per-level accuracy
    level_accuracy = {}
    for level in level_total:
        level_accuracy[level] = level_correct.get(level, 0) / level_total[level]

    return {
        "accuracy": accuracy,
        "n_samples": len(prompts),
        "correct": correct,
        "level_accuracy": level_accuracy,
        "level_counts": level_total,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate on MATH-500")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--output", default="results/a1-r1-zero-mini/math500.json")
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=4)

    args = parser.parse_args()

    result = evaluate_math500(
        model_path=args.model_path,
        base_model_id=args.base_model,
        max_new_tokens=args.max_tokens,
        batch_size=args.batch_size,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "project": "a1-r1-zero-mini",
        "benchmark": "math500",
        "checkpoint": args.model_path or "base",
        "metrics": {
            "accuracy": result["accuracy"],
            "n_samples": result["n_samples"],
            "correct": result["correct"],
            "level_accuracy": result["level_accuracy"],
        },
        "baselines": {"qwen-base-cot": 0.30},
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nMATH-500 Results:")
    print(f"  Accuracy: {result['accuracy']:.2%}")
    print(f"  Correct: {result['correct']}/{result['n_samples']}")
    for level, acc in sorted(result["level_accuracy"].items()):
        print(f"  {level}: {acc:.2%}")
    print(f"  Results saved to: {output_path}")


if __name__ == "__main__":
    main()
