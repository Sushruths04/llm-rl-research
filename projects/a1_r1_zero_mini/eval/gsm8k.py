"""
projects/a1-r1-zero-mini/eval/gsm8k.py — GSM8K evaluation.

Evaluates the model on the GSM8K test set (1319 problems).
Uses greedy generation (temperature=0) for deterministic evaluation.

Usage:
    python -m projects.a1_r1_zero_mini.eval.gsm8k \
        --model_path checkpoints/a1/final/adapter \
        --output results/a1-r1-zero-mini/gsm8k.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_boxed(text: str) -> str | None:
    import re
    pattern = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
    matches = re.findall(pattern, text)
    return matches[-1].strip() if matches else None


def normalize_answer(answer: str) -> str:
    import re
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


def evaluate_gsm8k(
    model_path: str,
    base_model_id: str = "Qwen/Qwen2.5-Math-1.5B",
    max_new_tokens: int = 1024,
    batch_size: int = 4,
) -> dict:
    """
    Evaluate model on GSM8K test set.

    Args:
        model_path: Path to LoRA adapter or full model.
        base_model_id: HuggingFace base model ID.
        max_new_tokens: Maximum tokens to generate.
        batch_size: Batch size for evaluation.

    Returns:
        Dict with accuracy, n_samples, mean_cot_length, and per-problem results.
    """
    print(f"Loading base model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load LoRA adapter
    if model_path is not None:
        print(f"Loading adapter from: {model_path}")
        model = PeftModel.from_pretrained(model, model_path)

    model.eval()

    # Load GSM8K test set
    print("Loading GSM8K test set...")
    ds = load_dataset("openai/gsm8k", "main", split="test")

    # Format prompts
    system_prompt = (
        "You are a math reasoning assistant. Think step by step and "
        "put your final answer inside \\boxed{}."
    )

    prompts = []
    gold_answers = []
    for item in ds:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["question"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt)
        gold_answers.append(item["answer"].split("####")[-1].strip())

    # Evaluate
    print(f"Evaluating {len(prompts)} problems...")
    correct = 0
    results = []
    cot_lengths = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        batch_gold = gold_answers[i : i + batch_size]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.0,  # Greedy
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        for j, output in enumerate(outputs):
            # Decode only generated tokens
            generated = tokenizer.decode(
                output[inputs["input_ids"][j].shape[0] :],
                skip_special_tokens=True,
            )

            extracted = extract_boxed(generated)
            gold = batch_gold[j]

            is_correct = (
                extracted is not None
                and normalize_answer(extracted) == normalize_answer(gold)
            )

            if is_correct:
                correct += 1

            cot_len = len(tokenizer.encode(generated))
            cot_lengths.append(cot_len)

            results.append({
                "question": batch_prompts[j],
                "gold": gold,
                "generated": generated[:500],
                "extracted": extracted,
                "correct": is_correct,
                "cot_length": cot_len,
            })

        if (i + batch_size) % 100 == 0:
            print(f"  Processed {min(i + batch_size, len(prompts))}/{len(prompts)}")

    accuracy = correct / max(len(prompts), 1)
    mean_cot_length = sum(cot_lengths) / max(len(cot_lengths), 1)

    return {
        "accuracy": accuracy,
        "n_samples": len(prompts),
        "correct": correct,
        "mean_cot_length": mean_cot_length,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate on GSM8K")
    parser.add_argument("--model_path", default=None, help="Path to LoRA adapter")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--output", default="results/a1-r1-zero-mini/gsm8k.json")
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=4)

    args = parser.parse_args()

    result = evaluate_gsm8k(
        model_path=args.model_path,
        base_model_id=args.base_model,
        max_new_tokens=args.max_tokens,
        batch_size=args.batch_size,
    )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "project": "a1-r1-zero-mini",
        "benchmark": "gsm8k",
        "checkpoint": args.model_path or "base",
        "metrics": {
            "accuracy": result["accuracy"],
            "n_samples": result["n_samples"],
            "correct": result["correct"],
            "mean_cot_length": result["mean_cot_length"],
        },
        "baselines": {"qwen-base-cot": 0.50},
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nGSM8K Results:")
    print(f"  Accuracy: {result['accuracy']:.2%}")
    print(f"  Correct: {result['correct']}/{result['n_samples']}")
    print(f"  Mean CoT length: {result['mean_cot_length']:.0f} tokens")
    print(f"  Results saved to: {output_path}")


if __name__ == "__main__":
    main()
