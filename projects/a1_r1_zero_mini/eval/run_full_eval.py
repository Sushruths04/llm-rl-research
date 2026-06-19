"""
projects/a1-r1-zero-mini/eval/run_full_eval.py — Full evaluation on three benchmarks.

Evaluates a trained (or base) checkpoint on:
  - GSM8K test split (1319 problems)
  - MATH-500 (OpenAI subset, 500 problems)
  - AIME-2024 (30 problems)

Reports pass@1 (greedy) and maj@8 (8-sample majority vote) for each benchmark.

Usage:
    python -m projects.a1_r1_zero_mini.eval.run_full_eval \
        --model_path checkpoints/a1/final/adapter \
        --output results/eval_full.json

    # Base model (no adapter):
    python -m projects.a1_r1_zero_mini.eval.run_full_eval \
        --model_path None \
        --output results/eval_base.json
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from projects.a1_r1_zero_mini.src.reward import extract_boxed, normalize_answer

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. Think step by step and "
    "put your final answer inside \\boxed{}."
)

SYSTEM_PROMPT_AIME = (
    "You are a math reasoning assistant. Think step by step and "
    "put your final answer inside \\boxed{}. The answer is an integer between 0 and 999."
)


def load_model(model_path: str | None, base_model_id: str):
    """Load base model and optionally attach LoRA adapter."""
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
        print(f"Loading LoRA adapter from: {model_path}")
        model = PeftModel.from_pretrained(model, model_path)

    model.eval()
    return model, tokenizer


def make_prompt(tokenizer, question: str, system: str = SYSTEM_PROMPT) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_pass1(model, tokenizer, prompt: str, max_new_tokens: int = 2048) -> str:
    """Single greedy generation (pass@1)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def generate_n(model, tokenizer, prompt: str, n: int = 8, max_new_tokens: int = 2048) -> list[str]:
    """N sampled generations for maj@N."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    generations = []
    with torch.no_grad():
        for _ in range(n):
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            generations.append(
                tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            )
    return generations


def check_answer(generated: str, gold: str) -> bool:
    extracted = extract_boxed(generated)
    if extracted is None:
        return False
    return normalize_answer(extracted) == normalize_answer(gold)


def extract_integer(text: str) -> int | None:
    boxed = extract_boxed(text)
    if boxed is not None:
        import re
        match = re.search(r"(\d+)", boxed)
        if match:
            return int(match.group(1))
    import re
    match = re.search(r"(\d+)", text)
    if match:
        return int(match.group(1))
    return None


def majority_vote_int(predictions: list[int | None]) -> int | None:
    valid = [p for p in predictions if p is not None]
    if not valid:
        return None
    return Counter(valid).most_common(1)[0][0]


def eval_gsm8k(model, tokenizer, n_maj: int = 8) -> dict:
    """Evaluate on GSM8K test set. Returns pass@1 and maj@N."""
    print("\n--- GSM8K (1319 problems) ---")
    ds = load_dataset("openai/gsm8k", "main", split="test")

    prompts = []
    gold_answers = []
    for item in ds:
        prompts.append(make_prompt(tokenizer, item["question"]))
        gold_answers.append(item["answer"].split("####")[-1].strip())

    pass1_correct = 0
    maj_correct = 0
    n = len(prompts)

    for i in range(n):
        # pass@1
        gen1 = generate_pass1(model, tokenizer, prompts[i])
        if check_answer(gen1, gold_answers[i]):
            pass1_correct += 1

        # maj@N
        gens = generate_n(model, tokenizer, prompts[i], n=n_maj)
        preds = [extract_boxed(g) for g in gens]
        valid_preds = [normalize_answer(p) for p in preds if p is not None]
        if valid_preds:
            maj_pred = Counter(valid_preds).most_common(1)[0][0]
            if maj_pred == normalize_answer(gold_answers[i]):
                maj_correct += 1

        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{n}] pass@1={pass1_correct/(i+1):.2%} maj@{n_maj}={maj_correct/(i+1):.2%}")

    return {
        "benchmark": "gsm8k",
        "n": n,
        "pass@1": pass1_correct / max(n, 1),
        f"maj@{n_maj}": maj_correct / max(n, 1),
    }


def eval_math500(model, tokenizer, n_maj: int = 8) -> dict:
    """Evaluate on MATH-500. Returns pass@1 and maj@N."""
    print("\n--- MATH-500 (500 problems) ---")
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")

    prompts = []
    gold_answers = []
    for item in ds:
        prompts.append(make_prompt(tokenizer, item["problem"]))
        gold_answers.append(item["answer"])

    pass1_correct = 0
    maj_correct = 0
    n = len(prompts)

    for i in range(n):
        gen1 = generate_pass1(model, tokenizer, prompts[i], max_new_tokens=4096)
        if check_answer(gen1, gold_answers[i]):
            pass1_correct += 1

        gens = generate_n(model, tokenizer, prompts[i], n=n_maj, max_new_tokens=4096)
        preds = [extract_boxed(g) for g in gens]
        valid_preds = [normalize_answer(p) for p in preds if p is not None]
        if valid_preds:
            maj_pred = Counter(valid_preds).most_common(1)[0][0]
            if maj_pred == normalize_answer(gold_answers[i]):
                maj_correct += 1

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n}] pass@1={pass1_correct/(i+1):.2%} maj@{n_maj}={maj_correct/(i+1):.2%}")

    return {
        "benchmark": "math500",
        "n": n,
        "pass@1": pass1_correct / max(n, 1),
        f"maj@{n_maj}": maj_correct / max(n, 1),
    }


def eval_aime2024(model, tokenizer, n_maj: int = 8) -> dict:
    """Evaluate on AIME 2024. Returns pass@1 and maj@N."""
    print("\n--- AIME-2024 (30 problems) ---")
    ds = load_dataset("Maxwell-Jia/AIME_2024", split="test")

    prompts = []
    gold_answers = []
    for item in ds:
        prompts.append(make_prompt(tokenizer, item["problem"], system=SYSTEM_PROMPT_AIME))
        gold_answers.append(int(item["answer"]))

    pass1_correct = 0
    maj_correct = 0
    n = len(prompts)

    for i in range(n):
        gen1 = generate_pass1(model, tokenizer, prompts[i], max_new_tokens=8192)
        pred1 = extract_integer(gen1)
        if pred1 is not None and pred1 == gold_answers[i]:
            pass1_correct += 1

        gens = generate_n(model, tokenizer, prompts[i], n=n_maj, max_new_tokens=8192)
        preds = [extract_integer(g) for g in gens]
        maj_pred = majority_vote_int(preds)
        if maj_pred is not None and maj_pred == gold_answers[i]:
            maj_correct += 1

        print(f"  [{i+1}/{n}] gold={gold_answers[i]} pass1={pred1} maj={maj_pred}")

    return {
        "benchmark": "aime2024",
        "n": n,
        "pass@1": pass1_correct / max(n, 1),
        f"maj@{n_maj}": maj_correct / max(n, 1),
    }


def run_full_eval(
    model_path: str | None,
    base_model_id: str = "Qwen/Qwen2.5-Math-1.5B",
    output: str = "results/eval.json",
    n_maj: int = 8,
):
    model, tokenizer = load_model(model_path, base_model_id)

    results = []

    r = eval_gsm8k(model, tokenizer, n_maj=n_maj)
    r["ckpt"] = model_path or "base"
    results.append(r)

    r = eval_math500(model, tokenizer, n_maj=n_maj)
    r["ckpt"] = model_path or "base"
    results.append(r)

    r = eval_aime2024(model, tokenizer, n_maj=n_maj)
    r["ckpt"] = model_path or "base"
    results.append(r)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("Full Evaluation Summary")
    print("=" * 60)
    print(f"{'Benchmark':<15} {'pass@1':<12} {f'maj@{n_maj}':<12}")
    print("-" * 39)
    for r in results:
        print(f"{r['benchmark']:<15} {r['pass@1']:<12.2%} {r[f'maj@{n_maj}']:<12.2%}")
    print(f"\nResults saved to: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None, help="LoRA adapter path (None = base model)")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--output", default="results/eval_full.json")
    parser.add_argument("--n_maj", type=int, default=8)
    args = parser.parse_args()

    run_full_eval(
        model_path=args.model_path,
        base_model_id=args.base_model,
        output=args.output,
        n_maj=args.n_maj,
    )


if __name__ == "__main__":
    main()
