"""
projects/a3-rlaif-constitutional/eval/head_to_head.py — Head-to-head evaluation.

Compares trained 3-turn model vs single-turn baseline using judge LLM.
Reports win/loss/tie rate with confidence interval.

Usage:
    python -m projects.a3_rlaif_constitutional.eval.head_to_head \
        --model_path checkpoints/a3/final/adapter \
        --n_problems 200 \
        --output results/a3-rlaif-constitutional/head_to_head.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from projects.a3_rlaif_constitutional.src.judge import JudgeLLM
from projects.a3_rlaif_constitutional.src.multi_turn_rollout import multi_turn_rollout


def evaluate_head_to_head(
    model_path: str,
    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    n_problems: int = 200,
    constitution: str = "",
) -> dict:
    """
    Head-to-head: 3-turn model vs single-turn baseline.

    Args:
        model_path: Path to trained LoRA adapter.
        base_model_id: Base model ID.
        n_problems: Number of test problems.
        constitution: Constitution text.

    Returns:
        Dict with win_rate, wins, losses, ties, confidence_interval.
    """
    print(f"Loading model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load trained model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    if model_path:
        model = PeftModel.from_pretrained(model, model_path)
    model.eval()

    # Load judge
    judge = JudgeLLM(provider="local", model_id=base_model_id)

    # Load test prompts
    ds = load_dataset("argilla/ultrafeedback-binarized-preferences-cleaned", split="test")
    prompts = [item["prompt"] for item in ds.select(range(min(n_problems, len(ds))))]

    wins = 0
    losses = 0
    ties = 0

    for i, prompt in enumerate(prompts):
        # Single-turn (baseline)
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        single_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        import torch
        inputs = tokenizer(single_prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=1024, temperature=0.7,
                top_p=0.95, do_sample=True, pad_token_id=tokenizer.pad_token_id,
            )
        single_answer = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        # 3-turn (trained)
        trajectory = multi_turn_rollout(
            prompt=prompt, model=model, tokenizer=tokenizer,
            constitution=constitution, max_turns=3,
        )
        revised_answer = trajectory[-1][1]

        # Head-to-head judgment
        winner = judge.head_to_head(prompt, single_answer, revised_answer)

        if winner == "a":
            losses += 1  # Single-turn won
        elif winner == "b":
            wins += 1  # 3-turn won
        else:
            ties += 1

        if (i + 1) % 20 == 0:
            total = wins + losses + ties
            win_rate = wins / max(total, 1)
            print(f"  Processed {i+1}/{n_problems}: W={wins}, L={losses}, T={ties}, WR={win_rate:.2%}")

    total = wins + losses + ties
    win_rate = wins / max(total, 1)

    # Confidence interval (binomial)
    se = math.sqrt(win_rate * (1 - win_rate) / max(total, 1))
    ci_95 = 1.96 * se

    return {
        "win_rate": win_rate,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "total": total,
        "ci_95": ci_95,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--n_problems", type=int, default=200)
    parser.add_argument("--constitution", default="")
    parser.add_argument("--output", default="results/a3-rlaif-constitutional/head_to_head.json")
    args = parser.parse_args()

    # Load constitution
    if not args.constitution:
        const_path = Path(__file__).parent.parent / "data" / "constitution.md"
        if const_path.exists():
            args.constitution = const_path.read_text()

    result = evaluate_head_to_head(
        args.model_path, args.base_model, args.n_problems, args.constitution
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump({
            "project": "a3-rlaif-constitutional",
            "benchmark": "head_to_head",
            "metrics": {
                "win_rate": result["win_rate"],
                "wins": result["wins"],
                "losses": result["losses"],
                "ties": result["ties"],
                "ci_95": result["ci_95"],
            },
            "baselines": {"single_turn": 0.50},
            "target": 0.55,
        }, f, indent=2)

    print(f"\nHead-to-Head Results:")
    print(f"  Win rate: {result['win_rate']:.2%} ± {result['ci_95']:.2%}")
    print(f"  W={result['wins']}, L={result['losses']}, T={result['ties']}")
    print(f"  Results saved to: {output_path}")


if __name__ == "__main__":
    main()
