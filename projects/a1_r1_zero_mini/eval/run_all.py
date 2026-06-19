"""
projects/a1-r1-zero-mini/eval/run_all.py — Run all A1 evaluations.

Runs GSM8K, MATH-500, and AIME 2024 evaluations and writes combined results.

Usage:
    python -m projects.a1_r1_zero_mini.eval.run_all \
        --model_path checkpoints/a1/final/adapter \
        --output results/a1-r1-zero-mini/
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_all_evals(
    model_path: str,
    base_model: str = "Qwen/Qwen2.5-Math-1.5B",
    output_dir: str = "results/a1-r1-zero-mini",
):
    """Run all evaluations and return combined results."""
    from projects.a1_r1_zero_mini.eval.gsm8k import evaluate_gsm8k
    from projects.a1_r1_zero_mini.eval.math500 import evaluate_math500
    from projects.a1_r1_zero_mini.eval.aime2024 import evaluate_aime2024

    results = {}

    # GSM8K
    print("\n" + "=" * 60)
    print("GSM8K Evaluation")
    print("=" * 60)
    gsm8k_result = evaluate_gsm8k(
        model_path=model_path,
        base_model_id=base_model,
    )
    results["gsm8k"] = {
        "accuracy": gsm8k_result["accuracy"],
        "n_samples": gsm8k_result["n_samples"],
        "correct": gsm8k_result["correct"],
        "mean_cot_length": gsm8k_result["mean_cot_length"],
    }

    # MATH-500
    print("\n" + "=" * 60)
    print("MATH-500 Evaluation")
    print("=" * 60)
    math500_result = evaluate_math500(
        model_path=model_path,
        base_model_id=base_model,
    )
    results["math500"] = {
        "accuracy": math500_result["accuracy"],
        "n_samples": math500_result["n_samples"],
        "correct": math500_result["correct"],
        "level_accuracy": math500_result["level_accuracy"],
    }

    # AIME 2024
    print("\n" + "=" * 60)
    print("AIME 2024 Evaluation")
    print("=" * 60)
    aime_result = evaluate_aime2024(
        model_path=model_path,
        base_model_id=base_model,
    )
    results["aime2024"] = {
        "accuracy": aime_result["accuracy"],
        "n_samples": aime_result["n_samples"],
        "correct": aime_result["correct"],
    }

    # Save combined results
    output_path = Path(output_dir) / "eval.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    combined = {
        "project": "a1-r1-zero-mini",
        "checkpoint": model_path or "base",
        "results": results,
        "baselines": {
            "gsm8k": {"qwen-base-cot": 0.50},
            "math500": {"qwen-base-cot": 0.30},
            "aime2024": {"qwen-base-cot": 0.0},
        },
        "targets": {
            "gsm8k": 0.60,
            "math500": 0.40,
            "aime2024": "5/30",
        },
    }

    with open(output_path, "w") as f:
        json.dump(combined, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("A1 R1-Zero-Mini — Evaluation Summary")
    print("=" * 60)
    print(f"{'Benchmark':<15} {'Accuracy':<12} {'Correct':<12} {'Target':<12}")
    print("-" * 51)
    print(f"{'GSM8K':<15} {results['gsm8k']['accuracy']:<12.2%} "
          f"{results['gsm8k']['correct']}/{results['gsm8k']['n_samples']:<6} "
          f"{'≥60%':<12}")
    print(f"{'MATH-500':<15} {results['math500']['accuracy']:<12.2%} "
          f"{results['math500']['correct']}/{results['math500']['n_samples']:<6} "
          f"{'≥40%':<12}")
    print(f"{'AIME 2024':<15} {results['aime2024']['accuracy']:<12.2%} "
          f"{results['aime2024']['correct']}/{results['aime2024']['n_samples']:<6} "
          f"{'≥5/30':<12}")
    print(f"\nResults saved to: {output_path}")

    return combined


def main():
    parser = argparse.ArgumentParser(description="Run all A1 evaluations")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--output", default="results/a1-r1-zero-mini")

    args = parser.parse_args()

    run_all_evals(
        model_path=args.model_path,
        base_model=args.base_model,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
