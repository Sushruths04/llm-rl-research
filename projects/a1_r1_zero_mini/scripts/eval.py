"""Run all benchmarks (GSM8K, MATH-500, AIME 2024) for a given checkpoint."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

from projects.a1_r1_zero_mini.eval.run_all import run_all_evals


def main():
    parser = argparse.ArgumentParser(description="Evaluate A1 R1-Zero-Mini")
    parser.add_argument("--model_path", default=None, help="Path to LoRA adapter")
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
