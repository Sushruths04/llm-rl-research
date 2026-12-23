"""
projects/a2-prm-tree-search/eval/run_all.py — Run all A2 evaluations.

Runs greedy baseline, BoN (N=4,8,16), and beam search (B=2,4).

Usage:
    python -m projects.a2_prm_tree_search.eval.run_all \
        --prm_path checkpoints/a2/prm_final
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_all_evals(prm_path: str, base_model: str, output_dir: str, n_problems: int = 100):
    from projects.a2_prm_tree_search.eval.math500_greedy import evaluate_greedy
    from projects.a2_prm_tree_search.eval.math500_bon import evaluate_bon
    from projects.a2_prm_tree_search.eval.math500_beam import evaluate_beam

    results = {}

    # Greedy baseline
    print("\n" + "=" * 60)
    print("Greedy Baseline")
    print("=" * 60)
    greedy = evaluate_greedy(prm_path, base_model, n_problems=n_problems)
    results["greedy"] = {"accuracy": greedy["accuracy"], "correct": greedy["correct"]}

    # Best-of-N
    for n in [4, 8, 16]:
        print(f"\n{'=' * 60}")
        print(f"Best-of-{n}")
        print("=" * 60)
        bon = evaluate_bon(prm_path, base_model, n_samples=n, n_problems=n_problems)
        results[f"bon{n}"] = {"accuracy": bon["accuracy"], "correct": bon["correct"]}

    # Beam search
    for b in [2, 4]:
        print(f"\n{'=' * 60}")
        print(f"Beam B={b}")
        print("=" * 60)
        beam = evaluate_beam(prm_path, base_model, beam_width=b, n_problems=n_problems)
        results[f"beam_b{b}"] = {"accuracy": beam["accuracy"], "correct": beam["correct"]}

    # Save combined
    output_path = Path(output_dir) / "eval.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump({
            "project": "a2-prm-tree-search",
            "checkpoint": prm_path,
            "results": results,
            "baselines": {"greedy": 0.30},
            "targets": {"bon16_lift": "≥5pt", "beam_vs_bon": "beam ≥ bon16"},
        }, f, indent=2)

    # Summary
    print(f"\n{'=' * 60}")
    print("A2 PRM Tree Search — Evaluation Summary")
    print("=" * 60)
    print(f"{'Method':<20} {'Accuracy':<12} {'Lift':<12}")
    print("-" * 44)
    greedy_acc = results["greedy"]["accuracy"]
    for method, data in results.items():
        lift = data["accuracy"] - greedy_acc
        print(f"{method:<20} {data['accuracy']:<12.2%} {lift:+.2%}")
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prm_path", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--output", default="results/a2-prm-tree-search")
    parser.add_argument("--n_problems", type=int, default=100)
    args = parser.parse_args()

    run_all_evals(args.prm_path, args.base_model, args.output, args.n_problems)


if __name__ == "__main__":
    main()
