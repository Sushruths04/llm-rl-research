"""
shared/eval_harness.py — Unified evaluation entry point with registry pattern.

Provides a registry for evaluation benchmarks and a CLI entry point
for running evaluations. Results are written as JSON following a
standardized schema.

Usage:
    # Register an eval benchmark
    from shared.eval_harness import register_eval

    @register_eval("gsm8k")
    def eval_gsm8k(model, tokenizer, **kwargs):
        # ... evaluation logic ...
        return {"accuracy": 0.62, "n_samples": 1319}

    # CLI:
    # python -m shared.eval_harness --project a1-r1-zero-mini \
    #     --benchmark gsm8k --checkpoint checkpoints/final \
    #     --output results/a1-r1-zero-mini/gsm8k.json

Result JSON schema:
{
    "project": "a1-r1-zero-mini",
    "benchmark": "gsm8k",
    "checkpoint": "checkpoints/final",
    "timestamp": "2026-05-18T12:00:00Z",
    "metrics": {"accuracy": 0.62, "n_samples": 1319},
    "baselines": {"qwen-base": 0.50},
    "hyperparams": {"lr": 5e-6, "group_size": 8}
}
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

EVAL_REGISTRY: dict[str, Callable] = {}


def register_eval(name: str):
    """
    Decorator to register an evaluation function in the global registry.

    Args:
        name: Unique name for the benchmark (e.g., "gsm8k", "math500").

    Usage:
        @register_eval("gsm8k")
        def eval_gsm8k(model, tokenizer, **kwargs):
            return {"accuracy": 0.62, "n_samples": 1319}
    """

    def decorator(fn: Callable) -> Callable:
        EVAL_REGISTRY[name] = fn
        return fn

    return decorator


def run_eval(
    benchmark: str,
    project: str,
    checkpoint: str,
    output: str,
    baselines: dict[str, float] | None = None,
    hyperparams: dict[str, Any] | None = None,
    **kwargs,
) -> dict:
    """
    Run a registered evaluation benchmark and write results to JSON.

    Args:
        benchmark: Name of the registered benchmark.
        project: Project identifier (e.g., "a1-r1-zero-mini").
        checkpoint: Path or HF repo ID of the checkpoint being evaluated.
        output: Path to write the results JSON file.
        baselines: Dict of baseline_name -> score for comparison.
        hyperparams: Dict of hyperparameter values for the run.
        **kwargs: Additional arguments passed to the eval function.

    Returns:
        The complete result dict.

    Raises:
        ValueError: If the benchmark is not registered.
    """
    if benchmark not in EVAL_REGISTRY:
        available = ", ".join(sorted(EVAL_REGISTRY.keys()))
        raise ValueError(
            f"Benchmark '{benchmark}' not found. Available: {available}"
        )

    eval_fn = EVAL_REGISTRY[benchmark]
    metrics = eval_fn(**kwargs)

    result = {
        "project": project,
        "benchmark": benchmark,
        "checkpoint": checkpoint,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "baselines": baselines or {},
        "hyperparams": hyperparams or {},
    }

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


def main():
    """CLI entry point for running evaluations."""
    parser = argparse.ArgumentParser(description="Run evaluation benchmarks")
    parser.add_argument("--project", required=True, help="Project identifier")
    parser.add_argument("--benchmark", required=True, help="Benchmark name")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path or HF repo ID")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    parser.add_argument("--baselines", type=str, default=None, help="JSON string of baselines")
    parser.add_argument("--hyperparams", type=str, default=None, help="JSON string of hyperparams")

    args = parser.parse_args()

    baselines = json.loads(args.baselines) if args.baselines else None
    hyperparams = json.loads(args.hyperparams) if args.hyperparams else None

    result = run_eval(
        benchmark=args.benchmark,
        project=args.project,
        checkpoint=args.checkpoint,
        output=args.output,
        baselines=baselines,
        hyperparams=hyperparams,
    )

    print(f"Results written to {args.output}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
