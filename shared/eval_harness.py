"""Benchmark registry and CLI for running evaluations, writing results as JSON."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

EVAL_REGISTRY: dict[str, Callable] = {}


def register_eval(name: str):
    """Decorator to register an evaluation function in the global registry."""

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
    """Run a registered benchmark and write results to JSON."""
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
