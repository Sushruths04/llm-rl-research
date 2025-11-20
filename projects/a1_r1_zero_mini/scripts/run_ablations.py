"""Two 500-step GRPO ablations: no-format-bonus and high-kl. Saves reward curves as JSON."""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

import torch

from shared import load_config, merge_configs, DualLogger, set_seed
from shared.config import parse_dotted_override


def _to_namespace(d):
    from types import SimpleNamespace
    result = {}
    for key, value in d.items():
        if isinstance(value, dict):
            result[key] = _to_namespace(value)
        elif isinstance(value, list):
            result[key] = [_to_namespace(item) if isinstance(item, dict) else item for item in value]
        else:
            result[key] = value
    return SimpleNamespace(**result)


def run_ablation(
    cfg,
    override_dict: dict,
    label: str,
    steps: int,
    output_path: str,
):
    """Run a single ablation training and save reward curve."""
    cfg_dict = json.loads(json.dumps(cfg.__dict__, default=lambda o: o.__dict__))
    cfg_dict = merge_configs(cfg_dict, override_dict)
    cfg = _to_namespace(cfg_dict)

    cfg.training.steps = steps
    cfg.logging.run_name = f"ablation-{label}"
    cfg.logging.wandb = False

    print(f"ablation={label}, override={override_dict}, steps={steps}")

    set_seed(cfg.training.seed)

    logger = DualLogger(
        project=cfg.logging.project,
        run_name=cfg.logging.run_name,
        config=cfg.__dict__,
        use_wandb=False,
        use_tb=True,
        logdir=getattr(cfg.logging, "logdir", "runs"),
    )

    from shared.distributed import get_accelerator
    accelerator = get_accelerator(mixed_precision="no")

    from projects.a1_r1_zero_mini.src.data import create_datasets
    from projects.a1_r1_zero_mini.src.model_setup import get_tokenizer

    tokenizer = get_tokenizer(cfg.model.base_id)
    train_prompts, train_answers, held_out = create_datasets(
        datasets=getattr(cfg.data, "datasets", ["gsm8k", "math"]),
        total_examples=getattr(cfg.data, "total_examples", 13500),
        max_length=getattr(cfg.data, "max_length", 1024),
        held_out_size=getattr(cfg.data, "held_out_size", 200),
        seed=cfg.training.seed,
        tokenizer=tokenizer,
    )
    print(f"Train: {len(train_prompts)} examples")

    from projects.a1_r1_zero_mini.src.model_setup import load_policy_model, load_reference_model
    policy_model, tokenizer = load_policy_model(cfg)
    ref_model = load_reference_model(cfg)

    from projects.a1_r1_zero_mini.src.generate import VLLMRollout
    rollout_engine = VLLMRollout(
        base_model_id=cfg.model.base_id,
        adapter_path=None,
        max_tokens=cfg.rollout.max_tokens,
        temperature=cfg.rollout.temperature,
        top_p=cfg.rollout.top_p,
        use_vllm=getattr(cfg.rollout, "use_vllm", True),
    )

    from projects.a1_r1_zero_mini.src.reward import compute_reward
    from projects.a1_r1_zero_mini.src.kl_controller import AdaptiveKLController
    from projects.a1_r1_zero_mini.src.grpo_trainer import GRPOTrainer

    kl_ctrl = AdaptiveKLController(
        init_beta=cfg.loss.kl_init_beta,
        target_kl=cfg.loss.target_kl,
        horizon=getattr(cfg.loss, "kl_horizon", 100),
    )

    trainer = GRPOTrainer(
        policy_model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        rollout_engine=rollout_engine,
        reward_fn=compute_reward,
        kl_controller=kl_ctrl,
        config=cfg,
        accelerator=accelerator,
    )

    train_dataset = [
        {"prompt": p, "answer": a}
        for p, a in zip(train_prompts, train_answers)
    ]

    steps_list = []
    rewards_list = []
    kl_list = []

    batch_size = cfg.training.batch_prompts

    for step in range(1, steps + 1):
        batch_indices = torch.randint(0, len(train_dataset), (batch_size,)).tolist()
        batch = [train_dataset[i] for i in batch_indices]

        metrics = trainer.train_step(batch)

        steps_list.append(step)
        rewards_list.append(metrics.get("train/mean_reward", 0.0))
        kl_list.append(metrics.get("train/kl_div", 0.0))

        if step % 50 == 0:
            print(f"  Step {step}/{steps}: "
                  f"reward={metrics.get('train/mean_reward', 0):.4f}, "
                  f"kl={metrics.get('train/kl_div', 0):.4f}, "
                  f"loss={metrics.get('train/loss', 0):.4f}")

        logger.log(metrics, step=step)

    result = {
        "step": steps_list,
        "mean_reward": rewards_list,
        "kl": kl_list,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nAblation '{label}' complete. Curve saved to {out}")
    print(f"  Reward: {rewards_list[0]:.4f} -> {rewards_list[-1]:.4f}")
    print(f"  KL: {kl_list[0]:.4f} -> {kl_list[-1]:.4f}")

    logger.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Base YAML config")
    parser.add_argument("--steps", type=int, default=500, help="Steps per ablation")
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable not set")

    run_ablation(
        cfg,
        override_dict={"loss": {"format_bonus": 0.0}},
        label="no_format_bonus",
        steps=args.steps,
        output_path=f"{args.output_dir}/ablation_format.json",
    )

    run_ablation(
        cfg,
        override_dict={"loss": {"kl_init_beta": 0.5}},
        label="high_kl",
        steps=args.steps,
        output_path=f"{args.output_dir}/ablation_kl.json",
    )

    print("\nAll ablations complete.")


if __name__ == "__main__":
    main()
