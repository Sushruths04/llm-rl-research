"""A1 R1-Zero-Mini GRPO training script."""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

import torch

from shared import load_config, merge_configs, DualLogger, set_seed
from shared.config import parse_dotted_override
from shared.distributed import get_accelerator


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


def main():
    parser = argparse.ArgumentParser(description="Train R1-Zero-Mini with GRPO")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--override", action="append", default=[],
                        help="Dotted override (e.g., training.lr=1e-5)")
    parser.add_argument("--resume_from", default=None,
                        help="Path to checkpoint to resume from")

    args = parser.parse_args()

    cfg = load_config(args.config)
    for override_str in args.override:
        override_dict = parse_dotted_override(override_str)
        cfg_dict = json.loads(json.dumps(cfg.__dict__, default=lambda o: o.__dict__))
        cfg_dict = merge_configs(cfg_dict, override_dict)
        cfg = _to_namespace(cfg_dict)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable not set")

    set_seed(cfg.training.seed)

    print(f"model={cfg.model.base_id}, lora_rank={cfg.model.lora_rank}, "
          f"steps={cfg.training.steps}, batch={cfg.training.batch_prompts}, "
          f"group_size={cfg.training.group_size}, lr={cfg.training.lr}")

    logger = DualLogger(
        project=cfg.logging.project,
        run_name=getattr(cfg.logging, "run_name", "default"),
        config=cfg.__dict__,
        use_wandb=getattr(cfg.logging, "wandb", False),
        use_tb=True,
        logdir=getattr(cfg.logging, "logdir", "runs"),
    )

    accelerator = get_accelerator(
        mixed_precision="no",  # 4-bit models handle their own precision
    )

    print("loading datasets...")
    from projects.a1_r1_zero_mini.src.data import create_datasets

    if getattr(cfg.data, "n_train", None) is not None and cfg.data.n_train < 100:
        # Smoke test: create dummy data
        print("  Smoke test mode — using dummy data")
        train_prompts = [
            f"What is {i} + {i}? Think step by step."
            for i in range(cfg.data.n_train)
        ]
        train_answers = [str(2 * i) for i in range(cfg.data.n_train)]
        held_out = []
    else:
        print("  Loading GSM8K and MATH datasets...")
        # Load tokenizer first for prompt formatting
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
        print(f"  Train: {len(train_prompts)} examples")
        print(f"  Held-out: {len(held_out)} examples")

    print("loading models...")
    from projects.a1_r1_zero_mini.src.model_setup import (
        load_policy_model,
        load_reference_model,
        get_tokenizer,
    )

    policy_model, tokenizer = load_policy_model(cfg)
    ref_model = load_reference_model(cfg)

    print("initializing rollout engine...")
    from projects.a1_r1_zero_mini.src.generate import VLLMRollout

    rollout_engine = VLLMRollout(
        base_model_id=cfg.model.base_id,
        adapter_path=None,
        max_tokens=cfg.rollout.max_tokens,
        temperature=cfg.rollout.temperature,
        top_p=cfg.rollout.top_p,
        use_vllm=getattr(cfg.rollout, "use_vllm", True),
    )
    print(f"  rollout engine ready (vLLM={rollout_engine.use_vllm})")

    from projects.a1_r1_zero_mini.src.reward import compute_reward
    from projects.a1_r1_zero_mini.src.kl_controller import AdaptiveKLController

    kl_ctrl = AdaptiveKLController(
        init_beta=cfg.loss.kl_init_beta,
        target_kl=cfg.loss.target_kl,
        horizon=getattr(cfg.loss, "kl_horizon", 100),
    )
    print(f"  kl_controller: beta={kl_ctrl.value}, target={cfg.loss.target_kl}")

    from projects.a1_r1_zero_mini.src.grpo_trainer import GRPOTrainer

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

    print(f"starting training: {cfg.training.steps} steps")

    batch_size = cfg.training.batch_prompts
    eval_every = cfg.training.eval_every
    save_every = cfg.training.save_every

    for step in range(1, cfg.training.steps + 1):
        batch_indices = torch.randint(0, len(train_dataset), (batch_size,)).tolist()
        batch = [train_dataset[i] for i in batch_indices]

        metrics = trainer.train_step(batch)

        if step % 10 == 0:
            logger.log(metrics, step=step)
            if step % 50 == 0:
                print(f"Step {step}/{cfg.training.steps}: "
                      f"loss={metrics.get('train/loss', 0):.4f}, "
                      f"reward={metrics.get('train/mean_reward', 0):.3f}, "
                      f"kl={metrics.get('train/kl_div', 0):.4f}, "
                      f"cot_len={metrics.get('train/mean_cot_length', 0):.0f}")

        if held_out and step % eval_every == 0:
            print(f"\n  [Eval] Step {step}...")
            # Quick eval on held-out set
            eval_prompts = [item["prompt"] for item in held_out[:20]]
            eval_answers = [item["answer"] for item in held_out[:20]]
            eval_gens = rollout_engine.generate(eval_prompts, n=1)

            correct = 0
            for i, gens in enumerate(eval_gens):
                gen = gens[0]
                from projects.a1_r1_zero_mini.src.reward import extract_boxed, normalize_answer
                extracted = extract_boxed(gen)
                if extracted and normalize_answer(extracted) == normalize_answer(eval_answers[i]):
                    correct += 1

            eval_acc = correct / max(len(eval_answers), 1)
            logger.log({"eval/held_out_accuracy": eval_acc}, step=step)
            print(f"  Held-out accuracy: {eval_acc:.2%}")

        if step % save_every == 0:
            ckpt_path = f"checkpoints/a1/step_{step}"
            trainer.save_checkpoint(ckpt_path)
            # Also save LoRA adapter
            from projects.a1_r1_zero_mini.src.model_setup import save_adapter
            adapter_path = f"checkpoints/a1/adapter_step_{step}"
            save_adapter(policy_model, adapter_path)
            # Reload adapter in rollout engine
            rollout_engine.reload_adapter(adapter_path)
            print(f"  Checkpoint saved: {ckpt_path}")

    print("training complete")

    final_ckpt = "checkpoints/a1/final"
    trainer.save_checkpoint(final_ckpt)
    from projects.a1_r1_zero_mini.src.model_setup import save_adapter
    save_adapter(policy_model, final_ckpt + "/adapter")

    print("pushing adapter to HF Hub...")
    from huggingface_hub import login
    login(token=hf_token)
    from shared import push_ckpt

    url = push_ckpt(
        local_path=final_ckpt + "/adapter",
        repo_id=cfg.hf.repo_id,
        repo_type="model",
        commit_message="A1 R1-Zero-Mini final adapter",
    )
    print(f"Adapter pushed to: {url}")

    logger.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
