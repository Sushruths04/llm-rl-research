"""
projects/a3-rlaif-constitutional/scripts/train.py — A3 training script.

Wires together: data, judge, model, multi-turn rollout, reward, GRPO trainer.

Usage:
    python projects/a3-rlaif-constitutional/scripts/train.py \
        --config configs/base.yaml
"""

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
    parser = argparse.ArgumentParser(description="Train A3 RLAIF Constitutional")
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--resume_from", default=None)
    args = parser.parse_args()

    # Load config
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

    print("=" * 60)
    print("A3: RLAIF Constitutional — Training")
    print("=" * 60)

    # Logger
    logger = DualLogger(
        project=cfg.logging.project,
        run_name="rlaif-training",
        config=cfg.__dict__,
        use_wandb=getattr(cfg.logging, "wandb", False),
        use_tb=True,
    )

    # Load constitution
    const_path = PROJECT_ROOT / "data" / "constitution.md"
    constitution = const_path.read_text() if const_path.exists() else ""

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.base_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load data
    print("\n[1/6] Loading prompts...")
    from datasets import load_dataset
    ds = load_dataset(cfg.data.dataset, split="train")
    prompts = [item["prompt"] for item in ds.select(range(min(cfg.data.n_prompts, len(ds))))]
    print(f"  Loaded {len(prompts)} prompts")

    # Load models
    print("\n[2/6] Loading models...")
    from projects.a1_r1_zero_mini.src.model_setup import load_policy_model, load_reference_model

    policy_model, _ = load_policy_model(cfg)
    ref_model = load_reference_model(cfg)

    # Initialize judge
    print("\n[3/6] Initializing judge...")
    from projects.a3_rlaif_constitutional.src.judge import JudgeLLM
    judge = JudgeLLM(
        provider=cfg.judge.provider,
        model_id=cfg.judge.model_id,
        cache_dir=cfg.judge.cache_dir,
    )

    # Initialize rollout engine
    print("\n[4/6] Initializing rollout engine...")
    from projects.a1_r1_zero_mini.src.generate import VLLMRollout
    rollout_engine = VLLMRollout(
        base_model_id=cfg.model.base_id,
        max_tokens=cfg.rollout.max_tokens,
        temperature=cfg.rollout.temperature,
        top_p=cfg.rollout.top_p,
        use_vllm=getattr(cfg.rollout, "use_vllm", True),
    )

    # Initialize KL controller
    from projects.a1_r1_zero_mini.src.kl_controller import AdaptiveKLController
    kl_ctrl = AdaptiveKLController(
        init_beta=cfg.loss.kl_init_beta,
        target_kl=cfg.loss.target_kl,
        horizon=getattr(cfg.loss, "kl_horizon", 100),
    )

    # Initialize GRPO trainer (reuses A1 trainer)
    print("\n[5/6] Initializing GRPO trainer...")
    from projects.a1_r1_zero_mini.src.grpo_trainer import GRPOTrainer
    from projects.a3_rlaif_constitutional.src.reward_constitutional import compute_reward

    trainer = GRPOTrainer(
        policy_model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        rollout_engine=rollout_engine,
        reward_fn=lambda gen, gold, bonus: compute_reward(
            [("answer", gen)], judge, gold, constitution, cfg.loss.length_penalty
        ),
        kl_controller=kl_ctrl,
        config=cfg,
        accelerator=get_accelerator(mixed_precision="no"),
    )

    # Create dataset
    train_dataset = [{"prompt": p, "answer": p} for p in prompts]

    # Training loop
    print(f"\n[6/6] Training for {cfg.training.steps} steps...")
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
                      f"kl={metrics.get('train/kl_div', 0):.4f}")

        if step % eval_every == 0:
            print(f"  [Eval] Step {step}...")

        if step % save_every == 0:
            ckpt_path = f"checkpoints/a3/step_{step}"
            trainer.save_checkpoint(ckpt_path)
            from projects.a1_r1_zero_mini.src.model_setup import save_adapter
            save_adapter(policy_model, ckpt_path + "/adapter")
            rollout_engine.reload_adapter(ckpt_path + "/adapter")
            print(f"  Checkpoint saved: {ckpt_path}")

    # Final save
    final_ckpt = "checkpoints/a3/final"
    trainer.save_checkpoint(final_ckpt)
    from projects.a1_r1_zero_mini.src.model_setup import save_adapter
    save_adapter(policy_model, final_ckpt + "/adapter")

    # Push to HF Hub
    print("\nPushing adapter to HF Hub...")
    from huggingface_hub import login
    login(token=hf_token)
    from shared import push_ckpt

    url = push_ckpt(
        local_path=final_ckpt + "/adapter",
        repo_id=cfg.hf.repo_id,
        repo_type="model",
        commit_message="A3 RLAIF Constitutional final adapter",
    )
    print(f"Adapter pushed to: {url}")

    logger.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
