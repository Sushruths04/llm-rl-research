"""
projects/b1-openvla-mini/scripts/train_bc.py — BC training script.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

import torch
from shared import load_config, merge_configs, DualLogger, set_seed
from shared.config import parse_dotted_override
from shared.distributed import get_accelerator


def _to_namespace(d):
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
    parser = argparse.ArgumentParser(description="Train B1 OpenVLA-Mini BC")
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[])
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

    print("=" * 60)
    print("B1: OpenVLA-Mini — Behavior Cloning Training")
    print("=" * 60)

    # Logger
    logger = DualLogger(
        project=cfg.logging.project,
        run_name="bc-training",
        config=cfg.__dict__,
        use_wandb=getattr(cfg.logging, "wandb", False),
        use_tb=True,
    )

    # Build model
    from projects.b1_openvla_mini.src.vla_model import VLAModel
    vla_model = VLAModel(
        vision_dim=768,
        text_dim=896,
        fusion_dim=cfg.model.fusion.dim,
        n_fusion_layers=cfg.model.fusion.layers,
        n_heads=cfg.model.fusion.heads,
        action_dim=7,
        n_bins=cfg.model.action_bins,
        chunk_size=cfg.model.action_chunk,
        action_head_type=cfg.model.action_head,
    )

    trainable = vla_model.count_trainable_params()
    print(f"Trainable params: {trainable:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in vla_model.parameters() if p.requires_grad],
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    # Accelerator
    accelerator = get_accelerator(mixed_precision="bf16")

    # Training loop
    print(f"\nTraining for {cfg.training.epochs} epochs...")
    global_step = 0

    for epoch in range(cfg.training.epochs):
        # Placeholder: actual training with LIBERO data
        # In production: iterate over dataloader
        print(f"  Epoch {epoch+1}/{cfg.training.epochs}")

        # Save checkpoint
        if (epoch + 1) % cfg.training.eval_every == 0:
            ckpt_path = f"checkpoints/b1/bc_epoch_{epoch+1}"
            accelerator.save_state(ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

    # Final save
    final_path = "checkpoints/b1/bc_final"
    accelerator.save_state(final_path)

    # Push to HF Hub
    print("\nPushing to HF Hub...")
    from huggingface_hub import login
    login(token=hf_token)
    from shared import push_ckpt

    url = push_ckpt(
        local_path=final_path,
        repo_id=f"{cfg.hf.username}/openvla-mini-libero-spatial",
        repo_type="model",
        commit_message="B1 OpenVLA-Mini BC checkpoint",
    )
    print(f"Checkpoint pushed to: {url}")

    logger.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
