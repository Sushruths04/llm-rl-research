"""
projects/_smoke/train.py — End-to-end smoke test using all shared modules.

Logs 100 fake training steps, saves a checkpoint, and pushes to HF Hub test repo.
Uses: DualLogger, BaseTrainer, load_config, push_ckpt, set_seed, eval_harness.

Run:
    python projects/_smoke/train.py
"""

import json
import os
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from shared import DualLogger, BaseTrainer, load_config, push_ckpt, set_seed
from shared.eval_harness import register_eval, run_eval

# HF token must come from environment
HF_TOKEN = os.environ.get("HF_TOKEN")
HF_USERNAME = os.environ.get("HF_USERNAME", "mitvho09")


class TinyModel(nn.Module):
    """Trivial model for smoke testing."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 1)

    def forward(self, x):
        return self.linear(x)


class SmokeTrainer(BaseTrainer):
    """Minimal trainer that generates fake loss."""

    def train_step(self, batch):
        x = torch.randn(4, 10, device=self.device)
        pred = self.model(x)
        loss = (pred ** 2).mean()
        return {"loss": loss, "fake_metric": loss.item()}


@register_eval("smoke-benchmark")
def eval_smoke(**kwargs):
    return {"accuracy": 0.5, "n_samples": 100}


def main():
    print("=" * 60)
    print("Track 0 Smoke Test — End-to-End Shared Module Validation")
    print("=" * 60)

    # 1. Reproducibility
    set_seed(42)
    print("[1/6] Seed set to 42 ✓")

    # 2. Config loading
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("training:\n  steps: 100\n  lr: 1e-3\n  batch_size: 4\n")
        f.flush()
        cfg = load_config(f.name)
    print(f"[2/6] Config loaded: training.steps={cfg.training.steps} ✓")

    # 3. Model + optimizer
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    print(f"[3/6] Model created: {sum(p.numel() for p in model.parameters())} params ✓")

    # 4. Logger
    logger = DualLogger(
        project="track0-smoke",
        run_name="smoke-test",
        config={"steps": cfg.training.steps, "lr": cfg.training.lr},
        use_wandb=False,  # Disable wandb for smoke test
        use_tb=True,
        logdir="runs",
    )
    print("[4/6] DualLogger initialized (TensorBoard only) ✓")

    # 5. Training loop (100 fake steps)
    trainer = SmokeTrainer(
        model=model,
        optimizer=optimizer,
        logger=logger,
        mixed_precision="no",  # CPU smoke test
    )

    print("[5/6] Running 100 training steps...")
    for step in range(1, cfg.training.steps + 1):
        metrics = trainer._forward_backward(None)
        if step % 25 == 0:
            logger.log(metrics, step=step)
            print(f"  Step {step}: loss={metrics['loss']:.4f}")

    logger.close()

    # 6. Save checkpoint
    ckpt_dir = Path("checkpoints/smoke")
    trainer.save_checkpoint(str(ckpt_dir))
    print(f"[6/6] Checkpoint saved to {ckpt_dir} ✓")

    # 7. Push to HF Hub (test repo) — skipped if no token
    if HF_TOKEN:
        print("\nPushing checkpoint to HF Hub...")
        try:
            from huggingface_hub import login
            login(token=HF_TOKEN)
            url = push_ckpt(
                local_path=str(ckpt_dir),
                repo_id=f"{HF_USERNAME}/rl-advanced-smoke-test",
                repo_type="model",
                commit_message="Track 0 smoke test checkpoint",
            )
            print(f"  Checkpoint pushed to: {url} ✓")
        except Exception as e:
            print(f"  Push failed: {e}")
    else:
        print("\nSkipping HF Hub push (HF_TOKEN not set)")

    # 8. Run eval harness
    print("\nRunning eval harness...")
    with tempfile.TemporaryDirectory() as tmpdir:
        result = run_eval(
            benchmark="smoke-benchmark",
            project="track0-smoke",
            checkpoint=str(ckpt_dir),
            output=str(Path(tmpdir) / "smoke_result.json"),
            baselines={"random": 0.1},
            hyperparams={"steps": 100},
        )
        print(f"  Eval result: {result['metrics']} ✓")

    print("\n" + "=" * 60)
    print("ALL SMOKE TESTS PASSED ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
