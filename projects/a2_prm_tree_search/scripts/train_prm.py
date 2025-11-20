"""PRM training script: trains the Process Reward Model on Math-Shepherd."""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from shared import load_config, merge_configs, DualLogger, set_seed
from shared.config import parse_dotted_override
from shared.distributed import get_accelerator


class PRMDataset(Dataset):
    """Wraps (prompt, label) pairs for PRM training."""

    def __init__(self, data, tokenizer, max_length=4096):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoded = self.tokenizer(
            item["prompt"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.float32),
        }


def collate_fn(batch):
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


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
    parser = argparse.ArgumentParser(description="Train PRM on Math-Shepherd")
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[])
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

    print("A2: Training Process Reward Model")

    logger = DualLogger(
        project=cfg.logging.project,
        run_name="prm-training",
        config=cfg.__dict__,
        use_wandb=getattr(cfg.logging, "wandb", False),
        use_tb=True,
    )

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.base_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\nloading Math-Shepherd dataset...")
    from projects.a2_prm_tree_search.src.data_prm800k import load_prm_dataset

    train_data, val_data = load_prm_dataset(
        dataset_name=cfg.data.dataset,
        max_steps=cfg.data.max_steps,
        max_length=cfg.data.max_length,
        val_split=cfg.data.val_split,
        seed=cfg.training.seed,
        tokenizer=tokenizer,
    )

    train_dataset = PRMDataset(train_data, tokenizer, cfg.data.max_length)
    val_dataset = PRMDataset(val_data, tokenizer, cfg.data.max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    print("loading PRM model...")
    from projects.a2_prm_tree_search.src.prm_model import load_prm_model

    model, _ = load_prm_model(cfg)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.training.lr,
    )

    accelerator = get_accelerator(mixed_precision="no")

    print(f"\ntraining for {cfg.training.epochs} epochs...")
    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(cfg.training.epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(accelerator.device)
            attention_mask = batch["attention_mask"].to(accelerator.device)
            labels = batch["labels"].to(accelerator.device)

            scores = model(input_ids, attention_mask)
            loss = F.binary_cross_entropy(scores, labels)

            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            n_batches += 1
            global_step += 1

            if global_step % 50 == 0:
                logger.log({"train/loss": loss.item()}, step=global_step)
                print(f"  Step {global_step}: loss={loss.item():.4f}")

            if global_step % cfg.training.eval_every == 0:
                # Validation
                model.eval()
                val_loss = 0
                val_correct = 0
                val_total = 0

                with torch.no_grad():
                    for val_batch in val_loader:
                        v_ids = val_batch["input_ids"].to(accelerator.device)
                        v_mask = val_batch["attention_mask"].to(accelerator.device)
                        v_labels = val_batch["labels"].to(accelerator.device)

                        v_scores = model(v_ids, v_mask)
                        v_loss = F.binary_cross_entropy(v_scores, v_labels)
                        val_loss += v_loss.item()

                        # Accuracy (threshold 0.5)
                        preds = (v_scores > 0.5).float()
                        val_correct += (preds == v_labels).sum().item()
                        val_total += v_labels.shape[0]

                model.train()
                avg_val_loss = val_loss / max(len(val_loader), 1)
                val_acc = val_correct / max(val_total, 1)

                logger.log({
                    "val/loss": avg_val_loss,
                    "val/accuracy": val_acc,
                }, step=global_step)

                print(f"  [Eval] Step {global_step}: val_loss={avg_val_loss:.4f}, val_acc={val_acc:.2%}")

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    ckpt_path = "checkpoints/a2/prm_best"
                    accelerator.save_state(ckpt_path)
                    print(f"  Best model saved: {ckpt_path}")

            if global_step % cfg.training.save_every == 0:
                ckpt_path = f"checkpoints/a2/prm_step_{global_step}"
                accelerator.save_state(ckpt_path)
                print(f"  Checkpoint saved: {ckpt_path}")

        avg_epoch_loss = epoch_loss / max(n_batches, 1)
        print(f"Epoch {epoch+1}: avg_loss={avg_epoch_loss:.4f}")

    print("\nsaving final model...")
    final_path = "checkpoints/a2/prm_final"
    accelerator.save_state(final_path)

    # Push to HF Hub
    print("Pushing to HF Hub...")
    from huggingface_hub import login
    login(token=hf_token)
    from shared import push_ckpt

    url = push_ckpt(
        local_path=final_path,
        repo_id=cfg.hf.repo_id,
        repo_type="model",
        commit_message="A2 PRM final checkpoint",
    )
    print(f"PRM pushed to: {url}")

    logger.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
