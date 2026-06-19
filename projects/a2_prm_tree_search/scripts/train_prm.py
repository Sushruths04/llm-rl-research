#!/usr/bin/env python3
"""
A2 PRM Training — Simplified and fixed version.

Trains a Process Reward Model on Math-Shepherd dataset.
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, gc, time, json, torch, torch.nn.functional as F, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from shared import set_seed

# Load config
config_path = Path(__file__).parent.parent / "configs" / "prm_train.yaml"
with open(config_path) as f:
    cfg = yaml.safe_load(f)

print("=" * 60)
print("A2: PRM Tree Search — Training Process Reward Model")
print("=" * 60)
print(f"Model: {cfg['model']['base_id']}")
print(f"Dataset: {cfg['data']['dataset']}")
print(f"Steps: {cfg['training']['epochs']} epochs, batch={cfg['training']['batch_size']}")
print()

set_seed(cfg["training"]["seed"])
device = torch.device("cuda")

# Load tokenizer
from transformers import AutoTokenizer
print("[1/4] Loading tokenizer...")
tok = AutoTokenizer.from_pretrained(cfg["model"]["base_id"], trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# Load data
print("[2/4] Loading Math-Shepherd dataset...")
from projects.a2_prm_tree_search.src.data_prm800k import load_prm_dataset

train_data, val_data = load_prm_dataset(
    dataset_name=cfg["data"]["dataset"],
    max_steps=cfg["data"]["max_steps"],
    max_length=cfg["data"]["max_length"],
    val_split=cfg["data"]["val_split"],
    seed=cfg["training"]["seed"],
    tokenizer=tok,
)

print(f"  Train: {len(train_data)}, Val: {len(val_data)}")

# Simple dataset class
from torch.utils.data import DataLoader, Dataset

class SimplePRMDataset(Dataset):
    def __init__(self, data, tokenizer, max_length):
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

batch_size = cfg["training"]["batch_size"]
max_length = cfg["data"]["max_length"]

train_dataset = SimplePRMDataset(train_data, tok, max_length)
val_dataset = SimplePRMDataset(val_data, tok, max_length)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

# Load model
print("[3/4] Loading PRM model...")
from projects.a2_prm_tree_search.src.prm_model import load_prm_model

class ConfigWrapper:
    def __init__(self, cfg_dict):
        for k, v in cfg_dict.items():
            if isinstance(v, dict):
                setattr(self, k, ConfigWrapper(v))
            else:
                setattr(self, k, v)

cfg_wrapper = ConfigWrapper(cfg)
model, _ = load_prm_model(cfg_wrapper)
model = model.to(device)

# Optimizer
lr = cfg["training"]["lr"]
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

# Training loop
print(f"\n[4/4] Training for {cfg['training']['epochs']} epochs...")
epochs = cfg["training"]["epochs"]
eval_every = cfg["training"]["eval_every"]
save_every = cfg["training"]["save_every"]
max_grad_norm = cfg["training"]["max_grad_norm"]
checkpoint_dir = "checkpoints/a2"
Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

global_step = 0
best_val_loss = float("inf")
best_val_acc = 0
t_start = time.time()

metrics = {"steps": [], "train_losses": [], "val_losses": [], "val_accs": []}

for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    n_batches = 0

    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        scores = model(input_ids, attention_mask)
        loss = F.binary_cross_entropy(scores, labels.to(scores.dtype))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

        epoch_loss += loss.item()
        n_batches += 1
        global_step += 1

        if global_step % 50 == 0:
            elapsed = time.time() - t_start
            print(f"  Step {global_step}: loss={loss.item():.4f} time={elapsed:.0f}s")
            sys.stdout.flush()
            metrics["steps"].append(global_step)
            metrics["train_losses"].append(loss.item())

        if global_step % eval_every == 0:
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for val_batch in val_loader:
                    v_ids = val_batch["input_ids"].to(device)
                    v_mask = val_batch["attention_mask"].to(device)
                    v_labels = val_batch["labels"].to(device)

                    v_scores = model(v_ids, v_mask)
                    v_loss = F.binary_cross_entropy(v_scores, v_labels.to(v_scores.dtype))
                    val_loss += v_loss.item()

                    preds = (v_scores > 0.5).float()
                    val_correct += (preds == v_labels).sum().item()
                    val_total += v_labels.shape[0]

            model.train()
            avg_val_loss = val_loss / max(len(val_loader), 1)
            val_acc = val_correct / max(val_total, 1)

            metrics["val_losses"].append(avg_val_loss)
            metrics["val_accs"].append(val_acc)

            print(f"  [Eval] Step {global_step}: val_loss={avg_val_loss:.4f}, val_acc={val_acc:.2%}")
            sys.stdout.flush()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = avg_val_loss
                ckpt_path = f"{checkpoint_dir}/prm_best"
                Path(ckpt_path).mkdir(parents=True, exist_ok=True)
                if hasattr(model.base, 'save_pretrained'):
                    model.base.save_pretrained(ckpt_path)
                torch.save(model.regression_head.state_dict(), f"{ckpt_path}/regression_head.pt")
                print(f"  ** Best model saved (acc={val_acc:.2%}) **")
            sys.stdout.flush()

        if global_step % save_every == 0:
            ckpt_path = f"{checkpoint_dir}/prm_step_{global_step}"
            Path(ckpt_path).mkdir(parents=True, exist_ok=True)
            if hasattr(model.base, 'save_pretrained'):
                model.base.save_pretrained(ckpt_path)
            torch.save(model.regression_head.state_dict(), f"{ckpt_path}/regression_head.pt")
            print(f"  Checkpoint saved: {ckpt_path}")
            sys.stdout.flush()

    avg_epoch_loss = epoch_loss / max(n_batches, 1)
    print(f"Epoch {epoch+1}/{epochs}: avg_loss={avg_epoch_loss:.4f}")
    sys.stdout.flush()

# Final save
print(f"\nSaving final model...")
final_path = f"{checkpoint_dir}/prm_final"
Path(final_path).mkdir(parents=True, exist_ok=True)
if hasattr(model.base, 'save_pretrained'):
    model.base.save_pretrained(final_path)
torch.save(model.regression_head.state_dict(), f"{final_path}/regression_head.pt")

# Save metrics
metrics_path = Path(f"{checkpoint_dir}/training_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

total_time = time.time() - t_start
print(f"\n{'=' * 60}")
print("TRAINING SUMMARY")
print(f"{'=' * 60}")
print(f"Total steps: {global_step}")
print(f"Total time: {total_time:.0f}s")
print(f"Best val accuracy: {best_val_acc:.2%}")
print(f"Best val loss: {best_val_loss:.4f}")
print(f"Final model saved to: {final_path}")
print(f"Best model saved to: {checkpoint_dir}/prm_best")
print(f"Metrics saved to: {metrics_path}")
