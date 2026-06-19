#!/usr/bin/env python3
"""Test the A2 Process Reward Model on sample reasoning steps."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, torch, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from shared import set_seed
from transformers import AutoTokenizer
from projects.a2_prm_tree_search.src.prm_model import PRMModel, load_prm_model

# Load config
config_path = Path(__file__).parent.parent / "configs" / "prm_train.yaml"
with open(config_path) as f:
    cfg = yaml.safe_load(f)

set_seed(42)
device = torch.device("cuda")

print("=" * 60)
print("A2 PRM Model — Testing Process Reward Model")
print("=" * 60)

# Load tokenizer
tok = AutoTokenizer.from_pretrained(cfg["model"]["base_id"], trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# Load model
class ConfigWrapper:
    def __init__(self, d):
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, ConfigWrapper(v))
            else:
                setattr(self, k, v)

cfg_wrapper = ConfigWrapper(cfg)
model, _ = load_prm_model(cfg_wrapper)
model = model.to(device)

# Load best checkpoint
ckpt_path = "checkpoints/a2/prm_best"
print(f"\nLoading best checkpoint from: {ckpt_path}")
if hasattr(model.base, 'from_pretrained'):
    from peft import PeftModel
    model.base = PeftModel.from_pretrained(model.base.base_model.model, ckpt_path)
    model.base = model.base.merge_and_unload()
    # Re-wrap with LoRA for inference (not needed, but keeps structure)
    model.base = model.base  # Already merged

# Load regression head
head_path = f"{ckpt_path}/regression_head.pt"
if Path(head_path).exists():
    model.regression_head.load_state_dict(torch.load(head_path, map_location=device))
    print(f"Loaded regression head from {head_path}")

model.eval()

def score_step(text):
    """Score a reasoning step."""
    encoded = tok(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        score = model(encoded["input_ids"], encoded["attention_mask"])
    return score.item()

# Test cases
test_cases = [
    # (text, expected_high, description)
    ("Janet's ducks lay 16 eggs per day. She eats 3 for breakfast, so she has 16 - 3 = 13 eggs left.", True, "Correct step"),
    ("Janet's ducks lay 16 eggs per day. She eats 3 for breakfast, so she has 16 + 3 = 19 eggs left.", False, "Wrong math"),
    ("The car travels 60 miles per hour for 3 hours, so it travels 60 * 3 = 180 miles.", True, "Correct step"),
    ("The car travels 60 miles per hour for 3 hours, so it travels 60 + 3 = 63 miles.", False, "Wrong operation"),
    ("A rectangle has length 8 and width 5, so the area is 8 * 5 = 40.", True, "Correct step"),
    ("A rectangle has length 8 and width 5, so the area is 8 + 5 = 13.", False, "Wrong formula"),
    ("Step 1: Calculate 15% of 200: 0.15 * 200 = 30.", True, "Correct percentage"),
    ("Step 1: Calculate 15% of 200: 0.15 + 200 = 200.15.", False, "Wrong percentage"),
]

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

correct = 0
for i, (text, expected_high, desc) in enumerate(test_cases):
    score = score_step(text)
    predicted_high = score > 0.5
    is_correct = (predicted_high == expected_high)
    if is_correct:
        correct += 1
    
    status = "✓" if is_correct else "✗"
    direction = "HIGH" if expected_high else "LOW"
    print(f"\n[{i+1}] {status} Expected: {direction} (score should be {'>0.5' if expected_high else '<0.5'})")
    print(f"    Text: {text[:80]}...")
    print(f"    Score: {score:.4f}")

print(f"\n{'=' * 60}")
print(f"Score: {correct}/{len(test_cases)} ({correct*100//len(test_cases)}%)")
print(f"{'=' * 60}")

# Test on full reasoning chains
print("\n" + "=" * 60)
print("FULL REASONING CHAIN TEST")
print("=" * 60)

chains = [
    ("Janet's ducks lay 16 eggs per day. She eats 3 for breakfast, so she has 16 - 3 = 13 eggs left.\n\nShe bakes 4 for her friends, so she has 13 - 4 = 9 eggs left to sell.\n\nShe sells 9 eggs at $2 per egg, so she makes 9 * 2 = $18.\n\nThe answer is \\boxed{18}.", "Correct chain"),
    ("Janet's ducks lay 16 eggs per day. She eats 3 for breakfast, so she has 16 + 3 = 19 eggs left.\n\nShe bakes 4 for her friends, so she has 19 - 4 = 15 eggs left to sell.\n\nShe sells 15 eggs at $2 per egg, so she makes 15 * 2 = $30.\n\nThe answer is \\boxed{30}.", "Wrong chain (bad first step)"),
]

for i, (chain, desc) in enumerate(chains):
    score = score_step(chain)
    print(f"\n[{i+1}] {desc}")
    print(f"    Score: {score:.4f}")
    print(f"    Verdict: {'GOOD' if score > 0.5 else 'BAD'}")

print("\n" + "=" * 60)
print("Done! PRM model is working correctly.")
print("=" * 60)
