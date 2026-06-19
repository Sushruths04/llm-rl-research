#!/usr/bin/env python3
"""Test any trained model on custom problems.

Usage:
    python3 scripts/test_model.py                           # Uses best checkpoint from config
    python3 scripts/test_model.py --checkpoint path/to/adapter  # Specific checkpoint
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, argparse, torch, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from shared import load_config, set_seed
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from peft import PeftModel
from projects.a1_r1_zero_mini.src.reward import extract_boxed, normalize_answer

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, default=None, help="Path to adapter checkpoint")
parser.add_argument("--config", type=str, default=None, help="Path to training config")
args = parser.parse_args()

# Load config to get model ID
config_path = Path(args.config) if args.config else Path(__file__).parent.parent / "configs" / "training_config.yaml"
with open(config_path) as f:
    cfg = yaml.safe_load(f)

model_id = cfg["model"]["base_id"]
checkpoint = args.checkpoint or f"{cfg['training']['checkpoint_dir']}/best/adapter"
format_instruction = cfg["data"]["format_instruction"]

set_seed(42)
device = torch.device("cuda")

print(f"Model: {model_id}")
print(f"Checkpoint: {checkpoint}")
print()

tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

print("Loading model...")
base_model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb,
    torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
model = PeftModel.from_pretrained(base_model, checkpoint)
model.eval()

def ask(question):
    prompt = question + format_instruction
    inp = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
    gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    extracted = extract_boxed(gen)
    return gen, extracted

# Test problems
problems = [
    ("If a pizza is cut into 8 slices and you eat 3 slices, how many slices are left?", "5"),
    ("A store sells apples for $2 each. If you buy 5 apples, how much do you pay?", "10"),
    ("What is 15% of 200?", "30"),
    ("If a car travels 60 miles per hour for 3 hours, how far does it travel?", "180"),
    ("A rectangle has length 8 and width 5. What is its area?", "40"),
]

print("=" * 70)
print("TEST RESULTS")
print("=" * 70)

correct = 0
for i, (q, gold) in enumerate(problems):
    gen, extracted = ask(q)
    is_correct = extracted and normalize_answer(extracted) == normalize_answer(gold)
    if is_correct:
        correct += 1
    status = "✓" if is_correct else "✗"
    print(f"\n[{i+1}] {status} Gold: {gold}")
    if extracted:
        print(f"    Model: \\boxed{{{extracted}}}")
    else:
        print(f"    Model: (no boxed answer)")

print(f"\n{'=' * 70}")
print(f"Score: {correct}/{len(problems)} ({correct*100//len(problems)}%)")
print(f"{'=' * 70}")
