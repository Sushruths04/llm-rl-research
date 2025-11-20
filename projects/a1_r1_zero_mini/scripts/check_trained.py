#!/usr/bin/env python3
"""Check trained model generations after 200 steps."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, gc, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from shared import load_config
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from peft import PeftModel
from projects.a1_r1_zero_mini.src.data import create_datasets
from projects.a1_r1_zero_mini.src.reward import compute_reward, extract_boxed, normalize_answer

cfg = load_config("projects/a1_r1_zero_mini/configs/run_200steps.yaml")
device = torch.device("cuda")

tok = AutoTokenizer.from_pretrained(cfg.model.base_id, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

prompts, answers, held_out = create_datasets(
    datasets=["gsm8k"], total_examples=7473, max_length=1024,
    held_out_size=200, seed=42, tokenizer=tok,
)

# Load base model
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(cfg.model.base_id, quantization_config=bnb,
    torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)

# Load trained adapter
model = PeftModel.from_pretrained(model, "checkpoints/a1/final/adapter")
model.eval()

# Check 5 held-out examples
print("TRAINED MODEL EVALUATION")
correct = 0
for i in range(10):
    item = held_out[i]
    prompt, gold = item["prompt"], item["answer"]
    print(f"\n{'='*60}")
    print(f"Q: {prompt[:100]}...")
    print(f"Gold: {gold}")

    inp = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=256, do_sample=True, pad_token_id=tok.pad_token_id)
    gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Generated: {gen[:200]}...")

    extracted = extract_boxed(gen)
    print(f"Extracted boxed: {extracted}")

    reward = compute_reward(gen, gold, 0.1)
    print(f"Reward: {reward}")
    if reward > 0.5: correct += 1

print(f"\nCorrect: {correct}/10")
