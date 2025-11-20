#!/usr/bin/env python3
"""Step-by-step memory check."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, gc, torch, psutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

def mem():
    p = psutil.Process()
    mi = p.memory_info()
    return f"RSS={mi.rss/1e9:.2f}GB VMS={mi.vms/1e9:.2f}GB GPU={torch.cuda.memory_allocated()/1e9:.2f}GB"

print(f"Start: {mem()}")

from shared import load_config
cfg = load_config("projects/a1_r1_zero_mini/configs/run_200steps.yaml")
print(f"After config: {mem()}")

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(cfg.model.base_id, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
print(f"After tokenizer: {mem()}")

from projects.a1_r1_zero_mini.src.data import create_datasets
prompts, answers, held_out = create_datasets(
    datasets=["gsm8k"], total_examples=7473, max_length=1024,
    held_out_size=200, seed=42, tokenizer=tok,
)
print(f"After dataset: {mem()}")

from transformers import BitsAndBytesConfig, AutoModelForCausalLM
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
print(f"After BnB config: {mem()}")

model = AutoModelForCausalLM.from_pretrained(cfg.model.base_id, quantization_config=bnb,
    torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
print(f"After model load: {mem()}")

from peft import LoraConfig, get_peft_model
lora = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.train()
print(f"After LoRA: {mem()}")

gc.collect()
print(f"After GC: {mem()}")

print("SUCCESS - all steps passed")
