#!/usr/bin/env python3
"""Diagnostic: test each component of the training pipeline in isolation."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, gc, time, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

def step(name, fn):
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print(f"{'='*60}")
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        print(f"  OK ({elapsed:.1f}s)")
        return result
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def gpu_mem():
    return torch.cuda.memory_allocated() / 1e9

# 1. Imports
step("Imports", lambda: True)

# 2. Load config
from shared import load_config
cfg = load_config("projects/a1_r1_zero_mini/configs/run_200steps.yaml")
step("Load config", lambda: True)

# 3. Load tokenizer
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(cfg.model.base_id, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
step("Load tokenizer", lambda: True)

# 4. Load dataset
from projects.a1_r1_zero_mini.src.data import create_datasets
prompts, answers, held_out = create_datasets(
    datasets=["gsm8k"], total_examples=7473, max_length=1024,
    held_out_size=200, seed=42, tokenizer=tok,
)
ds = [{"prompt": p, "answer": a} for p, a in zip(prompts[:5], answers[:5])]
step("Load dataset", lambda: f"Got {len(prompts)} prompts, showing 5")

# 5. Load model (4-bit)
from transformers import BitsAndBytesConfig, AutoModelForCausalLM
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(cfg.model.base_id, quantization_config=bnb,
    torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
step("Load model (4-bit)", lambda: f"GPU: {gpu_mem():.2f} GB")

# 6. Apply LoRA
from peft import LoraConfig, get_peft_model
lora = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.train()
step("Apply LoRA + grad checkpoint", lambda: f"GPU: {gpu_mem():.2f} GB, params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# 7. Tokenize a prompt
prompt = ds[0]["prompt"]
print(f"\n  Prompt length: {len(prompt)} chars")
inp = tok(prompt, return_tensors="pt").to("cuda")
print(f"  Input IDs shape: {inp['input_ids'].shape}")
step("Tokenize prompt", lambda: True)

# 8. Forward pass (training mode)
def test_forward():
    model.train()
    out = model(inp["input_ids"])
    print(f"  Logits shape: {out.logits.shape}")
    return True
step("Forward pass (train mode)", test_forward)

# 9. Backward pass
def test_backward():
    model.train()
    out = model(inp["input_ids"])
    loss = out.logits.mean()
    loss.backward()
    print(f"  Loss: {loss.item():.4f}")
    return True
step("Backward pass", test_backward)

# 10. Generate (THIS IS LIKELY THE BLOCKER)
def test_generate():
    model.eval()
    print("  Calling generate (timeout=30s)...")
    import signal
    class TimeoutError(Exception): pass
    def handler(s, f): raise TimeoutError()
    signal.signal(signal.SIGALRM, handler)
    signal.alarm(30)
    try:
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=64, do_sample=True, pad_token_id=tok.pad_token_id)
        signal.alarm(0)
        text = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  Generated: {text[:100]}...")
        return True
    except TimeoutError:
        print("  TIMEOUT after 30s!")
        return False
    finally:
        model.train()

result = test_generate()
if not result:
    print("\n*** GENERATE IS THE BLOCKER ***")
    print("Trying with greedy decoding...")
    model.eval()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"  Generated: {text[:200]}")
    model.train()

# 11. Full step simulation
def test_full_step():
    model.train()
    gc.collect()
    torch.cuda.empty_cache()

    # Generate
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=128, do_sample=True, pad_token_id=tok.pad_token_id)
    gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"  Generated {len(gen)} chars")
    del out
    gc.collect()
    torch.cuda.empty_cache()

    # Compute loss on generated text
    t = tok.encode(gen, return_tensors="pt").to("cuda")
    print(f"  Tokenized gen: {t.shape}")
    logits = model(t).logits
    print(f"  Forward on gen: {logits.shape}")
    loss = logits.mean()
    loss.backward()
    print(f"  Backward OK")
    return True

step("Full step simulation", test_full_step)

print(f"\n{'='*60}")
print("ALL DIAGNOSTICS PASSED")
print(f"{'='*60}")
