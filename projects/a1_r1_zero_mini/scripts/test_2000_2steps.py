#!/usr/bin/env python3
"""A1 GRPO — 2000 step test (2 steps only)."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, gc, time, torch, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from shared import load_config, set_seed
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from peft import LoraConfig, get_peft_model
from projects.a1_r1_zero_mini.src.data import create_datasets
from projects.a1_r1_zero_mini.src.reward import compute_reward, extract_boxed, normalize_answer

cfg = load_config(str(Path(__file__).parent.parent / "configs" / "run_200steps.yaml"))
set_seed(42)
device = torch.device("cuda")

G = 4
MAX_NEW_TOKENS = 128
TEMPERATURE = 1.2
LR = 1e-5
STEPS = 2  # TEST ONLY

print("Loading data...")
sys.stdout.flush()
tok = AutoTokenizer.from_pretrained(cfg.model.base_id, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

prompts, answers, held_out = create_datasets(
    datasets=["gsm8k"], total_examples=7473, max_length=1024,
    held_out_size=200, seed=42, tokenizer=tok,
)
ds = [{"prompt": p, "answer": a} for p, a in zip(prompts, answers)]
print(f"Train: {len(ds)}, Held-out: {len(held_out)}")
sys.stdout.flush()

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

print("Loading model...")
sys.stdout.flush()
model = AutoModelForCausalLM.from_pretrained(cfg.model.base_id, quantization_config=bnb,
    torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
lora = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.train()
print(f"  GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB")
sys.stdout.flush()

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

print(f"\nTesting {STEPS} steps (G={G}, T={TEMPERATURE})...")
sys.stdout.flush()
t_start = time.time()

for step in range(1, STEPS + 1):
    print(f"  [Step {step}] Starting...")
    sys.stdout.flush()
    
    idx = torch.randint(0, len(ds), (1,)).item()
    prompt, gold = ds[idx]["prompt"], ds[idx]["answer"]

    model.eval()
    inp = tok(prompt, return_tensors="pt").to(device)
    gens = []
    for gi in range(G):
        gen_start = time.time()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE, top_p=0.95, do_sample=True, pad_token_id=tok.pad_token_id)
        gens.append(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
        print(f"    Gen {gi+1}/{G}: {time.time()-gen_start:.1f}s")
        sys.stdout.flush()
        del out
    del inp
    model.train()
    gc.collect()
    torch.cuda.empty_cache()

    rews = [compute_reward(g, gold, 0.1) for g in gens]
    has_format = sum(1 for r in rews if r > 0)
    is_correct = sum(1 for r in rews if r >= 1.0)
    rt = torch.tensor(rews, device=device)
    adv = (rt - rt.mean()) / (rt.std() + 1e-8)

    tl, n = 0.0, 0
    for gi, gen in enumerate(gens):
        t = tok.encode(gen, return_tensors="pt").to(device)
        sl = t.size(1)
        if sl < 2: del t; continue
        logits = model(t).logits
        lp = F.log_softmax(logits, dim=-1)[0, :-1, :]
        tgt = t[0, 1:]
        tlp = torch.gather(lp, -1, tgt.unsqueeze(-1)).squeeze(-1)
        pg_loss = -(tlp.mean() * adv[gi])
        tl += pg_loss
        n += 1
        del t, logits, lp, tgt, tlp, pg_loss

    if n > 0: tl /= n
    opt.zero_grad()
    tl.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()

    elapsed = time.time() - t_start
    print(f"  [Step {step}] DONE: reward={rt.mean().item():.3f} format={has_format}/{G} correct={is_correct}/{G} loss={tl.item():.4f} time={elapsed:.0f}s")
    sys.stdout.flush()

print(f"\nTEST PASSED! 2 steps completed in {time.time()-t_start:.0f}s")
print("Ready for full 2000-step run.")
