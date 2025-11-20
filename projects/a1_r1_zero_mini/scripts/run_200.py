#!/usr/bin/env python3
"""A1 GRPO — 200 step verification. Single model, policy gradient."""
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

cfg = load_config("projects/a1_r1_zero_mini/configs/run_200steps.yaml")
set_seed(42)
device = torch.device("cuda")

print("Loading data...")
tok = AutoTokenizer.from_pretrained(cfg.model.base_id, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

prompts, answers, held_out = create_datasets(
    datasets=["gsm8k"], total_examples=7473, max_length=1024,
    held_out_size=200, seed=42, tokenizer=tok,
)
ds = [{"prompt": p, "answer": a} for p, a in zip(prompts, answers)]
print(f"Train: {len(ds)}, Held-out: {len(held_out)}")

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(cfg.model.base_id, quantization_config=bnb,
    torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
lora = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.train()
print(f"  GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-6)

steps = 200
print(f"\nTraining {steps} steps...")
t_start = time.time()
for step in range(1, steps + 1):
    idx = torch.randint(0, len(ds), (1,)).item()
    prompt, gold = ds[idx]["prompt"], ds[idx]["answer"]

    inp = tok(prompt, return_tensors="pt").to(device)
    gens = []
    for _ in range(2):
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=128, do_sample=True, pad_token_id=tok.pad_token_id)
        gens.append(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
        del out
    del inp
    gc.collect()
    torch.cuda.empty_cache()

    rews = [compute_reward(g, gold, 0.1) for g in gens]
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

    if step % 20 == 0:
        elapsed = time.time() - t_start
        print(f"Step {step}/{steps}: reward={rt.mean().item():.3f} loss={tl.item():.4f} gpu={torch.cuda.memory_allocated()/1e9:.2f}GB time={elapsed:.0f}s")

    if step % 50 == 0 and held_out:
        c = 0
        for item in held_out[:10]:
            i = tok(item["prompt"], return_tensors="pt").to(device)
            with torch.no_grad():
                o = model.generate(**i, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
            g = tok.decode(o[0][i["input_ids"].shape[1]:], skip_special_tokens=True)
            del i, o
            e = extract_boxed(g)
            if e and normalize_answer(e) == normalize_answer(item["answer"]): c += 1
        print(f"  Eval: {c}/10")

    if step % 100 == 0:
        model.save_pretrained(f"checkpoints/a1/adapter_step_{step}")
        print(f"  Saved checkpoint")

print(f"\nDONE! Total time: {time.time()-t_start:.0f}s")
model.save_pretrained("checkpoints/a1/final/adapter")
print("Final adapter saved")
