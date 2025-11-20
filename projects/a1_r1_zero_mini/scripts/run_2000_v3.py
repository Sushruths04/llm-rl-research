#!/usr/bin/env python3
"""A1 GRPO — Full 2000-step training with collapse prevention."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, gc, time, json, torch, torch.nn.functional as F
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
MIN_NEW_TOKENS = 32  # Prevent too-short generations
TEMPERATURE = 0.8  # Lower for more focused generation
TOP_P = 0.9
LR = 1e-5
WARMUP_STEPS = 100
STEPS = 2000
EVAL_EVERY = 100
EVAL_SIZE = 20
SAVE_EVERY = 200
FORMAT_BONUS = 0.5
KL_COEF = 0.01  # KL penalty to prevent collapse

FORMAT_INSTRUCTION = "\n\nSolve the problem step by step. Put your final answer in \\boxed{}."

print("Loading data...")
sys.stdout.flush()
tok = AutoTokenizer.from_pretrained(cfg.model.base_id, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

prompts, answers, held_out = create_datasets(
    datasets=["gsm8k"], total_examples=7473, max_length=1024,
    held_out_size=200, seed=42, tokenizer=tok,
)
prompts = [p + FORMAT_INSTRUCTION for p in prompts]
held_out = [{"prompt": item["prompt"] + FORMAT_INSTRUCTION, "answer": item["answer"]} for item in held_out]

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

def get_lr(step):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    return LR

def evaluate(model, held_out, n=EVAL_SIZE):
    model.eval()
    correct = 0
    format_count = 0
    for item in held_out[:n]:
        inp = tok(item["prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        del inp, out
        extracted = extract_boxed(gen)
        if extracted is not None:
            format_count += 1
            if normalize_answer(extracted) == normalize_answer(item["answer"]):
                correct += 1
    model.train()
    return correct, format_count

metrics = {"steps": [], "rewards": [], "format_bonuses": [], "correct": [], "losses": [], "eval_scores": [], "gen_lengths": []}

print(f"\nTraining {STEPS} steps (G={G}, T={TEMPERATURE}, LR={LR}, KL={KL_COEF})...")
sys.stdout.flush()
t_start = time.time()

for step in range(1, STEPS + 1):
    for pg in opt.param_groups:
        pg["lr"] = get_lr(step)

    idx = torch.randint(0, len(ds), (1,)).item()
    prompt, gold = ds[idx]["prompt"], ds[idx]["answer"]

    model.eval()
    inp = tok(prompt, return_tensors="pt").to(device)
    gens = []
    gen_lengths = []
    for _ in range(G):
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS,
                min_new_tokens=MIN_NEW_TOKENS,  # Prevent collapse
                temperature=TEMPERATURE, top_p=TOP_P, do_sample=True, pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        gens.append(gen)
        gen_lengths.append(len(gen.split()))
        del out
    del inp
    model.train()
    gc.collect()
    torch.cuda.empty_cache()

    rews = [compute_reward(g, gold, FORMAT_BONUS) for g in gens]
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
        
        uniform_lp = torch.full_like(lp, -torch.log(torch.tensor(lp.size(-1), dtype=lp.dtype, device=lp.device)))
        kl = (lp - uniform_lp).mean()
        
        pg_loss = -(tlp.mean() * adv[gi]) + KL_COEF * kl
        tl += pg_loss
        n += 1
        del t, logits, lp, tgt, tlp, pg_loss, kl

    if n > 0: tl /= n
    opt.zero_grad()
    tl.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()

    metrics["steps"].append(step)
    metrics["rewards"].append(rt.mean().item())
    metrics["format_bonuses"].append(has_format / G)
    metrics["correct"].append(is_correct / G)
    metrics["losses"].append(tl.item() if n > 0 else 0.0)
    metrics["gen_lengths"].append(sum(gen_lengths) / len(gen_lengths))

    if step % 10 == 0:
        elapsed = time.time() - t_start
        eta = elapsed / step * (STEPS - step)
        avg_len = sum(gen_lengths) / len(gen_lengths)
        print(f"Step {step}/{STEPS}: reward={rt.mean().item():.3f} format={has_format}/{G} correct={is_correct}/{G} "
              f"loss={tl.item():.4f} lr={get_lr(step):.2e} len={avg_len:.0f} "
              f"gpu={torch.cuda.memory_allocated()/1e9:.2f}GB time={elapsed:.0f}s eta={eta:.0f}s")
        sys.stdout.flush()

    if step % EVAL_EVERY == 0 and held_out:
        print(f"  Evaluating...")
        sys.stdout.flush()
        c, f = evaluate(model, held_out, EVAL_SIZE)
        metrics["eval_scores"].append({"step": step, "correct": c, "format": f, "total": EVAL_SIZE})
        print(f"  Eval: {c}/{EVAL_SIZE} correct, {f}/{EVAL_SIZE} with format")
        sys.stdout.flush()

    if step % SAVE_EVERY == 0:
        ckpt_path = f"checkpoints/a1_2000_v3/adapter_step_{step}"
        model.save_pretrained(ckpt_path)
        print(f"  Saved checkpoint to {ckpt_path}")
        sys.stdout.flush()

print("final evaluation...")
sys.stdout.flush()
c, f = evaluate(model, held_out, EVAL_SIZE)
metrics["eval_scores"].append({"step": "final", "correct": c, "format": f, "total": EVAL_SIZE})
print(f"  Final: {c}/{EVAL_SIZE} correct, {f}/{EVAL_SIZE} with format")
sys.stdout.flush()

print(f"\nDONE! Total time: {time.time()-t_start:.0f}s")
final_path = "checkpoints/a1_2000_v3/final/adapter"
model.save_pretrained(final_path)
print(f"Final adapter saved to {final_path}")

metrics_path = Path("checkpoints/a1_2000_v3/training_metrics.json")
metrics_path.parent.mkdir(parents=True, exist_ok=True)
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"Metrics saved to {metrics_path}")

print(f"steps={STEPS}, G={G}, T={TEMPERATURE}, lr={LR}, warmup={WARMUP_STEPS}, format_bonus={FORMAT_BONUS}, kl={KL_COEF}, min_len={MIN_NEW_TOKENS}")
print(f"total time: {time.time()-t_start:.0f}s, final eval: {c}/{EVAL_SIZE} correct, {f}/{EVAL_SIZE} with format")
