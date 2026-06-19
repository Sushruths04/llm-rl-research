#!/usr/bin/env python3
"""Plug-and-play SFT training script.

Usage:
    1. Edit configs/training_config.yaml
    2. Run: python3 scripts/train.py
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, gc, time, json, math, torch, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from shared import load_config, set_seed
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
from projects.a1_r1_zero_mini.src.reward import extract_boxed, normalize_answer

# Load config
config_path = Path(__file__).parent.parent / "configs" / "training_config.yaml"
with open(config_path) as f:
    cfg = yaml.safe_load(f)

print(f"Loaded config from {config_path}")
print(f"Model: {cfg['model']['base_id']}")
print(f"Dataset: {cfg['data']['dataset']}")
print(f"Steps: {cfg['training']['steps']}")
print()

set_seed(42)
device = torch.device("cuda")

# Extract config values
model_id = cfg["model"]["base_id"]
lora_r = cfg["model"]["lora_r"]
lora_alpha = cfg["model"]["lora_alpha"]

steps = cfg["training"]["steps"]
batch_size = cfg["training"]["batch_size"]
lr = cfg["training"]["learning_rate"]
warmup_steps = cfg["training"]["warmup_steps"]
max_length = cfg["training"]["max_length"]
checkpoint_dir = cfg["training"]["checkpoint_dir"]
resume_from = cfg["training"].get("resume_from", None)

eval_every = cfg["eval"]["eval_every"]
eval_size = cfg["eval"]["eval_size"]
save_every = cfg["eval"]["save_every"]

format_instruction = cfg["data"]["format_instruction"]
dataset_name = cfg["data"]["dataset"]

# Load tokenizer
print("Loading tokenizer...")
sys.stdout.flush()
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

# Load data
print(f"Loading {dataset_name} data...")
sys.stdout.flush()

if dataset_name == "gsm8k":
    ds = load_dataset("openai/gsm8k", "main", split="train")
    sft_data = []
    for item in ds:
        question = item["question"]
        full_answer = item["answer"]
        parts = full_answer.rsplit("####", 1)
        reasoning = parts[0].strip()
        answer = parts[1].strip() if len(parts) > 1 else ""
        boxed_response = f"{reasoning}\n\nThe answer is \\boxed{{{answer}}}."
        sft_data.append({
            "prompt": question + format_instruction,
            "response": boxed_response,
            "answer": answer,
        })
    
    # Held-out eval set
    test_ds = load_dataset("openai/gsm8k", "main", split="test")
    held_out = []
    for i in range(min(eval_size, len(test_ds))):
        item = test_ds[i]
        held_out.append({
            "prompt": item["question"] + format_instruction,
            "answer": item["answer"].split("####")[-1].strip()
        })

elif dataset_name == "math":
    ds = load_dataset("hendrycks/competition_math", split="train")
    sft_data = []
    for item in ds:
        question = item["problem"]
        solution = item["solution"]
        import re
        pattern = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
        match = re.search(pattern, solution)
        answer = match.group(1).strip() if match else solution.strip()
        sft_data.append({
            "prompt": question + format_instruction,
            "response": solution,
            "answer": answer,
        })
    
    test_ds = load_dataset("hendrycks/competition_math", split="test")
    held_out = []
    for i in range(min(eval_size, len(test_ds))):
        item = test_ds[i]
        match = re.search(pattern, item["solution"])
        answer = match.group(1).strip() if match else item["solution"].strip()
        held_out.append({
            "prompt": item["problem"] + format_instruction,
            "answer": answer
        })

elif dataset_name == "custom":
    custom_path = cfg["data"]["custom_path"]
    with open(custom_path) as f:
        raw_data = json.load(f)
    sft_data = []
    for item in raw_data:
        sft_data.append({
            "prompt": item["question"] + format_instruction,
            "response": f"The answer is \\boxed{{{item['answer']}}}.",
            "answer": item["answer"],
        })
    held_out = sft_data[:eval_size]

else:
    raise ValueError(f"Unknown dataset: {dataset_name}")

print(f"Train: {len(sft_data)}, Eval: {len(held_out)}")
sys.stdout.flush()

# Load model
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

print(f"Loading model: {model_id}...")
sys.stdout.flush()

if resume_from:
    from peft import PeftModel
    print(f"  Resuming from: {resume_from}")
    base_model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb,
        torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model = PeftModel.from_pretrained(base_model, resume_from)
    model = model.merge_and_unload()
    # Re-wrap with new LoRA
    lora = LoraConfig(r=lora_r, lora_alpha=lora_alpha, 
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], 
        task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
else:
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb,
        torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    lora = LoraConfig(r=lora_r, lora_alpha=lora_alpha,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)

model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.train()
print(f"  GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB")
sys.stdout.flush()

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

def get_lr(step):
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (steps - warmup_steps)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

def tokenize_sample(prompt, response):
    full_text = prompt + "\n" + response
    tokens = tok(full_text, return_tensors="pt", truncation=True, max_length=max_length)
    prompt_tokens = tok(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    prompt_len = prompt_tokens["input_ids"].shape[1]
    labels = tokens["input_ids"].clone()
    labels[0, :prompt_len] = -100
    return {
        "input_ids": tokens["input_ids"].to(device),
        "attention_mask": tokens["attention_mask"].to(device),
        "labels": labels.to(device),
    }

def evaluate(model, held_out, n=eval_size):
    model.eval()
    correct = 0
    format_count = 0
    for item in held_out[:n]:
        inp = tok(item["prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        del inp, out
        extracted = extract_boxed(gen)
        if extracted is not None:
            format_count += 1
            if normalize_answer(extracted) == normalize_answer(item["answer"]):
                correct += 1
    model.train()
    return correct, format_count

metrics = {"steps": [], "losses": [], "eval_scores": [], "learning_rates": []}
best_acc = 0
best_step = 0

print(f"\nTraining {steps} steps...")
sys.stdout.flush()
t_start = time.time()

for step in range(1, steps + 1):
    current_lr = get_lr(step)
    for pg in opt.param_groups:
        pg["lr"] = current_lr

    batch_idx = torch.randint(0, len(sft_data), (batch_size,)).tolist()
    batch = [sft_data[idx] for idx in batch_idx]

    total_loss = 0.0
    for item in batch:
        sample = tokenize_sample(item["prompt"], item["response"])
        outputs = model(**sample)
        total_loss += outputs.loss
        del sample, outputs

    total_loss /= batch_size
    opt.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()

    gc.collect()
    torch.cuda.empty_cache()

    metrics["steps"].append(step)
    metrics["losses"].append(total_loss.item())
    metrics["learning_rates"].append(current_lr)

    if step % 10 == 0:
        elapsed = time.time() - t_start
        eta = elapsed / step * (steps - step)
        print(f"Step {step}/{steps}: loss={total_loss.item():.4f} lr={current_lr:.2e} "
              f"gpu={torch.cuda.memory_allocated()/1e9:.2f}GB time={elapsed:.0f}s eta={eta:.0f}s")
        sys.stdout.flush()

    if step % eval_every == 0 and held_out:
        print(f"  Evaluating...")
        sys.stdout.flush()
        c, f = evaluate(model, held_out, eval_size)
        acc = c / eval_size
        metrics["eval_scores"].append({"step": step, "correct": c, "format": f, "total": eval_size, "accuracy": acc})
        print(f"  Eval: {c}/{eval_size} correct ({acc:.1%}), {f}/{eval_size} with format")
        
        if acc > best_acc:
            best_acc = acc
            best_step = step
            best_path = f"{checkpoint_dir}/best/adapter"
            model.save_pretrained(best_path)
            print(f"  ** New best model saved (acc={acc:.1%}) **")
        sys.stdout.flush()

    if step % save_every == 0:
        ckpt_path = f"{checkpoint_dir}/adapter_step_{step}"
        model.save_pretrained(ckpt_path)
        print(f"  Saved checkpoint to {ckpt_path}")
        sys.stdout.flush()

print(f"\nFinal evaluation...")
sys.stdout.flush()
c, f = evaluate(model, held_out, eval_size)
acc = c / eval_size
metrics["eval_scores"].append({"step": "final", "correct": c, "format": f, "total": eval_size, "accuracy": acc})
print(f"  Final: {c}/{eval_size} correct ({acc:.1%}), {f}/{eval_size} with format")
sys.stdout.flush()

final_path = f"{checkpoint_dir}/final/adapter"
model.save_pretrained(final_path)
print(f"\nDONE! Total time: {time.time()-t_start:.0f}s")
print(f"Final adapter saved to {final_path}")
print(f"Best model: step {best_step} with accuracy {best_acc:.1%}")

metrics_path = Path(f"{checkpoint_dir}/training_metrics.json")
metrics_path.parent.mkdir(parents=True, exist_ok=True)
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"Metrics saved to {metrics_path}")
