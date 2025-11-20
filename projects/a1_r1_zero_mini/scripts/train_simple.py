"""Minimal GRPO on 8GB GPU: load base once, clone frozen weights as ref, then add LoRA."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

import gc
import copy
import torch
import torch.nn.functional as F

from shared import load_config, merge_configs, DualLogger, set_seed
from shared.config import parse_dotted_override


def _to_namespace(d):
    from types import SimpleNamespace
    result = {}
    for key, value in d.items():
        if isinstance(value, dict):
            result[key] = _to_namespace(value)
        elif isinstance(value, list):
            result[key] = [_to_namespace(item) if isinstance(item, dict) else item for item in value]
        else:
            result[key] = value
    return SimpleNamespace(**result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config)
    for override_str in args.override:
        override_dict = parse_dotted_override(override_str)
        cfg_dict = json.loads(json.dumps(cfg.__dict__, default=lambda o: o.__dict__))
        cfg_dict = merge_configs(cfg_dict, override_dict)
        cfg = _to_namespace(cfg_dict)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN not set")

    set_seed(cfg.training.seed)
    device = torch.device("cuda")

    print(f"steps={cfg.training.steps}, batch={cfg.training.batch_prompts}, G={cfg.training.group_size}, lr={cfg.training.lr}")

    logger = DualLogger(
        project=cfg.logging.project,
        run_name=getattr(cfg.logging, "run_name", "simple"),
        config=cfg.__dict__,
        use_wandb=False,
        use_tb=True,
        logdir=getattr(cfg.logging, "logdir", "runs"),
    )

    print("loading data...")
    from projects.a1_r1_zero_mini.src.data import create_datasets
    from projects.a1_r1_zero_mini.src.model_setup import get_tokenizer

    tokenizer = get_tokenizer(cfg.model.base_id)
    train_prompts, train_answers, held_out = create_datasets(
        datasets=["gsm8k"],
        total_examples=7473,
        max_length=1024,
        held_out_size=200,
        seed=cfg.training.seed,
        tokenizer=tokenizer,
    )
    print(f"  Train: {len(train_prompts)}, Held-out: {len(held_out)}")

    print("loading base model...")
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model.base_id, quantization_config=bnb, torch_dtype=torch.bfloat16,
        device_map="cuda", trust_remote_code=True,
    )
    print(f"  GPU after base: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("creating ref model (frozen clone)...")
    ref_model = copy.deepcopy(base_model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    print(f"  GPU after ref: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("adding LoRA to policy model...")
    lora_config = LoraConfig(
        r=cfg.model.lora_rank,
        lora_alpha=cfg.model.lora_alpha,
        lora_dropout=getattr(cfg.model, "lora_dropout", 0.05),
        target_modules=getattr(cfg.model, "target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    policy_model = get_peft_model(base_model, lora_config)
    policy_model.enable_input_require_grads()
    policy_model.gradient_checkpointing_enable()
    policy_model.train()

    trainable = [p for p in policy_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.training.lr)

    trainable_params = sum(p.numel() for p in trainable)
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  GPU total: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("setting up rollout + reward...")
    from projects.a1_r1_zero_mini.src.reward import compute_reward

    def generate(prompts, n=1):
        generations = []
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            batch_responses = []
            for _ in range(n):
                with torch.no_grad():
                    outputs = policy_model.generate(
                        **inputs, max_new_tokens=cfg.rollout.max_tokens,
                        temperature=cfg.rollout.temperature, top_p=cfg.rollout.top_p,
                        do_sample=True, pad_token_id=tokenizer.pad_token_id,
                    )
                resp = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                batch_responses.append(resp)
                del outputs
            generations.append(batch_responses)
            del inputs
        return generations

    from projects.a1_r1_zero_mini.src.kl_controller import AdaptiveKLController
    kl_ctrl = AdaptiveKLController(
        init_beta=cfg.loss.kl_init_beta, target_kl=cfg.loss.target_kl,
        horizon=getattr(cfg.loss, "kl_horizon", 100),
    )

    train_dataset = [{"prompt": p, "answer": a} for p, a in zip(train_prompts, train_answers)]
    batch_size = cfg.training.batch_prompts
    G = cfg.training.group_size
    clip_eps = cfg.loss.clip_eps
    format_bonus = cfg.loss.format_bonus

    print(f"training {cfg.training.steps} steps...")

    for step in range(1, cfg.training.steps + 1):
        batch_indices = torch.randint(0, len(train_dataset), (batch_size,)).tolist()
        batch = [train_dataset[i] for i in batch_indices]

        prompts = [item["prompt"] for item in batch]
        gold_answers = [item["answer"] for item in batch]

        generations = generate(prompts, n=G)

        rewards = []
        cot_lengths = []
        format_rates = []
        for b in range(batch_size):
            prompt_rewards = []
            for g in range(G):
                gen = generations[b][g]
                r = compute_reward(gen, gold_answers[b], format_bonus)
                prompt_rewards.append(r)
                cot_lengths.append(len(tokenizer.encode(gen)))
                format_rates.append(1.0 if "\\boxed{" in gen else 0.0)
            rewards.append(prompt_rewards)

        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        mean_r = rewards_tensor.mean(dim=1, keepdim=True)
        std_r = rewards_tensor.std(dim=1, keepdim=True)
        advantages = (rewards_tensor - mean_r) / (std_r + 1e-8)

        gc.collect()
        torch.cuda.empty_cache()

        total_loss = torch.tensor(0.0, device=device)
        total_kl = torch.tensor(0.0, device=device)
        total_clip_frac = torch.tensor(0.0, device=device)
        n_tokens = 0

        for b in range(batch_size):
            for g in range(G):
                gen = generations[b][g]
                adv = advantages[b, g]

                tokens = tokenizer.encode(gen, return_tensors="pt").to(device)
                seq_len = tokens.size(1)
                if seq_len < 2:
                    del tokens
                    continue

                with torch.no_grad():
                    ref_logits = ref_model(tokens).logits
                policy_logits = policy_model(tokens).logits

                ref_lp = F.log_softmax(ref_logits, dim=-1)[0, :-1, :]
                policy_lp = F.log_softmax(policy_logits, dim=-1)[0, :-1, :]
                target = tokens[0, 1:]

                ref_token_lp = torch.gather(ref_lp, -1, target.unsqueeze(-1)).squeeze(-1)
                policy_token_lp = torch.gather(policy_lp, -1, target.unsqueeze(-1)).squeeze(-1)

                log_ratio = policy_token_lp - ref_token_lp
                ratio = torch.exp(log_ratio)

                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                kl = torch.mean(torch.exp(ref_token_lp) * (ref_token_lp - policy_token_lp))

                clipped = ((ratio > (1 + clip_eps)) | (ratio < (1 - clip_eps))).float()
                clip_frac = clipped.mean()

                total_loss += policy_loss + kl_ctrl.value * kl
                total_kl += kl
                total_clip_frac += clip_frac
                n_tokens += 1

                del tokens, ref_logits, policy_logits
                del ref_lp, policy_lp, target, ref_token_lp, policy_token_lp
                del log_ratio, ratio, surr1, surr2, policy_loss, kl, clipped, clip_frac

        if n_tokens > 0:
            total_loss = total_loss / n_tokens
            total_kl = total_kl / n_tokens
            total_clip_frac = total_clip_frac / n_tokens

        kl_ctrl.update(total_kl.item())

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=cfg.training.max_grad_norm)
        optimizer.step()

        metrics = {
            "train/loss": total_loss.item(),
            "train/mean_reward": rewards_tensor.mean().item(),
            "train/mean_cot_length": sum(cot_lengths) / max(len(cot_lengths), 1),
            "train/kl_div": total_kl.item(),
            "train/clip_frac": total_clip_frac.item(),
            "train/format_rate": sum(format_rates) / max(len(format_rates), 1),
            "train/kl_beta": kl_ctrl.value,
            "train/reward_std": rewards_tensor.std().item(),
        }

        if step % 10 == 0:
            logger.log(metrics, step=step)
        if step % 50 == 0:
            print(f"Step {step}/{cfg.training.steps}: "
                  f"loss={metrics['train/loss']:.4f}, "
                  f"reward={metrics['train/mean_reward']:.3f}, "
                  f"kl={metrics['train/kl_div']:.4f}, "
                  f"cot_len={metrics['train/mean_cot_length']:.0f}, "
                  f"gpu={torch.cuda.memory_allocated()/1e9:.2f}GB")

        if held_out and step % cfg.training.eval_every == 0:
            print(f"  [Eval] Step {step}...")
            eval_prompts = [item["prompt"] for item in held_out[:20]]
            eval_answers = [item["answer"] for item in held_out[:20]]
            eval_gens = generate(eval_prompts, n=1)
            from projects.a1_r1_zero_mini.src.reward import extract_boxed, normalize_answer
            correct = sum(1 for i, gens in enumerate(eval_gens)
                         if (e := extract_boxed(gens[0])) and normalize_answer(e) == normalize_answer(eval_answers[i]))
            eval_acc = correct / max(len(eval_answers), 1)
            logger.log({"eval/held_out_accuracy": eval_acc}, step=step)
            print(f"  Held-out accuracy: {eval_acc:.2%}")

        if step % cfg.training.save_every == 0:
            from projects.a1_r1_zero_mini.src.model_setup import save_adapter
            adapter_path = f"checkpoints/a1/adapter_step_{step}"
            save_adapter(policy_model, adapter_path)
            print(f"  Saved: {adapter_path}")

    print("training complete")
    from projects.a1_r1_zero_mini.src.model_setup import save_adapter
    save_adapter(policy_model, "checkpoints/a1/final/adapter")
    print("Final adapter saved")

    logger.close()


if __name__ == "__main__":
    main()
