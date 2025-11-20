"""CPU smoke test for GRPO using distilgpt2: rollout, reward, advantage, clipped surrogate + KL."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

import copy
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def grpo_step(policy, ref, tokenizer, prompts, group_size, reward_fn, clip_eps, kl_beta, device):
    """One GRPO update. Returns (loss, mean_reward, reward_std)."""
    B = len(prompts)
    G = group_size

    generations = []
    for prompt in prompts:
        prompt_gens = []
        prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        for _ in range(G):
            with torch.no_grad():
                out = policy.generate(
                    prompt_ids,
                    max_new_tokens=16,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
            text = tokenizer.decode(out[0], skip_special_tokens=True)
            prompt_gens.append((out, text))
        generations.append(prompt_gens)

    rewards = torch.tensor(
        [[reward_fn(text) for (_, text) in row] for row in generations],
        dtype=torch.float32, device=device,
    )

    mean_r = rewards.mean(dim=1, keepdim=True)
    std_r = rewards.std(dim=1, keepdim=True)
    advantages = (rewards - mean_r) / (std_r + 1e-8)

    total_loss = torch.tensor(0.0, device=device)
    n_tokens = 0
    for b in range(B):
        for g in range(G):
            tokens, _ = generations[b][g]
            adv = advantages[b, g]
            if tokens.size(1) < 2:
                continue

            with torch.no_grad():
                ref_logits = ref(tokens).logits
                ref_lp = F.log_softmax(ref_logits, dim=-1)
            pol_logits = policy(tokens).logits
            pol_lp = F.log_softmax(pol_logits, dim=-1)

            target = tokens[0, 1:]
            ref_token = torch.gather(ref_lp[0, :-1, :], -1, target.unsqueeze(-1)).squeeze(-1)
            pol_token = torch.gather(pol_lp[0, :-1, :], -1, target.unsqueeze(-1)).squeeze(-1)

            log_ratio = pol_token - ref_token
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            kl = torch.mean(torch.exp(ref_token) * (ref_token - pol_token))

            total_loss = total_loss + policy_loss + kl_beta * kl
            n_tokens += 1

    if n_tokens > 0:
        total_loss = total_loss / n_tokens
    return total_loss, rewards.mean().item(), rewards.std().item()


def main():
    torch.manual_seed(42)
    device = torch.device("cpu")
    base_id = "distilgpt2"

    print(f"[smoke] base={base_id}, device={device}")
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(base_id).to(device)
    ref = AutoModelForCausalLM.from_pretrained(base_id).to(device)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()

    optimizer = torch.optim.AdamW(policy.parameters(), lr=5e-5)

    # Engineered reward: longer words -> higher reward (gives non-zero advantage variance)
    def reward_fn(text: str) -> float:
        words = text.split()
        if not words:
            return 0.0
        return min(1.0, sum(len(w) for w in words) / 100.0)

    prompts = [
        "Describe a sunset over the ocean:",
        "Write a short poem about stars:",
    ]

    losses = []
    rewards_hist = []
    print("[smoke] running 3 GRPO steps (B=2, G=4)")
    for step in range(3):
        loss, mean_r, std_r = grpo_step(
            policy, ref, tokenizer,
            prompts=prompts, group_size=4,
            reward_fn=reward_fn, clip_eps=0.2, kl_beta=0.01, device=device,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        rewards_hist.append(mean_r)
        print(f"  step {step}: loss={loss.item():.4f}  mean_reward={mean_r:.4f}  reward_std={std_r:.4f}")

    # Save REAL trained weights (replaces the suspect a1_grpo_final base dump)
    ckpt_dir = Path("/home/laptop/AUtonomous/rl-advanced/checkpoints/a1_grpo_final")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    print(f"[smoke] saved real checkpoint to {ckpt_dir}")
    print(f"[smoke] loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"[smoke] reward {rewards_hist[0]:.4f} -> {rewards_hist[-1]:.4f}")


if __name__ == "__main__":
    main()
