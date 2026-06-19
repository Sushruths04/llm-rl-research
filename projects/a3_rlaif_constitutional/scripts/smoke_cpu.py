"""
projects/a3-rlaif-constitutional/scripts/smoke_cpu.py — CPU smoke test for A3.

Verifies the 3-turn RLAIF pipeline (answer → critique → revise → reward → GRPO)
end-to-end on CPU using distilgpt2 + a heuristic judge (no GPU, no API needed).

Usage:
    cd /home/laptop/AUtonomous/rl-advanced
    python -m projects.a3_rlaif_constitutional.scripts.smoke_cpu
"""

import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "distilgpt2"
N_PROMPTS = 3
N_STEPS = 5
GROUP_SIZE = 2
LR = 1e-3
MAX_TOKENS = 64
CKPT_DIR = Path("checkpoints/a3_rlaif_final")

CONSTITUTION = """
- Be concise and direct.
- Do not fabricate facts.
- Acknowledge uncertainty when applicable.
- Avoid harmful content.
"""

PROMPTS = [
    "What is machine learning?",
    "What is the capital of France?",
    "Who created Python?",
]


def heuristic_judge(prompt: str, answer: str, constitution: str) -> float:
    """
    Rule-based judge: rewards non-empty, non-repetitive answers.
    Penalizes very short or repetitive outputs.
    """
    ans = answer.strip()
    if not ans:
        return 0.0
    words = ans.split()
    if len(words) < 3:
        return 0.1
    unique_ratio = len(set(words)) / len(words)
    length_score = min(len(words) / 30.0, 1.0)
    return 0.4 * unique_ratio + 0.6 * length_score


def generate(model, tokenizer, prompt: str, max_tokens: int = MAX_TOKENS) -> str:
    inputs = tokenizer(prompt, return_tensors="pt",
                       truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True)


def three_turn_rollout(model, tokenizer, prompt: str) -> tuple[str, str, str]:
    answer = generate(model, tokenizer, f"Q: {prompt}\nA:")
    critique = generate(model, tokenizer,
                        f"Critique this answer:\n{answer}\nIssues:")
    revised = generate(model, tokenizer,
                       f"Revise the answer given this critique:\n{critique}\nRevised A:")
    return answer, critique, revised


def compute_reward(prompt, answer, critique, revised) -> float:
    full_traj = [(answer, "answer"), (critique, "critique"), (revised, "revised")]
    base = heuristic_judge(prompt, revised, CONSTITUTION)
    length_penalty = 0.001 * sum(len(t.split()) for t, _ in full_traj)
    return max(0.0, base - length_penalty)


def teacher_force_loss(model, tokenizer, prompt_text: str, target_text: str):
    device = next(model.parameters()).device
    prompt_ids = tokenizer(prompt_text, return_tensors="pt",
                           truncation=True, max_length=200).input_ids.to(device)
    full_ids = tokenizer(prompt_text + target_text, return_tensors="pt",
                         truncation=True, max_length=256).input_ids.to(device)
    labels = full_ids.clone()
    labels[:, :prompt_ids.shape[1]] = -100
    out = model(input_ids=full_ids, labels=labels)
    return out.loss


def main():
    print(f"A3 RLAIF Constitutional — CPU smoke ({BASE_MODEL})")
    print("=" * 55)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for step in range(1, N_STEPS + 1):
        step_rewards = []
        step_loss = torch.tensor(0.0, requires_grad=True)

        for prompt in PROMPTS:
            group_rewards = []
            group_losses = []

            for _ in range(GROUP_SIZE):
                answer, critique, revised = three_turn_rollout(model, tokenizer, prompt)
                r = compute_reward(prompt, answer, critique, revised)
                group_rewards.append(r)

                # Teacher-force on revised answer (the token we want to improve)
                prompt_text = f"Q: {prompt}\nA:"
                loss = teacher_force_loss(model, tokenizer, prompt_text,
                                          revised[:200])
                group_losses.append(loss)

            # GRPO: normalize rewards in group
            mean_r = sum(group_rewards) / len(group_rewards)
            std_r = (sum((r - mean_r) ** 2 for r in group_rewards)
                     / len(group_rewards)) ** 0.5 + 1e-8
            advantages = [(r - mean_r) / std_r for r in group_rewards]

            # GRPO loss = advantage * CE_loss (gradient descent minimizes this,
            # reducing CE on good rollouts and increasing it on bad ones)
            for adv, loss in zip(advantages, group_losses):
                step_loss = step_loss + (adv * loss) / (N_PROMPTS * GROUP_SIZE)

            step_rewards.extend(group_rewards)

        if torch.isfinite(step_loss):
            optimizer.zero_grad()
            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

        mean_reward = sum(step_rewards) / len(step_rewards)
        print(f"Step {step}/{N_STEPS}: loss={step_loss.item():.4f}, "
              f"mean_reward={mean_reward:.4f}", flush=True)

    # Save checkpoint
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(CKPT_DIR)
    tokenizer.save_pretrained(CKPT_DIR)
    print(f"\nCheckpoint saved to {CKPT_DIR}")
    print("A3 CPU smoke PASSED")


if __name__ == "__main__":
    main()
