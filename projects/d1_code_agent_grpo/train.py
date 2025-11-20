"""
projects/d1-code-agent-grpo/train.py — Train code agent with GRPO.
"""

import torch
import torch.nn.functional as F
from pathlib import Path
import argparse

from projects.d1_code_agent_grpo.src.code_env import run_tests, extract_code


def train(args):
    """Train code agent with GRPO."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Code Agent with GRPO on {device}")

    # Load model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Dummy training problems
    problems = [
        {
            "question": "Write a function to add two numbers.",
            "test_cases": [
                "assert add(1, 2) == 3",
                "assert add(-1, 1) == 0",
            ],
        },
        {
            "question": "Write a function to reverse a string.",
            "test_cases": [
                "assert reverse('hello') == 'olleh'",
                "assert reverse('') == ''",
            ],
        },
    ]

    for epoch in range(args.epochs):
        total_reward = 0.0
        n_solved = 0

        for problem in problems:
            # Generate multiple solutions
            prompt = f"{problem['question']}\n\n```python\n"
            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                num_return_sequences=args.group_size,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )

            # Evaluate each solution
            rewards = []
            for i in range(args.group_size):
                generation = tokenizer.decode(outputs[i], skip_special_tokens=True)
                code = extract_code(generation)
                if code:
                    result = run_tests(code, problem["test_cases"])
                    reward = result["passed"] * 1.0
                else:
                    reward = 0.0
                rewards.append(reward)

            # GRPO update
            rewards_tensor = torch.tensor(rewards, device=device)
            mean_reward = rewards_tensor.mean()
            std_reward = rewards_tensor.std() + 1e-8
            advantages = (rewards_tensor - mean_reward) / std_reward

            total_reward += mean_reward.item()
            n_solved += int(mean_reward > 0.5)

            # Policy gradient: compute log-probs WITH gradients on full generated sequences
            prompt_len = inputs["input_ids"].shape[1]
            log_probs = []
            for i in range(args.group_size):
                gen_ids = outputs[i:i+1]  # [1, prompt+gen]
                labels_i = gen_ids.clone()
                labels_i[:, :prompt_len] = -100  # mask prompt, only supervise on generated tokens
                output = model(input_ids=gen_ids, labels=labels_i)
                log_probs.append(-output.loss)

            # Update (simplified GRPO)
            optimizer.zero_grad()
            loss = sum(-advantages[i] * lp for i, lp in enumerate(log_probs))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: avg_reward={total_reward/len(problems):.4f}, "
                  f"solved={n_solved}/{len(problems)}")

    ckpt_path = Path(args.ckpt_dir) / "code_agent_final"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_path)
    tokenizer.save_pretrained(ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
