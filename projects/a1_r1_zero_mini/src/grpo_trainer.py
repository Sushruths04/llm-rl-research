"""
projects/a1-r1-zero-mini/src/grpo_trainer.py — GRPO training loop.

Subclasses shared.trainer.BaseTrainer and implements the GRPO algorithm:
1. Rollout G generations per prompt via vLLM
2. Compute rewards (verifiable math answers)
3. Group-relative advantage: A_i = (r_i - mean) / (std + eps)
4. Compute clipped surrogate loss + KL penalty
5. Backward + optimizer step

Usage:
    from projects.a1_r1_zero_mini.src.grpo_trainer import GRPOTrainer

    trainer = GRPOTrainer(
        policy_model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        rollout_engine=rollout_engine,
        reward_fn=compute_reward,
        kl_controller=kl_ctrl,
        config=cfg,
    )
    trainer.fit(num_steps=2000)
"""

import gc

import torch
import torch.nn.functional as F
from accelerate import Accelerator

from shared.trainer import BaseTrainer


class GRPOTrainer(BaseTrainer):
    """
    GRPO trainer for math reasoning with verifiable rewards.

    Args:
        policy_model: Qwen model with LoRA adapters (trainable).
        ref_model: Frozen Qwen base model (for KL penalty).
        tokenizer: Qwen tokenizer.
        rollout_engine: VLLMRollout instance for generation.
        reward_fn: Function(generation, gold_answer) -> float.
        kl_controller: AdaptiveKLController instance.
        config: Config namespace with training parameters.
        accelerator: HuggingFace Accelerator instance.
    """

    def __init__(
        self,
        policy_model,
        ref_model,
        tokenizer,
        rollout_engine,
        reward_fn,
        kl_controller,
        config,
        accelerator: Accelerator = None,
    ):
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.rollout_engine = rollout_engine
        self.reward_fn = reward_fn
        self.kl_controller = kl_controller
        self.config = config

        # Extract config values
        clip_eps = config.loss.clip_eps
        grad_accum = getattr(config.training, "grad_accum", 1)
        max_grad_norm = config.training.max_grad_norm

        super().__init__(
            model=policy_model,
            optimizer=torch.optim.AdamW(
                [p for p in policy_model.parameters() if p.requires_grad],
                lr=config.training.lr,
            ),
            accelerator=accelerator,
            grad_accum_steps=grad_accum,
            mixed_precision="no",  # 4-bit models handle their own precision
            max_grad_norm=max_grad_norm,
        )

        self.clip_eps = clip_eps
        self.group_size = config.training.group_size
        self.max_tokens = config.rollout.max_tokens
        self.format_bonus = config.loss.format_bonus

        # Metrics tracking
        self._metrics = {}

    def train_step(self, batch) -> dict[str, float]:
        """
        Single GRPO training step.

        Args:
            batch: List of (prompt, gold_answer) tuples.

        Returns:
            Dict of metrics: loss, mean_reward, mean_cot_length, kl_div, clip_frac.
        """
        prompts = [item["prompt"] for item in batch]
        gold_answers = [item["answer"] for item in batch]
        batch_size = len(prompts)
        G = self.group_size

        # Step 1: Rollout — generate G responses per prompt
        # generations: list of lists, shape [B][G] = response string
        generations = self.rollout_engine.generate(prompts, n=G)

        # Step 2: Compute rewards
        rewards = []
        cot_lengths = []
        format_rates = []
        for b in range(batch_size):
            prompt_rewards = []
            for g in range(G):
                gen = generations[b][g]
                r = self.reward_fn(gen, gold_answers[b], self.format_bonus)
                prompt_rewards.append(r)

                # Track CoT length (token count)
                cot_len = len(self.tokenizer.encode(gen))
                cot_lengths.append(cot_len)

                # Track format rate (has \boxed{})
                has_boxed = 1.0 if "\\boxed{" in gen else 0.0
                format_rates.append(has_boxed)

            rewards.append(prompt_rewards)

        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)

        # Clear GPU cache after generation to free memory for training forward
        torch.cuda.empty_cache()
        gc.collect()

        # Step 3: Group-relative advantage
        mean_r = rewards_tensor.mean(dim=1, keepdim=True)  # [B, 1]
        std_r = rewards_tensor.std(dim=1, keepdim=True)    # [B, 1]
        advantages = (rewards_tensor - mean_r) / (std_r + 1e-8)  # [B, G]

        # Step 4: Compute log probabilities for policy and reference
        total_loss = torch.tensor(0.0, device=self.device)
        total_kl = torch.tensor(0.0, device=self.device)
        total_clip_frac = torch.tensor(0.0, device=self.device)
        n_tokens = 0

        for b in range(batch_size):
            for g in range(G):
                gen = generations[b][g]
                adv = advantages[b, g]

                # Tokenize generation
                tokens = self.tokenizer.encode(gen, return_tensors="pt").to(self.device)

                # Clear cache before each forward to minimize fragmentation
                torch.cuda.empty_cache()
                gc.collect()

                with torch.no_grad():
                    # Ref model may be on CPU to save GPU memory
                    ref_device = next(self.ref_model.parameters()).device
                    ref_tokens = tokens.to(ref_device)
                    ref_outputs = self.ref_model(ref_tokens)
                    ref_logits = ref_outputs.logits.to(self.device)
                    ref_log_probs = F.log_softmax(ref_logits, dim=-1)

                # Policy forward (with gradients)
                policy_outputs = self.policy_model(tokens)
                policy_logits = policy_outputs.logits
                policy_log_probs = F.log_softmax(policy_logits, dim=-1)

                # Gather log probs of actual tokens (shifted for causal LM)
                # tokens: [1, seq_len], logits: [1, seq_len, vocab]
                # We want log prob of token[t] given tokens[:t]
                seq_len = tokens.size(1)
                if seq_len < 2:
                    continue

                # Log probs of predicted tokens
                ref_lp = ref_log_probs[0, :-1, :]  # [seq_len-1, vocab]
                policy_lp = policy_log_probs[0, :-1, :]  # [seq_len-1, vocab]
                target_tokens = tokens[0, 1:]  # [seq_len-1]

                ref_token_lp = torch.gather(ref_lp, -1, target_tokens.unsqueeze(-1)).squeeze(-1)
                policy_token_lp = torch.gather(policy_lp, -1, target_tokens.unsqueeze(-1)).squeeze(-1)

                # Per-token ratio
                log_ratio = policy_token_lp - ref_token_lp  # [seq_len-1]
                ratio = torch.exp(log_ratio)  # [seq_len-1]

                # Clipped surrogate loss
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # KL penalty (per-token)
                kl = torch.mean(
                    torch.exp(ref_token_lp) * (ref_token_lp - policy_token_lp)
                )

                # Track clipping
                clipped = ((ratio > (1 + self.clip_eps)) | (ratio < (1 - self.clip_eps))).float()
                clip_frac = clipped.mean()

                total_loss += policy_loss + self.kl_controller.value * kl
                total_kl += kl
                total_clip_frac += clip_frac
                n_tokens += 1

        if n_tokens > 0:
            total_loss = total_loss / n_tokens
            total_kl = total_kl / n_tokens
            total_clip_frac = total_clip_frac / n_tokens

        # Update KL controller
        current_kl = total_kl.item()
        self.kl_controller.update(current_kl)

        # Store metrics
        self._metrics = {
            "train/loss": total_loss.item(),
            "train/mean_reward": rewards_tensor.mean().item(),
            "train/mean_cot_length": sum(cot_lengths) / max(len(cot_lengths), 1),
            "train/kl_div": current_kl,
            "train/clip_frac": total_clip_frac.item(),
            "train/format_rate": sum(format_rates) / max(len(format_rates), 1),
            "train/kl_beta": self.kl_controller.value,
            "train/reward_std": rewards_tensor.std().item(),
        }

        return {
            "loss": total_loss,
            **{k: v for k, v in self._metrics.items()},
        }

    def get_metrics(self) -> dict:
        """Get metrics from the last training step."""
        return self._metrics
