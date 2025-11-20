"""
projects/b1-openvla-mini/src/bc_trainer.py — Behavior cloning trainer.
"""

import torch
import torch.nn.functional as F
from shared.trainer import BaseTrainer


class BCTrainer(BaseTrainer):
    """Behavior cloning trainer for VLA model."""

    def __init__(self, vla_model, optimizer, scheduler=None,
                 dataloader=None, logger=None, accelerator=None,
                 grad_accum_steps=1, action_head_type="discrete"):
        super().__init__(
            model=vla_model,
            optimizer=optimizer,
            scheduler=scheduler,
            dataloader=dataloader,
            logger=logger,
            accelerator=accelerator,
            grad_accum_steps=grad_accum_steps,
        )
        self.action_head_type = action_head_type

    def train_step(self, batch):
        """
        batch: dict with keys:
            - vision_tokens: [batch, 256, 768]
            - text_tokens: [batch, n_text, 896]
            - state: [batch, 7]
            - actions: [batch, 8, 7] (continuous) or [batch, 8, 7] (bin indices)
        """
        vision_tokens = batch["vision_tokens"].to(self.device)
        text_tokens = batch["text_tokens"].to(self.device)
        state = batch["state"].to(self.device)
        actions = batch["actions"].to(self.device)

        # Forward pass
        pred = self.model(vision_tokens, text_tokens, state)

        if self.action_head_type == "discrete":
            # Cross-entropy loss
            # pred: [batch, 8, 7, 256], actions: [batch, 8, 7]
            loss = F.cross_entropy(
                pred.reshape(-1, pred.shape[-1]),
                actions.long().reshape(-1),
            )
            # Accuracy
            with torch.no_grad():
                pred_bins = pred.argmax(dim=-1)
                accuracy = (pred_bins == actions.long()).float().mean()
        else:
            # MSE loss
            loss = F.mse_loss(pred, actions)
            accuracy = torch.tensor(0.0, device=self.device)

        return {"loss": loss, "bc_accuracy": accuracy.item()}
