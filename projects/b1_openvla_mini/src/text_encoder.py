"""
projects/b1-openvla-mini/src/text_encoder.py — Qwen embedding wrapper.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer


class QwenTextEncoder(nn.Module):
    """Frozen Qwen text encoder (embeddings only)."""

    def __init__(self, model_id="Qwen/Qwen2.5-0.5B"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model to get embeddings
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_id)
        self.embeddings = model.embed_tokens

        # Freeze
        for param in self.embeddings.parameters():
            param.requires_grad = False

        self.embedding_dim = model.config.hidden_size  # 896 for 0.5B

    @torch.no_grad()
    def encode(self, instructions, max_length=32):
        """
        instructions: list of strings
        Returns: [batch, n_tokens, embedding_dim]
        """
        encoded = self.tokenizer(
            instructions,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        embeddings = self.embeddings(encoded["input_ids"].to(self.embeddings.weight.device))
        return embeddings  # [batch, n_tokens, embedding_dim]
