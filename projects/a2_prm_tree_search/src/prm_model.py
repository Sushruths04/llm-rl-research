"""
projects/a2-prm-tree-search/src/prm_model.py — Process Reward Model.

A Qwen base model with a per-step regression head that scores
each reasoning step as correct (1) or incorrect (0).

Architecture:
- Frozen Qwen base (4-bit)
- LoRA adapters (rank 16)
- Regression head: linear layer on last hidden state → scalar score

Usage:
    from projects.a2_prm_tree_search.src.prm_model import PRMModel, load_prm_model

    model = load_prm_model(cfg)
    scores = model(input_ids, attention_mask)  # [batch] scores in [0, 1]
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


class PRMModel(nn.Module):
    """
    Process Reward Model: Qwen base + regression head.

    The model takes a partial reasoning chain and outputs a scalar
    score in [0, 1] indicating the quality of the reasoning so far.
    """

    def __init__(self, base_model: nn.Module, hidden_dim: int = 2048):
        super().__init__()
        self.base = base_model
        # Regression head: takes last token hidden state → scalar
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input_ids: [batch, seq_len] — tokenized partial reasoning chain
            attention_mask: [batch, seq_len]

        Returns:
            scores: [batch] — scalar score in [0, 1] for each input
        """
        outputs = self.base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        # Get last token hidden state
        hidden_states = outputs.hidden_states[-1]  # [batch, seq_len, hidden_dim]
        # Use the last token's hidden state (or mean-pool over non-padding)
        last_hidden = hidden_states[:, -1, :]  # [batch, hidden_dim]

        # Regression head
        logits = self.regression_head(last_hidden).squeeze(-1)  # [batch]
        scores = torch.sigmoid(logits)  # [batch] in [0, 1]

        return scores


def load_prm_model(config) -> tuple:
    """
    Load PRM model: Qwen base + LoRA + regression head.

    Args:
        config: Config namespace with model settings.

    Returns:
        (model, tokenizer) — PRM model ready for training.
    """
    from transformers import AutoTokenizer

    base_id = config.model.base_id
    tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Hidden dim depends on model size
    # Qwen2.5-0.5B: 896, Qwen2.5-1.5B: 1536, Qwen2.5-3B: 2048
    hidden_dim_map = {
        "0.5B": 896,
        "1.5B": 1536,
        "3B": 2048,
        "7B": 3584,
    }
    # Detect model size from base_id
    hidden_dim = 1536  # default for 1.5B
    for size, dim in hidden_dim_map.items():
        if size in base_id:
            hidden_dim = dim
            break

    # Quantization
    if config.model.load_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_id,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if config.model.load_4bit else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    # Apply LoRA
    lora_config = LoraConfig(
        r=config.model.lora_rank,
        lora_alpha=getattr(config.model, "lora_alpha", config.model.lora_rank * 2),
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    base_model = get_peft_model(base_model, lora_config)

    if config.model.load_4bit:
        base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable()

    # Wrap with regression head
    model = PRMModel(base_model, hidden_dim=hidden_dim)
    
    # Move regression head to same dtype as base model
    model.regression_head = model.regression_head.to(torch.bfloat16 if config.model.load_4bit else torch.float32)

    # Print trainable params
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"PRM Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    return model, tokenizer
