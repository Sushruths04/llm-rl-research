"""
projects/a1-r1-zero-mini/src/model_setup.py — Qwen 4-bit + LoRA model loading.

Functions:
- load_policy_model(): Load Qwen with 4-bit quantization + LoRA adapters
- load_reference_model(): Load frozen Qwen base (no LoRA) for KL penalty
- save_adapter(): Save LoRA adapter to disk
- load_adapter(): Load LoRA adapter from disk

Usage:
    from projects.a1_r1_zero_mini.src.model_setup import (
        load_policy_model, load_reference_model
    )

    policy_model, tokenizer = load_policy_model(cfg)
    ref_model = load_reference_model(cfg)
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, PeftModel


def get_tokenizer(base_id: str) -> AutoTokenizer:
    """
    Load tokenizer with padding support.

    Args:
        base_id: HuggingFace model ID.

    Returns:
        Tokenizer with pad_token configured.
    """
    tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)

    # Qwen models may not have pad_token — set it to eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def load_policy_model(config) -> tuple:
    """
    Load Qwen model with 4-bit quantization and LoRA adapters.

    Args:
        config: Config namespace with model settings.

    Returns:
        (model, tokenizer) — policy model with trainable LoRA.
    """
    base_id = config.model.base_id
    tokenizer = get_tokenizer(base_id)

    # Quantization config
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
    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if config.model.load_4bit else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    # Apply LoRA
    target_modules = getattr(config.model, "target_modules", [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    lora_config = LoraConfig(
        r=config.model.lora_rank,
        lora_alpha=config.model.lora_alpha,
        lora_dropout=getattr(config.model, "lora_dropout", 0.05),
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    # Enable gradient checkpointing for memory efficiency
    if config.model.load_4bit:
        model.enable_input_require_grads()

    model.gradient_checkpointing_enable()

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable_params:,} / {all_params:,} "
          f"({100 * trainable_params / all_params:.2f}%)")

    return model, tokenizer


def load_reference_model(config) -> torch.nn.Module:
    """
    Load frozen Qwen base model (no LoRA) for KL penalty computation.

    Args:
        config: Config namespace with model settings.

    Returns:
        Frozen reference model in eval mode.
    """
    base_id = config.model.base_id

    if config.model.load_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None

    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if config.model.load_4bit else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    model.eval()
    return model


def save_adapter(model: PeftModel, path: str) -> None:
    """
    Save LoRA adapter to disk.

    Args:
        model: PeftModel with LoRA adapters.
        path: Directory to save adapter to.
    """
    model.save_pretrained(path)


def load_adapter(model: PeftModel, path: str) -> PeftModel:
    """
    Load LoRA adapter from disk.

    Args:
        model: Base PeftModel to load adapter into.
        path: Directory containing adapter files.

    Returns:
        Model with loaded adapter.
    """
    model = PeftModel.from_pretrained(model, path)
    return model
