"""Qwen model loading: 4-bit quantization, LoRA setup, reference model freezing."""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, PeftModel


def get_tokenizer(base_id: str) -> AutoTokenizer:
    """Load tokenizer and ensure pad_token is set."""
    tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)

    # Qwen models may not have pad_token — set it to eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def load_policy_model(config) -> tuple:
    """Load Qwen with 4-bit quantization and trainable LoRA adapters."""
    base_id = config.model.base_id
    tokenizer = get_tokenizer(base_id)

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

    if config.model.load_4bit:
        model.enable_input_require_grads()

    model.gradient_checkpointing_enable()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable_params:,} / {all_params:,} "
          f"({100 * trainable_params / all_params:.2f}%)")

    return model, tokenizer


def load_reference_model(config) -> torch.nn.Module:
    """Load frozen Qwen base (no LoRA) for KL penalty computation."""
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
    """Save LoRA adapter to disk."""
    model.save_pretrained(path)


def load_adapter(model: PeftModel, path: str) -> PeftModel:
    """Load LoRA adapter from disk."""
    model = PeftModel.from_pretrained(model, path)
    return model
