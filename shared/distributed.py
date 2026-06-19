"""
shared/distributed.py — Accelerate configuration helpers.

Provides utility functions for creating Accelerate configs for different
distributed training scenarios: single GPU, multi-GPU DDP, and DeepSpeed.

Usage:
    from shared.distributed import get_accelerator

    # Single GPU with bf16
    accelerator = get_accelerator(mixed_precision="bf16")

    # Multi-GPU DDP
    accelerator = get_accelerator(
        multi_gpu=True,
        mixed_precision="bf16",
        gradient_accumulation_steps=4,
    )
"""

from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import DeepSpeedPlugin


def get_accelerator(
    multi_gpu: bool = False,
    mixed_precision: str = "bf16",
    gradient_accumulation_steps: int = 1,
    deepspeed_config: dict | None = None,
    find_unused_parameters: bool = False,
) -> Accelerator:
    """
    Create an Accelerate Accelerator instance with the specified config.

    Args:
        multi_gpu: Whether to use multi-GPU DDP.
        mixed_precision: Precision mode — "bf16", "fp16", or "no".
        gradient_accumulation_steps: Number of gradient accumulation steps.
        deepspeed_config: DeepSpeed configuration dict. If provided,
            DeepSpeed is used instead of DDP.
        find_unused_parameters: Whether to find unused parameters in DDP.
            Set to True if some model parameters are not used in forward pass.

    Returns:
        Configured Accelerator instance.
    """
    kwargs_handlers = []

    if find_unused_parameters:
        ddp_kwargs = DistributedDataParallelKwargs(
            find_unused_parameters=find_unused_parameters
        )
        kwargs_handlers.append(ddp_kwargs)

    if deepspeed_config is not None:
        ds_plugin = DeepSpeedPlugin(hf_ds_config=deepspeed_config)
        return Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=gradient_accumulation_steps,
            deepspeed_plugin=ds_plugin,
            kwargs_handlers=kwargs_handlers,
        )

    return Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=gradient_accumulation_steps,
        kwargs_handlers=kwargs_handlers,
    )


def get_deepspeed_config(
    batch_size: int,
    gradient_accumulation_steps: int = 1,
    offload_optimizer: bool = False,
    offload_param: bool = False,
    zero_stage: int = 2,
    bf16: bool = True,
) -> dict:
    """
    Generate a DeepSpeed configuration dict.

    Args:
        batch_size: Per-device training batch size.
        gradient_accumulation_steps: Gradient accumulation steps.
        offload_optimizer: Whether to offload optimizer states to CPU.
        offload_param: Whether to offload model parameters to CPU.
        zero_stage: DeepSpeed ZeRO stage (2 or 3).
        bf16: Whether to use bfloat16 precision.

    Returns:
        DeepSpeed configuration dict suitable for DeepSpeedPlugin.
    """
    config = {
        "train_batch_size": batch_size * gradient_accumulation_steps,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "zero_optimization": {
            "stage": zero_stage,
            "offload_optimizer": {"device": "cpu" if offload_optimizer else "none"},
            "offload_param": {"device": "cpu" if offload_param else "none"},
        },
        "gradient_clipping": 1.0,
        "steps_per_print": 100,
    }

    if bf16:
        config["bf16"] = {"enabled": True}
    else:
        config["fp16"] = {"enabled": True}

    return config
