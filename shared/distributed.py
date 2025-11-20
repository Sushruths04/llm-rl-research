"""Accelerate configuration helpers for single-GPU, DDP, and DeepSpeed setups."""

from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import DeepSpeedPlugin


def get_accelerator(
    multi_gpu: bool = False,
    mixed_precision: str = "bf16",
    gradient_accumulation_steps: int = 1,
    deepspeed_config: dict | None = None,
    find_unused_parameters: bool = False,
) -> Accelerator:
    """Create an Accelerator; uses DeepSpeed if deepspeed_config is provided, else DDP."""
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
    """Generate a DeepSpeed config dict for use with DeepSpeedPlugin."""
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
