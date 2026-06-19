"""
projects/a1-r1-zero-mini/src/generate.py — vLLM-based rollout engine.

Provides VLLMRollout class for fast generation using vLLM with
dynamic LoRA adapter loading.

Usage:
    from projects.a1_r1_zero_mini.src.generate import VLLMRollout

    engine = VLLMRollout(
        base_model_id="Qwen/Qwen2.5-Math-1.5B",
        adapter_path=None,  # or path to LoRA adapter
        max_tokens=1024,
        temperature=1.0,
    )

    # Generate G responses per prompt
    generations = engine.generate(prompts, n=8)
    # generations: list of lists, shape [B][G] = response string

    # Reload adapter after training update
    engine.reload_adapter("checkpoints/step_500")
"""

from typing import Optional


class VLLMRollout:
    """
    vLLM-based generation engine with dynamic LoRA adapter loading.

    Uses vLLM's LoRARequest to swap adapters without restarting the engine.

    Args:
        base_model_id: HuggingFace model ID for the base model.
        adapter_path: Path to LoRA adapter directory (optional).
        max_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        gpu_memory_utilization: Fraction of GPU memory for vLLM.
    """

    def __init__(
        self,
        base_model_id: str,
        adapter_path: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 0.95,
        gpu_memory_utilization: float = 0.85,
        use_vllm: bool = True,
    ):
        self.base_model_id = base_model_id
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.use_vllm = use_vllm and self._check_vllm_available()

        if self.use_vllm:
            self._init_vllm(gpu_memory_utilization)
        else:
            self._init_hf_fallback()

        self._lora_counter = 0

    def _check_vllm_available(self) -> bool:
        """Check if vLLM is installed and CUDA is available."""
        try:
            import vllm
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _init_vllm(self, gpu_memory_utilization: float) -> None:
        """Initialize vLLM engine."""
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.LLM = LLM
        self.SamplingParams = SamplingParams
        self.LoRARequest = LoRARequest

        self.llm = LLM(
            model=self.base_model_id,
            max_model_len=self.max_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_lora=True,
            max_lora_rank=64,
            trust_remote_code=True,
        )

        self.sampling_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )

    def _init_hf_fallback(self) -> None:
        """Initialize HuggingFace fallback generator (CPU/slow)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_id, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Use 4-bit quantization to fit in 8GB
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        self.model.eval()

    def reload_adapter(self, adapter_path: str) -> None:
        """
        Reload LoRA adapter without restarting the engine.

        Uses vLLM's LoRARequest to swap adapters dynamically.

        Args:
            adapter_path: Path to new LoRA adapter directory.
        """
        self.adapter_path = adapter_path
        self._lora_counter += 1

        if self.use_vllm:
            # vLLM handles adapter swapping via LoRARequest in generate()
            pass
        else:
            # HF fallback: load adapter with PEFT
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

    def generate(self, prompts: list[str], n: int = 1) -> list[list[str]]:
        """
        Generate n responses per prompt.

        Args:
            prompts: List of B prompt strings.
            n: Number of generations per prompt (group size).

        Returns:
            List of lists: generations[b][g] = g-th response for b-th prompt.
        """
        if self.use_vllm:
            return self._generate_vllm(prompts, n)
        else:
            return self._generate_hf(prompts, n)

    def _generate_vllm(self, prompts: list[str], n: int) -> list[list[str]]:
        """Generate using vLLM engine."""
        # Expand prompts: each prompt repeated n times
        expanded_prompts = []
        for prompt in prompts:
            expanded_prompts.extend([prompt] * n)

        # Create LoRA request if adapter is available
        lora_request = None
        if self.adapter_path is not None:
            lora_request = self.LoRARequest(
                lora_name=f"adapter_{self._lora_counter}",
                lora_int_id=self._lora_counter,
                lora_path=self.adapter_path,
            )

        # Generate
        outputs = self.llm.generate(
            expanded_prompts,
            self.sampling_params,
            lora_request=lora_request,
            use_tqdm=False,
        )

        # Parse outputs
        responses = [output.outputs[0].text for output in outputs]

        # Reshape: [B*n] -> [B][n]
        B = len(prompts)
        generations = []
        for b in range(B):
            generations.append(responses[b * n : (b + 1) * n])

        return generations

    def _generate_hf(self, prompts: list[str], n: int) -> list[list[str]]:
        """Generate using HuggingFace (fallback, slow)."""
        import torch

        generations = []
        for prompt in prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

            batch_responses = []
            for _ in range(n):
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_tokens,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        do_sample=True,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )

                # Decode only the generated tokens
                response = self.tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
                batch_responses.append(response)

            generations.append(batch_responses)

        return generations
