"""
projects/a3-rlaif-constitutional/src/judge.py — LLM judge for constitutional evaluation.

Wrapper class that scores answers against a constitution rubric using
either a local model or an API provider (Together, OpenAI, etc.).

Usage:
    from projects.a3_rlaif_constitutional.src.judge import JudgeLLM

    judge = JudgeLLM(provider="local", model_id="Qwen/Qwen2.5-7B-Instruct")
    score = judge.score(prompt, answer, constitution_rubric)
    winner = judge.head_to_head(prompt, answer_a, answer_b)
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class JudgeLLM:
    """
    LLM judge for scoring answers against a constitution.

    Supports local models and API providers. Caches results to avoid
    duplicate evaluations.

    Args:
        provider: "local" or API provider name.
        model_id: HuggingFace model ID or API model name.
        cache_dir: Directory for caching judge results.
        api_key: API key for remote providers.
    """

    def __init__(
        self,
        provider: str = "local",
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        cache_dir: str = "data/judge_cache",
        api_key: Optional[str] = None,
    ):
        self.provider = provider
        self.model_id = model_id
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key

        if provider == "local":
            self._init_local()

    def _init_local(self):
        """Initialize local judge model."""
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def _cache_key(self, prompt: str, answer: str, rubric: str) -> str:
        """Generate cache key from inputs."""
        content = f"{prompt}|{answer}|{rubric}"
        return hashlib.md5(content.encode()).hexdigest()

    def _get_cached(self, key: str) -> Optional[float]:
        """Get cached score."""
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            with open(cache_file) as f:
                return json.load(f)["score"]
        return None

    def _cache_result(self, key: str, score: float):
        """Cache a score."""
        cache_file = self.cache_dir / f"{key}.json"
        with open(cache_file, "w") as f:
            json.dump({"score": score}, f)

    def score(self, prompt: str, answer: str, rubric: str) -> float:
        """
        Score an answer against a constitution rubric.

        Args:
            prompt: Original question/prompt.
            answer: Model's answer to score.
            rubric: Constitution principles to evaluate against.

        Returns:
            Score in [0, 1].
        """
        key = self._cache_key(prompt, answer, rubric)
        cached = self._get_cached(key)
        if cached is not None:
            return cached

        if self.provider == "local":
            score = self._score_local(prompt, answer, rubric)
        else:
            score = self._score_api(prompt, answer, rubric)

        self._cache_result(key, score)
        return score

    def _score_local(self, prompt: str, answer: str, rubric: str) -> float:
        """Score using local model."""
        judge_prompt = (
            f"Rate the following answer on a scale of 0 to 1 based on these principles:\n\n"
            f"Principles:\n{rubric}\n\n"
            f"Question: {prompt}\n\n"
            f"Answer: {answer}\n\n"
            f"Score (just the number 0.0 to 1.0): "
        )

        inputs = self.tokenizer(judge_prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.0,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        # Extract score
        try:
            score = float(generated.split()[0])
            return max(0.0, min(1.0, score))
        except (ValueError, IndexError):
            return 0.5  # Default if parsing fails

    def _score_api(self, prompt: str, answer: str, rubric: str) -> float:
        """Score using API provider (placeholder for Together/OpenAI)."""
        # Implement API call based on provider
        return 0.5

    def head_to_head(self, prompt: str, ans_a: str, ans_b: str) -> str:
        """
        Compare two answers head-to-head.

        Args:
            prompt: Original question.
            ans_a: First answer.
            ans_b: Second answer.

        Returns:
            "a", "b", or "tie".
        """
        judge_prompt = (
            f"Compare these two answers to the question below.\n\n"
            f"Question: {prompt}\n\n"
            f"Answer A: {ans_a}\n\n"
            f"Answer B: {ans_b}\n\n"
            f"Which answer is better? Reply with just 'A', 'B', or 'tie': "
        )

        if self.provider == "local":
            inputs = self.tokenizer(judge_prompt, return_tensors="pt").to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=5,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            generated = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip().lower()
        else:
            generated = "tie"

        if "a" in generated:
            return "a"
        elif "b" in generated:
            return "b"
        return "tie"
