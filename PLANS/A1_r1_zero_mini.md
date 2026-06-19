# Project A1 — R1-Zero-Mini: GRPO Reasoning Model on Math (FLAGSHIP — Track A)

## Goal

Train `Qwen/Qwen2.5-Math-1.5B` from base using GRPO + verifiable rewards on GSM8K + MATH datasets, on a single free Colab T4. Reproduce the "aha moment" — emergent chain-of-thought lengthening and self-correction. Deliver: trained LoRA adapter on HF Hub, eval JSON on GSM8K + MATH-500 + AIME-2024, analysis notebook showing CoT-length-vs-step curve, 5-min Loom demo, blog post.

**Success number to hit:** GSM8K accuracy ≥ 60% (base model is ~50% with CoT prompting), MATH-500 ≥ 40%.

## Why This Project Exists

R1-style reasoning training is the most-discussed RL+LLM topic of 2025–2026. Hiring managers at DeepSeek/Anthropic/OpenAI/xAI want candidates who have *actually run* GRPO on a real reasoning task — not just read the paper. This project proves you can.

## Prerequisites

- Track 0 (`01_TRACK_0_SHARED_INFRA.md`) complete
- Read: `/home/laptop/AUtonomous/RL_Vault/05_2026_Frontier/GRPO_and_DeepSeek_R1.md`
- Existing reference code: `/home/laptop/AUtonomous/rl-portfolio/07-rlhf-grpo/` (GRPO scaffold to study, not copy)
- Hugging Face account with write access (for pushing adapter)
- Colab Pro free trial OR Kaggle account (need ~30hr T4)
- vLLM installed for fast rollouts (`pip install vllm==0.6.5`)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  GRPO Training Loop                                         │
│                                                             │
│  Prompt batch (B=4) ──► vLLM rollout (G=8 per prompt)       │
│         │                       │                           │
│         │                       ▼                           │
│         │              [B*G generations]                    │
│         │                       │                           │
│         │                       ▼                           │
│         │           Reward fn: extract \boxed{} → match     │
│         │                       │                           │
│         │                       ▼                           │
│         │           Group-relative advantage:               │
│         │           A_i = (r_i - mean_g) / (std_g + 1e-8)   │
│         │                       │                           │
│         ▼                       ▼                           │
│  Qwen2.5-Math-1.5B + LoRA  ◄── Policy gradient update      │
│  (4-bit base, LoRA rank 32       (clipped, with KL to ref) │
│   on q,k,v,o,gate,up,down)                                  │
└─────────────────────────────────────────────────────────────┘
```

**Model:** `Qwen/Qwen2.5-Math-1.5B`
- Loaded with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)`
- LoRA via PEFT: rank=32, alpha=64, dropout=0.05, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
- Reference model = same base, no LoRA, frozen (used for KL term)

**Rollout:** vLLM with the same base model + adapter loaded dynamically each epoch. Faster than HF `.generate()` by ~10×.

**Algorithm:** GRPO (group size 8, no critic network)
- Group-relative advantage: `A_i = (r_i - mean_group) / (std_group + 1e-8)`
- PPO-style clipped objective: `min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)`, ε=0.2
- KL penalty to reference: β=0.01 (low — we want exploration)
- No value function (this is GRPO's whole point)

**Reward:**
- `1.0` if `\boxed{X}` is extractable and equals gold answer
- `0.1` format bonus if `\boxed{}` exists at all (anti-mode-collapse)
- `0.0` otherwise

## Folder Structure to Create

```
/home/laptop/AUtonomous/rl-advanced/projects/a1-r1-zero-mini/
├── README.md
├── configs/
│   ├── smoke.yaml                  # 50 steps, batch=1, group=2, for CPU smoke
│   ├── base.yaml                   # 2000 steps, batch=4, group=8 (the main run)
│   └── ablations/
│       ├── grpo_vs_ppo.yaml        # PPO with value head, same data
│       ├── group_size_4.yaml       # G=4
│       ├── group_size_16.yaml      # G=16
│       ├── no_kl.yaml              # β=0
│       └── no_format_bonus.yaml    # format reward = 0
├── src/
│   ├── __init__.py
│   ├── data.py                     # GSM8K + MATH loaders, prompt template
│   ├── reward.py                   # Answer extraction + scoring
│   ├── grpo_trainer.py             # GRPO loop (subclass shared.trainer.BaseTrainer)
│   ├── kl_controller.py            # Adaptive KL (InstructGPT style)
│   ├── generate.py                 # vLLM-based rollout wrapper
│   └── model_setup.py              # Load Qwen 4-bit + LoRA + ref
├── eval/
│   ├── __init__.py
│   ├── gsm8k.py
│   ├── math500.py
│   ├── aime2024.py
│   └── run_all.py                  # Runs all 3, writes results/<X>/eval.json
├── notebooks/
│   ├── colab_train.ipynb           # one-click launch (uses shared.colab_runner)
│   ├── analysis.ipynb              # CoT length curve, reward histogram, sample inspection
│   └── demo.ipynb                  # Live chat with trained model (Gradio embed)
├── results/
│   └── .gitkeep
├── scripts/
│   ├── train.py                    # `python -m projects.a1-r1-zero-mini.scripts.train`
│   ├── eval.py
│   ├── push_adapter.py             # Push LoRA to HF Hub
│   └── record_demo.py              # Record demo video
└── tests/
    └── test_reward.py              # Unit tests for answer extraction
```

## Tasks

### Phase 1: Data Pipeline

- [ ] **Task 1.1** — `src/data.py`: download GSM8K (`openai/gsm8k`, "main") and MATH (`hendrycks/competition_math`). Cache to `/home/laptop/AUtonomous/rl-advanced/data/`.
- [ ] **Task 1.2** — Define prompt template:
  ```python
  SYSTEM = "You are a math reasoning assistant. Think step by step and put your final answer inside \\boxed{}."
  USER = "{question}"
  ```
  Apply Qwen chat template.
- [ ] **Task 1.3** — Create `train_dataset` (GSM8K train + MATH train, ~13.5k problems) and `held_out` for monitoring (200 random MATH train problems not used for RL).

### Phase 2: Reward Function (`src/reward.py`)

- [ ] **Task 2.1** — Implement `extract_boxed(text: str) -> str | None`. Handles nested braces: `\\boxed{\\frac{1}{2}}`.
- [ ] **Task 2.2** — Implement `normalize_answer(ans: str) -> str`. Strip whitespace, normalize fractions (`\\frac{a}{b}` → `a/b`), strip `\\text{}`, etc.
- [ ] **Task 2.3** — Implement `compute_reward(generation: str, gold_answer: str) -> float`:
  ```
  - 1.0 if normalize(extract_boxed(generation)) == normalize(gold_answer)
  - 0.1 if extract_boxed returns non-None but doesn't match
  - 0.0 otherwise
  ```
- [ ] **Task 2.4** — Unit tests in `tests/test_reward.py`. ≥10 cases, including edge cases (no box, nested braces, fractions, negative numbers).

### Phase 3: Model Setup (`src/model_setup.py`)

- [ ] **Task 3.1** — `load_policy_model(config) -> (model, tokenizer)`:
  - Load Qwen2.5-Math-1.5B with `BitsAndBytesConfig` (4-bit nf4, compute bf16)
  - Wrap with PEFT LoRA (target modules listed above)
  - Print trainable params (should be ~15M)
- [ ] **Task 3.2** — `load_reference_model(config) -> model`:
  - Same base, 4-bit, no LoRA, `model.eval()`, no grad
- [ ] **Task 3.3** — `save_adapter(model, path)` and `load_adapter(model, path)` helpers

### Phase 4: vLLM Rollout (`src/generate.py`)

- [ ] **Task 4.1** — Implement `VLLMRollout` class:
  ```python
  class VLLMRollout:
      def __init__(self, base_model_id: str, adapter_path: str | None,
                   max_tokens: int = 1024, temperature: float = 1.0): ...
      def reload_adapter(self, adapter_path: str) -> None: ...
      def generate(self, prompts: list[str], n: int) -> list[list[str]]:
          """Returns prompts × n generations."""
  ```
- [ ] **Task 4.2** — Use vLLM's `LoRARequest` to load adapter dynamically without restarting engine.
- [ ] **Task 4.3** — Benchmark: should generate 32 sequences of 1024 tokens in <60s on T4.

### Phase 5: GRPO Trainer (`src/grpo_trainer.py`)

- [ ] **Task 5.1** — Subclass `shared.trainer.BaseTrainer`. Override `train_step`:
  ```
  Inputs: list of B prompts
  1. Rollout G generations per prompt via VLLMRollout → B*G sequences
  2. Compute rewards via reward.compute_reward → B*G floats
  3. Group-normalize: for each prompt, A_i = (r_i - mean) / (std + 1e-8)
  4. Recompute logprobs on policy and reference (token-level)
  5. Compute clipped surrogate loss + KL term
  6. Backward, optimizer step
  7. Return: {loss, mean_reward, mean_cot_length, kl_div, clip_frac}
  ```
- [ ] **Task 5.2** — Save adapter every `save_every` steps, push to HF Hub at end.
- [ ] **Task 5.3** — Log per-step metrics via `DualLogger`: `train/loss`, `train/mean_reward`, `train/mean_cot_length`, `train/format_rate`, `train/kl_div`, `train/clip_frac`.

### Phase 6: KL Controller (`src/kl_controller.py`)

- [ ] **Task 6.1** — Implement `AdaptiveKLController(init_beta=0.01, target_kl=0.05, horizon=100)` from InstructGPT paper. Adjusts β based on observed KL.

### Phase 7: Train Script (`scripts/train.py`)

- [ ] **Task 7.1** — CLI: `python scripts/train.py --config configs/base.yaml [--override key=value]`
- [ ] **Task 7.2** — Wires together: data, reward, model, ref, vLLM, trainer, logger.
- [ ] **Task 7.3** — Resume-from-checkpoint supported via `--resume_from <path>`.

### Phase 8: Evals (`eval/`)

- [ ] **Task 8.1** — `eval/gsm8k.py`: load test set (1319 problems), run greedy generation, score with reward fn. Return `{accuracy, n_samples, mean_cot_length}`.
- [ ] **Task 8.2** — `eval/math500.py`: same but on MATH-500 subset (HF: `HuggingFaceH4/MATH-500`).
- [ ] **Task 8.3** — `eval/aime2024.py`: 30 problems from AIME 2024 (HF: `Maxwell-Jia/AIME_2024`). Use Best-of-N (N=8) majority voting for this one.
- [ ] **Task 8.4** — `eval/run_all.py`: runs all 3, also runs base-model-no-finetune for comparison, writes `results/a1-r1-zero-mini/eval.json` following the shared.eval_harness schema.

### Phase 9: Configs

- [ ] **Task 9.1** — `configs/smoke.yaml` (must run on CPU in <5 min):
  ```yaml
  model: {base_id: Qwen/Qwen2.5-Math-1.5B, lora_rank: 4, load_4bit: false}
  data: {dataset: gsm8k, n_train: 8}
  training: {steps: 5, batch_prompts: 1, group_size: 2, lr: 1e-5, max_tokens: 64}
  rollout: {temperature: 1.0, top_p: 0.95, use_vllm: false}
  logging: {project: a1-smoke, wandb: false}
  ```
- [ ] **Task 9.2** — `configs/base.yaml` (main run, ~30hr T4):
  ```yaml
  model: {base_id: Qwen/Qwen2.5-Math-1.5B, lora_rank: 32, lora_alpha: 64, load_4bit: true}
  data: {datasets: [gsm8k, math], total_examples: 13500}
  training:
    steps: 2000
    batch_prompts: 4
    group_size: 8
    lr: 5e-6
    grad_accum: 1
    max_grad_norm: 1.0
    eval_every: 200
    save_every: 500
  rollout: {temperature: 1.0, top_p: 0.95, max_tokens: 1024, use_vllm: true}
  loss: {clip_eps: 0.2, kl_init_beta: 0.01, target_kl: 0.05, format_bonus: 0.1}
  logging: {project: a1-r1-zero-mini, wandb: true}
  ```
- [ ] **Task 9.3** — Ablations under `configs/ablations/`. Each is a delta from base.

### Phase 10: Notebooks

- [ ] **Task 10.1** — `notebooks/colab_train.ipynb`: 4 cells.
  1. `from shared.colab_runner import bootstrap; bootstrap(...)`
  2. `huggingface-cli login` + `wandb login`
  3. `!python -m projects.a1-r1-zero-mini.scripts.train --config configs/base.yaml`
  4. `!python -m projects.a1-r1-zero-mini.scripts.eval`
- [ ] **Task 10.2** — `notebooks/analysis.ipynb`:
  - Load wandb run history, plot CoT length vs step (THE famous R1 plot)
  - Plot mean reward, format rate, KL over time
  - Sample 5 generations from step 0, step 500, step 1500 — show CoT evolution
  - Heatmap of accuracy by difficulty level (MATH levels 1–5)
- [ ] **Task 10.3** — `notebooks/demo.ipynb`: Gradio interface for chatting with the model. Cell that pulls adapter from HF Hub and serves it.

### Phase 11: Demo Recording & Write-Up

- [ ] **Task 11.1** — `scripts/record_demo.py`: scripted Q&A on 5 hard problems (AIME, MATH level 5). Record screen via OBS or Loom. Save as `assets/demo.mp4`.
- [ ] **Task 11.2** — Push final LoRA adapter to HF Hub: `scripts/push_adapter.py --repo <user>/r1-zero-mini-v1`.
- [ ] **Task 11.3** — Write `README.md` for the project: overview, results table, architecture diagram, link to HF adapter, link to demo, link to blog post.
- [ ] **Task 11.4** — Write blog post draft at `assets/BLOG.md`: "Reproducing R1-Zero on 1 GPU — what I learned about GRPO". Sections: (1) why, (2) setup, (3) the bug I hit and fixed, (4) the aha moment, (5) what I'd do differently.

## Acceptance Criteria

- [ ] Smoke test passes on CPU in <5 min
- [ ] Full training completes within 30hr on Colab T4
- [ ] Eval JSON shows GSM8K ≥ 60% (up from ~50% base), MATH-500 ≥ 40%, AIME ≥ 5/30
- [ ] CoT-length-vs-step plot in `analysis.ipynb` shows clear upward trend
- [ ] At least 3 ablations completed (grpo_vs_ppo, group_size_4, no_kl)
- [ ] LoRA adapter pushed to HF Hub and loadable by anyone
- [ ] Demo video recorded
- [ ] Blog post written
- [ ] Project README updated with results table

## Compute Budget

| Phase | Hardware | Time |
|---|---|---|
| Phase 1–8 dev | CPU laptop | 5 days |
| Smoke test | CPU laptop | 5 min |
| Full training | Colab T4 | ~30hr (split across 3 sessions due to 12hr cap) |
| Eval (GSM8K + MATH-500) | Colab T4 | ~3hr |
| AIME with BoN | Colab T4 | ~2hr |

## Common Pitfalls

1. **vLLM + LoRA reload** — vLLM caches engines; calling `LLM(...)` twice OOMs. Use `LoRARequest` to swap adapters on the same engine.
2. **Reward hacking via format bonus** — model might output `\boxed{}` with nothing inside. Mitigation: require `extract_boxed` returns non-empty string.
3. **KL explosion** — too-low β + high entropy = policy drifts wildly. Use adaptive KL controller, watch `train/kl_div` curve.
4. **4-bit + LoRA + training** — make sure `model.gradient_checkpointing_enable()` and `model.enable_input_require_grads()` are called.
5. **Colab disconnect** — checkpoint every 500 steps to Drive. Resume from latest on restart.
6. **vLLM version mismatch** — vLLM is API-unstable. Pin `vllm==0.6.5`. If a newer version is needed, expect API breakage.
7. **MATH dataset license** — uses Apache 2.0 but check terms before redistribution.

## References

- DeepSeek-R1 paper: https://arxiv.org/abs/2501.12948
- GRPO algorithm (DeepSeekMath paper): https://arxiv.org/abs/2402.03300
- TRL GRPO Trainer source (reference impl): https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py
- vLLM LoRA docs: https://docs.vllm.ai/en/latest/models/lora.html
- Existing GRPO scaffold in this user's repo: `/home/laptop/AUtonomous/rl-portfolio/07-rlhf-grpo/`
