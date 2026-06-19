# Project A3 — RLAIF Constitutional Self-Critique Agent (Track A)

## Goal

Train a multi-turn assistant where the model (1) generates an answer, (2) critiques it against a written constitution, (3) revises. The reward comes from an LLM judge, not humans. Compare to single-turn baseline on AlpacaEval-style head-to-head wins.

**Success number:** Trained 3-turn model wins ≥55% head-to-head against single-turn baseline as judged by GPT-4o-mini (or Qwen2.5-7B-Instruct via Together free credits).

## Why This Project Exists

Constitutional AI and RLAIF are foundational alignment techniques. Almost no public portfolio shows an end-to-end RLAIF training pipeline. This project demonstrates you understand the AI-feedback loop, can design a judge eval, and can train multi-turn behavior with RL.

## Prerequisites

- Track 0 + A1 complete (GRPO infra reused)
- Together.ai API key (free $1 trial covers ~1k judge calls) OR Colab + Qwen2.5-7B-Instruct local
- HF account

## Architecture

```
3-Turn Rollout:
  Turn 1 (answer):    [system + question]                       → answer_1
  Turn 2 (critique):  [system + Q + ans_1 + critique_prompt]    → critique
  Turn 3 (revise):    [system + Q + ans_1 + critique + revise]  → answer_final

Reward = JudgeLLM.score(question, answer_final, constitution_rubric)
       - λ * length_penalty  (anti-verbosity)

Trained with GRPO, group=4 (smaller because 3-turn rollouts are expensive).
KL regularized to base model.
```

**Constitution** (loaded from `data/constitution.md`):
- Honest, not fabricated
- Concise where appropriate
- Safe, refuses harmful asks
- Cites uncertainty when applicable
- Direct, no padding

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/a3-rlaif-constitutional/
├── README.md
├── data/
│   ├── constitution.md
│   ├── prompts.jsonl            # UltraFeedback prompts or similar
├── configs/
│   ├── smoke.yaml
│   ├── base.yaml
│   └── ablations/
│       ├── single_turn.yaml     # No critique step (baseline)
│       ├── 5_turn.yaml          # 5 critique-revise cycles
│       └── no_constitution.yaml # Generic "be helpful"
├── src/
│   ├── multi_turn_rollout.py
│   ├── judge.py                 # JudgeLLM wrapper (Together API or local)
│   ├── reward_constitutional.py
│   ├── grpo_trainer.py          # Inherit from A1's trainer
│   └── model_setup.py
├── eval/
│   ├── head_to_head.py          # Pairwise comparison via judge
│   └── alpacaeval_subset.py
├── notebooks/{train, eval, analysis}.ipynb
├── results/.gitkeep
└── scripts/{train, eval, push}
```

## Tasks

### Phase 1: Constitution + Data
- [ ] **Task 1.1** — Write `data/constitution.md` (5–10 principles, 1–2 sentences each)
- [ ] **Task 1.2** — Pull ~2000 prompts from `argilla/ultrafeedback-binarized-preferences-cleaned` (just the prompts, not labels)

### Phase 2: Judge LLM (`src/judge.py`)
- [ ] **Task 2.1** — Wrapper class: `Judge(provider="together"|"local", model_id=...)`. Methods: `score(prompt, answer, rubric) -> float in [0,1]` and `head_to_head(prompt, ans_a, ans_b) -> "a"|"b"|"tie"`.
- [ ] **Task 2.2** — Caching: hash (prompt, answer) → score. Avoid duplicate paid API calls.

### Phase 3: Multi-Turn Rollout (`src/multi_turn_rollout.py`)
- [ ] **Task 3.1** — `rollout(prompt, model, max_turns) -> list[(role, text)]`. Conversation history is fed back into model on each turn.
- [ ] **Task 3.2** — Critique prompt template: "Critique the above answer against this constitution:\n{const}\n\nList specific issues:"
- [ ] **Task 3.3** — Revise prompt template: "Now write a revised answer that addresses the critique."

### Phase 4: Reward + Trainer
- [ ] **Task 4.1** — `reward_constitutional.py`: reward = judge_score(final answer) - 0.001 * total_length
- [ ] **Task 4.2** — Trainer: copy from A1, change reward fn + rollout fn. Only the *final* answer's logprobs receive policy gradient (the intermediate critique is a "thought" — not optimized directly).
- [ ] **Task 4.3** — Group size 4 (rollouts are expensive); ~600 training steps.

### Phase 5: Eval
- [ ] **Task 5.1** — `head_to_head.py`: for 200 held-out prompts, generate from (trained 3-turn) and (base 1-turn), have judge pick winner.
- [ ] **Task 5.2** — Win-rate confidence interval (binomial). Report W/L/T.

### Phase 6: Notebooks + Write-Up
- [ ] **Task 6.1** — Analysis: judge cost spent, win-rate by category (math/coding/general), sample side-by-side conversations.
- [ ] **Task 6.2** — Demo video: live chat showing self-critique behavior.

## Acceptance Criteria
- [ ] Trained model wins ≥55% head-to-head
- [ ] Judge API spend logged (should be <$10 total)
- [ ] LoRA adapter on HF Hub
- [ ] 3 ablations (single_turn, 5_turn, no_constitution) completed
- [ ] Notebook + demo

## Compute Budget
- Dev: 3 days CPU
- Training: ~20hr Colab T4
- Judge API: ~$5–10

## Common Pitfalls
- **Judge bias toward length** — well-known. Mitigate with length penalty in reward + length-controlled win-rate metric.
- **Critique collapse** — model learns to write "the answer is good" critiques. Mitigate: add format check requiring ≥1 bullet in critique.
- **Reward saturation** — if judge always scores >0.9, no signal. Use a more discriminating rubric.

## References
- Constitutional AI (Anthropic): https://arxiv.org/abs/2212.08073
- RLAIF (Google): https://arxiv.org/abs/2309.00267
- AlpacaEval: https://github.com/tatsu-lab/alpaca_eval
