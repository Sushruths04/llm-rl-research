# Project A2 — Process Reward Model + Tree Search (Track A)

## Goal

Train a Process Reward Model (PRM) on the PRM800K / Math-Shepherd dataset that scores each intermediate reasoning step. At inference, use the PRM to guide step-level beam search and Best-of-N (N=16) sampling. Show measurable accuracy lift on MATH-500 over single-shot CoT. This is the public-domain version of what powers OpenAI o1.

**Success number to hit:** MATH-500 accuracy lift of ≥5 absolute points over greedy single-shot baseline with the same base model.

## Why This Project Exists

Test-time compute scaling via PRMs + search is the second-most-discussed RL+LLM theme of 2026 (after R1-style training). Almost no public portfolio has a working PRM+search pipeline. Building one signals strong frontier awareness.

## Prerequisites

- Track 0 complete
- A1 complete (you'll reuse the Qwen2.5-Math-1.5B base + answer-extraction utilities)
- HF account + ~15GB free for PRM800K cache
- Colab T4

## Architecture

**Two-stage system:**

```
Stage 1: PRM TRAINING
[Prompt + partial reasoning steps]
            ↓
Qwen2.5-Math-1.5B-Instruct (frozen) + regression head per step
            ↓
Predicts per-step quality score [0, 1]

Trained on: PRM800K or Math-Shepherd
Loss: BCE on step-level labels


Stage 2: INFERENCE-TIME SEARCH
For each test problem:
  1. Generate top-K candidate first steps (sampling, K=4)
  2. Score each with PRM
  3. Keep top-B (beam=4); expand each with K candidate next steps
  4. Repeat until \boxed{} or max depth (10 steps)
  5. Among final beams, take majority vote on \boxed{} extraction
```

## Folder Structure to Create

```
/home/laptop/AUtonomous/rl-advanced/projects/a2-prm-tree-search/
├── README.md
├── configs/
│   ├── smoke.yaml
│   ├── prm_train.yaml
│   └── inference_search.yaml
├── src/
│   ├── __init__.py
│   ├── prm_model.py              # Qwen base + per-step regression head
│   ├── data_prm800k.py           # Loader + preprocessing
│   ├── prm_trainer.py            # Subclass shared.trainer.BaseTrainer
│   ├── step_splitter.py          # Splits a generation into reasoning steps
│   ├── beam_search.py            # PRM-guided step-level beam
│   ├── best_of_n.py              # PRM-scored Best-of-N
│   └── mcts.py                   # (Optional / stretch) MCTS with PRM as value
├── eval/
│   ├── math500_greedy.py         # Baseline: single-shot CoT, greedy
│   ├── math500_bon.py            # Best-of-N w/ PRM
│   ├── math500_beam.py           # Step-level beam w/ PRM
│   └── run_all.py
├── notebooks/
│   ├── colab_train_prm.ipynb
│   ├── colab_eval_search.ipynb
│   └── analysis.ipynb            # accuracy-vs-N curve, accuracy-vs-beam-width
├── results/.gitkeep
└── scripts/{train_prm, eval, push}
```

## Tasks

### Phase 1: PRM800K Data Pipeline

- [ ] **Task 1.1** — Download `RLHFlow/Math-Shepherd` (or `peiyi9979/Math-Shepherd`) from HF. ~800k labeled step-level annotations.
- [ ] **Task 1.2** — `src/data_prm800k.py`: tokenize each prompt + prefix-of-steps, label = score at each step boundary.
- [ ] **Task 1.3** — `src/step_splitter.py`: split a reasoning chain on `\n\n` or `\nStep N:` markers. Provide both split fns; configurable per dataset.

### Phase 2: PRM Model (`src/prm_model.py`)

- [ ] **Task 2.1** — Subclass `transformers.PreTrainedModel`. Base = Qwen2.5-Math-1.5B-Instruct (4-bit, LoRA rank 16). Add a regression head: linear layer on top of the last hidden state at each `\n\n` token, outputs scalar.
- [ ] **Task 2.2** — Forward signature: `(input_ids, attention_mask, step_boundary_mask) -> step_scores`.

### Phase 3: PRM Training (`src/prm_trainer.py`)

- [ ] **Task 3.1** — BCE loss on step scores; mask non-boundary tokens.
- [ ] **Task 3.2** — `configs/prm_train.yaml`: 3 epochs, batch 16 (with grad accum), LR 1e-5, cosine schedule.
- [ ] **Task 3.3** — Log to wandb: loss, AUC on held-out 5% of dataset.

### Phase 4: Inference Search (`src/`)

- [ ] **Task 4.1** — `best_of_n.py`: given a prompt, sample N=16 completions, score each with PRM (sum of step scores OR final step score), return the best.
- [ ] **Task 4.2** — `beam_search.py`: step-level beam.
  ```
  beams = [empty_prefix]
  for depth in range(10):
      candidates = []
      for prefix in beams:
          new_steps = sample K=4 next-steps from policy(prompt + prefix)
          for s in new_steps: candidates.append(prefix + s, prm_score(prefix + s))
      beams = top-B (B=4) candidates by PRM score
      if all beams have \boxed{}: break
  return majority_vote(beams)
  ```
- [ ] **Task 4.3** — (Optional) `mcts.py`: PRM as the value function, UCB-style exploration. Stretch goal — only if time allows.

### Phase 5: Evaluation

- [ ] **Task 5.1** — `eval/math500_greedy.py`: baseline, single-shot.
- [ ] **Task 5.2** — `eval/math500_bon.py`: Best-of-N for N=4, 8, 16, 32. Curve: accuracy vs N.
- [ ] **Task 5.3** — `eval/math500_beam.py`: beam search for beam=2, 4, 8.
- [ ] **Task 5.4** — `eval/run_all.py`: writes `results/a2-prm-tree-search/eval.json` with all configs side by side.

### Phase 6: Analysis Notebook

- [ ] **Task 6.1** — `analysis.ipynb`:
  - Accuracy-vs-N curve for BoN (should be log-linear)
  - Accuracy-vs-beam-width curve
  - 3 case studies: problem where greedy fails, BoN-16 succeeds, show the PRM scores per step
  - PRM AUC on held-out validation

### Phase 7: Write-Up

- [ ] **Task 7.1** — README with results table comparing all search methods.
- [ ] **Task 7.2** — Push PRM checkpoint to HF Hub as `<user>/prm-math-shepherd-mini`.
- [ ] **Task 7.3** — Blog post draft: "Test-time compute scaling on a single GPU".

## Acceptance Criteria

- [ ] PRM trained, AUC ≥ 0.75 on held-out
- [ ] All 3 eval methods produce JSON
- [ ] BoN-16 shows ≥5pt lift on MATH-500 over greedy
- [ ] Beam search ≥ BoN-16 (this is the interesting research result)
- [ ] PRM pushed to HF Hub
- [ ] Analysis notebook complete

## Compute Budget

| Phase | Hardware | Time |
|---|---|---|
| Dev + smoke | CPU | 3 days |
| PRM training | Colab T4 | ~15hr |
| Eval all configs on MATH-500 | Colab T4 | ~8hr |

## Common Pitfalls

- **Step boundary detection is noisy** — models output inconsistent step markers. Use `\n\n` as primary, fall back to `\n` if too few steps detected.
- **PRM overconfidence** — model learns to assign high score to common patterns. Sanity check: PRM should give intermediate scores to plausible-but-wrong reasoning. Inspect a few manually.
- **BoN diversity collapse** — at low temperature, the N samples are nearly identical. Use temp=0.8 minimum.
- **Beam search compute** — beam=4, depth=10, K=4 = 160 generations per problem. Use vLLM with batched sampling.

## References

- Let's Verify Step by Step (PRM800K): https://arxiv.org/abs/2305.20050
- Math-Shepherd: https://arxiv.org/abs/2312.08935
- Scaling LLM Test-Time Compute: https://arxiv.org/abs/2408.03314
