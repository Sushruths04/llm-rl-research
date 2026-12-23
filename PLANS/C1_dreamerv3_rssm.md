# Project C1 — DreamerV3 Full Reproduction on Crafter (FLAGSHIP — Track C)

## Goal

Implement DreamerV3 *faithfully* (not the "lite" version in `rl-portfolio/02-world-model-vision/`) — symlog returns, percentile critic normalization, free-bits KL, KL balancing, categorical latents — and reproduce paper-comparable numbers on the Crafter benchmark.

**Success number to hit:** Crafter score ≥ 12 (Hafner DreamerV3 paper: ~14.5 at 1M env steps; we target within reasonable error with limited compute).

## Why This Project Exists

Faithful paper reproduction is the highest-signal artifact for an RL research engineer. Crafter is the headline benchmark in the DreamerV3 paper. Your existing P0 and P2 work used the "lite" architecture on toy envs — this is the real thing.

## Prerequisites

- Track 0 complete
- Read: `/home/laptop/AUtonomous/RL_Vault/03_Model_Based_RL/RSSM_Architecture.md` and `Imagination_Rollouts.md`
- Reference: `/home/laptop/AUtonomous/rl-portfolio/02-world-model-vision/` (the lite version) — study, don't copy.
- Crafter env: `pip install crafter`
- Kaggle P100 (T4 also works, slower)

## Architecture (full DreamerV3 spec — must match paper)

```
WORLD MODEL:
  Encoder (CNN): 64×64×3 → 1024-dim feature
  RSSM:
    - Stochastic state z: 32 categorical, 32 classes each → flatten to 1024 dim
    - Deterministic state h: 4096-dim GRU
  Decoder: 1024 → 64×64×3 reconstruction
  Reward head: predicts symlog(reward), MSE loss in symlog space
  Continue head: Bernoulli predictor

ACTOR:
  Input: (h, z), Output: action distribution
  3-layer MLP, hidden 1024, layernorm, SiLU
  Loss: -E[ stop_grad(percentile_normalized_lambda_return) * log π(a) ] - η * entropy

CRITIC:
  Input: (h, z), Output: scalar value (symlog space)
  Same architecture as actor
  Target network: EMA decay 0.98
  Loss: discretized regression with two-hot encoding (255 bins from -20 to +20 in symlog space)

LOSSES:
  L_dyn = max(1.0, KL(stop_grad(post) || prior))     # free bits, with KL balance 0.5
  L_rep = max(1.0, KL(post || stop_grad(prior)))
  L_pred = -log p(obs|h,z) - log p(rew|h,z) - log p(cont|h,z)
  Total: L_pred + β_dyn * L_dyn + β_rep * L_rep
```

**Key DreamerV3 details (must implement, not skip):**
- **Symlog transform** for rewards/values: `symlog(x) = sign(x) * log(|x|+1)`
- **Two-hot encoded critic** (255 bins in [-20, 20] symlog)
- **Percentile-based return normalization**: `S = max(1, p95 - p5)` over last 64k returns
- **Free bits** = 1 nat per dim
- **KL balancing**: 0.5 weight on dyn vs rep loss
- **Imagination horizon** = 15
- **γ = 0.997**, λ-return computation with λ=0.95
- **Replay**: uniform sampling, sequences of length 64
- **Train ratio**: 32 (i.e., 32 gradient steps per env step at start; throttled by buffer)

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/c1-dreamerv3-full/
├── README.md
├── configs/
│   ├── smoke.yaml
│   ├── crafter_1M.yaml          # Main 1M-step run
│   ├── crafter_500K.yaml        # Smaller budget run for quick iteration
│   └── ablations/
│       ├── no_symlog.yaml
│       ├── continuous_latent.yaml      # Gaussian instead of categorical
│       ├── no_two_hot_critic.yaml
│       ├── no_percentile_norm.yaml
│       └── horizon_5.yaml
├── src/
│   ├── encoder_decoder.py       # CNN encoder/decoder
│   ├── rssm.py                  # Categorical RSSM with GRU
│   ├── symlog.py                # symlog/symexp + two-hot encoding
│   ├── percentile_normalizer.py
│   ├── world_model.py           # Wires encoder + RSSM + heads + losses
│   ├── actor_critic.py          # AC trained on imagined rollouts
│   ├── replay_buffer.py         # Sequence replay
│   ├── trainer.py               # Train loop
│   └── env_wrapper.py           # Crafter env wrapper, frame stack, action repeat
├── eval/
│   ├── crafter_eval.py          # 22 achievement unlocks
│   └── compare_paper.py         # Table vs DreamerV3 paper Table 2
├── notebooks/{train, analysis, compare}.ipynb
├── results/.gitkeep
└── scripts/{train, eval, push}
```

## Tasks

### Phase 1: Symlog + Two-Hot Critic
- [ ] **Task 1.1** — `src/symlog.py`: `symlog`, `symexp`, `two_hot_encode(value, bins)`, `two_hot_decode(probs, bin_centers)`.
- [ ] **Task 1.2** — Unit tests: round-trip encode/decode within numerical precision.

### Phase 2: RSSM (`src/rssm.py`)
- [ ] **Task 2.1** — Implement RSSM with **categorical** stochastic latents (32 classes × 32 dims = 1024 total), straight-through estimator.
- [ ] **Task 2.2** — GRU dynamics on `(h_t, z_t, a_t) -> h_{t+1}`.
- [ ] **Task 2.3** — Prior: predict `z_{t+1}` distribution from `h_{t+1}` only.
- [ ] **Task 2.4** — Posterior: predict `z_t` distribution from `h_t, encoder(obs_t)`.

### Phase 3: World Model (`src/world_model.py`)
- [ ] **Task 3.1** — Assemble encoder + RSSM + decoder + reward head + continue head.
- [ ] **Task 3.2** — Loss: L_pred (reconstruction MSE in pixel space + symlog reward MSE + BCE continue) + β_dyn * KL_dyn (with KL balance 0.5) + β_rep * KL_rep. Free bits = 1 nat.

### Phase 4: Actor-Critic (`src/actor_critic.py`)
- [ ] **Task 4.1** — Critic with two-hot encoded output (255 bins in symlog space [-20, 20]).
- [ ] **Task 4.2** — Compute λ-returns over imagined horizon=15.
- [ ] **Task 4.3** — Percentile normalization: maintain rolling buffer of last 64k returns, compute p5, p95.
- [ ] **Task 4.4** — Actor loss: REINFORCE with stop_grad on normalized returns, plus entropy bonus η=3e-4.
- [ ] **Task 4.5** — Target critic: EMA decay 0.98.

### Phase 5: Replay + Trainer
- [ ] **Task 5.1** — `replay_buffer.py`: stores transitions, samples sequences of length 64. Uniform sampling.
- [ ] **Task 5.2** — `trainer.py`: orchestrates: env interaction (1 step), buffer add, sample sequence, world-model update, imagine rollouts, actor-critic update. Train ratio enforced.

### Phase 6: Crafter Wrapper (`src/env_wrapper.py`)
- [ ] **Task 6.1** — Crafter at 64×64. Action repeat 1. Reward clipping disabled (use symlog instead).

### Phase 7: Configs
- [ ] **Task 7.1** — `configs/crafter_1M.yaml`: hyperparams exactly from DreamerV3 paper Table B.1 for Crafter (sizes match `large` config for benchmarks).

### Phase 8: Evaluation
- [ ] **Task 8.1** — `crafter_eval.py`: run 100 evaluation episodes (deterministic mode = argmax action), track unlock rate of each of 22 achievements. Compute Crafter score = `exp(mean(log(1 + unlock_rate_i * 100))) - 1`.
- [ ] **Task 8.2** — `compare_paper.py`: print side-by-side table with DV3 paper numbers.

### Phase 9: Notebooks
- [ ] **Task 9.1** — Training curves: world-model loss, KL, reconstruction, actor return, critic return prediction error.
- [ ] **Task 9.2** — Per-achievement unlock-rate over training (22 lines).
- [ ] **Task 9.3** — Imagination rollouts: render decoded frames from a 50-step imagination starting from a real state. Compare to actual env rollout under same actions — visual proof world model is faithful.

## Acceptance Criteria
- [ ] World model trains stably (no KL explosion, recon loss decreasing)
- [ ] Crafter score ≥ 12 at 1M env steps (paper ~14.5)
- [ ] At least 18 of 22 achievements unlocked at some point during training
- [ ] At least 3 ablations completed (no_symlog, continuous_latent, no_percentile_norm)
- [ ] Imagination rollouts rendered (visual proof of fidelity)
- [ ] Comparison table to paper Table 2
- [ ] Checkpoint on HF Hub
- [ ] Blog post: "Reproducing DreamerV3 on a free GPU — what the paper doesn't tell you"

## Compute Budget
| Phase | Hardware | Time |
|---|---|---|
| Dev + smoke | CPU | 7 days |
| 1M-step run | Kaggle P100 | ~25hr (split across 2 sessions) |
| Each ablation | Kaggle P100 | ~10hr (500K steps) |
| Eval | CPU/P100 | ~30 min |

## Common Pitfalls
1. **KL balancing direction** — easy to mix up dyn vs rep KL. dyn: train prior to match posterior (so prior is informative). rep: train posterior to match prior (so encoder doesn't ignore dynamics). Get this wrong and either KL explodes or posterior collapses.
2. **Free bits** — without the max(1.0, KL) cutoff, KL goes to zero and posterior collapses.
3. **Categorical straight-through** — gradients only flow through the soft path. Common bug: forgetting to add `stop_gradient(z_hard - z_soft) + z_soft` pattern.
4. **Two-hot encoding bins** — must use symlog-spaced bins, not linear. Otherwise tails are under-resolved.
5. **Replay sampling on early steps** — when buffer is tiny, sampling sequences fails. Warmup: collect 1000 env steps before training starts.
6. **Train ratio runtime cost** — train ratio 32 is heavy; on T4 you'll get ~30 env steps/sec total. 1M steps ≈ 10hr just in env time + much more in gradient time. Use train ratio 16 if needed and report the change.

## References
- DreamerV3 paper: https://arxiv.org/abs/2301.04104
- Official DreamerV3 code (JAX, study not copy): https://github.com/danijar/dreamerv3
- Crafter benchmark: https://github.com/danijar/crafter
- Lite version reference in your repo: `/home/laptop/AUtonomous/rl-portfolio/02-world-model-vision/`
