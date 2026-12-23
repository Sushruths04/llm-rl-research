# Project C2 — IRIS / STORM: Transformer World Model on Atari100k (Track C)

## Goal

Build a GPT-style transformer world model that operates in discrete latent space (VQ-VAE tokenizer + causal transformer). Train an actor-critic on imagined trajectories from the transformer. Evaluate on Atari100k benchmark (5 representative games). Compare sample efficiency to DreamerV3.

**Success number:** Match or beat IRIS/STORM paper numbers within reasonable error on at least 3 of the 5 selected games.

## Why This Project Exists

Transformer-based world models (IRIS, STORM, TWM) are the 2023–2025 frontier of model-based RL. Replacing the RSSM GRU with a transformer brings sequence-modeling benefits — long context, parallelism — to MBRL. This is your "I can combine sequence modeling with RL" flagship.

## Prerequisites

- Track 0 + C1 (or at least understanding of world models) complete
- Atari environments: `pip install ale-py autorom gymnasium[atari,accept-rom-license]`
- Kaggle P100

## Architecture

```
TOKENIZER (VQ-VAE):
  Encoder (CNN): 64×64×3 → 8×8 spatial × 512-dim → quantize to 16 discrete tokens
  Codebook: 512 entries × 64 dim
  Decoder (CNN): tokens → 64×64×3 reconstruction
  Losses: recon MSE + commitment + codebook (EMA update standard VQ-VAE)

WORLD MODEL (Causal Transformer):
  Vocabulary: image-tokens [0..511] ∪ action-tokens [512..512+|A|-1] ∪ reward-tokens [..bins] ∪ terminal-token
  Token sequence per step: [16 image tokens, 1 action token, 1 reward token, 1 terminal token]
  → 19 tokens per env step
  Causal transformer: 6 layers, 8 heads, dim 512, ~30M params
  Trained next-token prediction (cross-entropy)
  Predict: next observation tokens (16), reward token, terminal token

ACTOR-CRITIC:
  Operates over the world model's predicted image-token sequences ("imagined rollouts")
  At each imagined step: decode tokens → latent representation → policy/value
  
TRAINING LOOP:
  1. Env interaction → store frames + actions in buffer
  2. Train tokenizer on collected frames
  3. Train world model on token sequences from buffer
  4. Imagine rollouts of length H=15 starting from buffer states
  5. Train actor + critic on imagined rollouts (REINFORCE-style or λ-returns)
```

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/c2-transformer-world-model/
├── README.md
├── configs/
│   ├── smoke.yaml
│   ├── atari_100k.yaml
│   ├── games/
│   │   ├── breakout.yaml
│   │   ├── pong.yaml
│   │   ├── freeway.yaml
│   │   ├── crazy_climber.yaml
│   │   └── kungfu_master.yaml
│   └── ablations/
│       ├── tokenizer_smaller_vocab.yaml
│       ├── transformer_layers_3.yaml
│       └── horizon_30.yaml
├── src/
│   ├── vqvae.py
│   ├── world_transformer.py
│   ├── actor_critic.py
│   ├── replay_buffer.py
│   ├── env_wrapper.py
│   ├── trainer.py
│   └── token_codec.py            # Encode/decode the unified token vocabulary
├── eval/
│   ├── atari_eval.py
│   └── compare_dreamer.py        # Side-by-side with C1's DreamerV3
├── notebooks/{train, analysis, demo}.ipynb
├── results/.gitkeep
└── scripts/{train, eval, push}
```

## Tasks

### Phase 1: VQ-VAE Tokenizer (`src/vqvae.py`)
- [ ] **Task 1.1** — CNN encoder (4 down blocks, stride 2 each) 64×64×3 → 4×4×512 → quantize.
- [ ] **Task 1.2** — Codebook size 512, dim 64. EMA codebook update (decay 0.99).
- [ ] **Task 1.3** — Decoder mirrors encoder.
- [ ] **Task 1.4** — Test: encode + decode an Atari frame, MSE should be visually small after training.

### Phase 2: Unified Token Vocab (`src/token_codec.py`)
- [ ] **Task 2.1** — Vocab layout: `[0..511] = image tokens`, `[512..512+|A|-1] = actions`, `[512+|A|..512+|A|+254] = reward bins`, terminal special.
- [ ] **Task 2.2** — `encode_step(image, action, reward, terminal) -> token_seq[19]`.
- [ ] **Task 2.3** — `decode_image(token_seq[16]) -> image` via VQ-VAE decoder.

### Phase 3: World Transformer (`src/world_transformer.py`)
- [ ] **Task 3.1** — Causal GPT-style: 6 layers, 8 heads, dim 512, rotary positional embeddings, ~30M params.
- [ ] **Task 3.2** — Context window: 20 steps × 19 tokens = 380. Increase if memory allows.
- [ ] **Task 3.3** — Loss: cross-entropy on next-token prediction. Mask: only predict at positions corresponding to next-step tokens.

### Phase 4: Actor-Critic
- [ ] **Task 4.1** — Both operate on "world state" = pooled features from tokenizer encoder of decoded imagined image.
- [ ] **Task 4.2** — Imagination rollouts: starting state from buffer, transformer generates next 15 steps autoregressively. Decode image tokens to features for actor/critic.
- [ ] **Task 4.3** — Use λ-returns (λ=0.95, γ=0.985). Train with stop-grad on returns.

### Phase 5: Trainer
- [ ] **Task 5.1** — Two-stage training within each env-step block:
  1. (Pre-warmup) gather 800 random env steps
  2. Train tokenizer on collected images (warmup)
  3. Main loop: env step → buffer → train tokenizer (sparse) → train world model → imagine → train AC

### Phase 6: Evaluation
- [ ] **Task 6.1** — Atari100k = 100k env interactions per game; 5 games chosen for variety: Breakout, Pong, Freeway, Crazy Climber, Kung-Fu Master.
- [ ] **Task 6.2** — Report human-normalized score per game; aggregate via geometric mean.
- [ ] **Task 6.3** — `compare_dreamer.py`: if C1 has been run, plot side-by-side learning curves on a shared game (Crafter not Atari, so this is loose — instead compare paper numbers).

### Phase 7: Notebooks
- [ ] **Task 7.1** — Visualizations:
  - Tokenizer reconstructions over training
  - Transformer perplexity (image token, action, reward) over training
  - Imagined rollouts: render 30-step imagined frames vs ground-truth rollout under same actions
  - Human-normalized score per game (bar chart with paper bars overlay)

## Acceptance Criteria
- [ ] Tokenizer trained, reconstruction MSE plateaus
- [ ] World transformer trained, image-token perplexity < 5
- [ ] Atari100k evaluated on 5 games
- [ ] Human-normalized score ≥ 0.4 on at least 3/5 games
- [ ] Imagined-vs-real rollout visualization rendered
- [ ] Checkpoint on HF Hub
- [ ] Comparison table vs IRIS/STORM paper

## Compute Budget
- Dev: 7 days CPU
- Training per game (100k env + heavy gradient): ~5hr P100 = ~25hr total for 5 games
- Eval: ~2hr

## Common Pitfalls
1. **VQ-VAE codebook collapse** — only a few codes are used. Mitigate: dead-code reset (replace unused codes with random encoder outputs every 100 steps).
2. **Token vocab confusion** — image vs action vs reward token IDs overlap silently if not carefully offset. Make `token_codec.py` the single source of truth.
3. **Imagination autoregression speed** — generating 15 steps × 19 tokens = 285 tokens per imagined rollout is slow. Use KV cache.
4. **Context window** — 380 tokens may not cover enough history for slow games. Increase to 760 if memory allows.
5. **Atari100k regime is hard** — random baselines are very low; modest non-trivial scores are still impressive on this benchmark.

## References
- IRIS paper: https://arxiv.org/abs/2209.00588
- STORM paper: https://arxiv.org/abs/2310.09615
- TWM paper: https://arxiv.org/abs/2202.09481
- VQ-VAE: https://arxiv.org/abs/1711.00937
- Atari100k benchmark: https://arxiv.org/abs/1907.02057
