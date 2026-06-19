# Project C3 — MuZero from Scratch on Connect-4 (Track C, capstone)

## Goal

Implement MuZero from scratch — MCTS planning combined with learned representation, dynamics, and prediction networks. Train via self-play on Connect-4 (small enough to fit free-tier compute). Evaluate by self-play Elo and head-to-head vs a minimax-with-heuristics baseline.

**Success number:** MuZero defeats the minimax-depth-4 baseline in ≥70% of 100 head-to-head games after training.

## Why This Project Exists

MuZero is notoriously hard to implement correctly. A working implementation = strong signal of engineering patience, deep MCTS+RL understanding, and ability to debug subtle bugs. Connect-4 keeps the env small enough that the algorithm — not compute — is the bottleneck.

## Prerequisites

- Track 0 complete
- Comfortable with PyTorch + MCTS basics
- Connect-4 env: implement from scratch (~100 lines) or use `pettingzoo.classic.connect_four_v3`
- Kaggle P100 (or extended CPU)

## Architecture

```
THREE NETWORKS:

1. Representation h(o) -> s_0     (encodes raw obs into latent state)
2. Dynamics g(s_k, a_k) -> (r_{k+1}, s_{k+1})   (predicts next latent state + reward)
3. Prediction f(s_k) -> (π_k, v_k)              (policy + value from latent state)

All small (Connect-4 is 6×7 = 42 cells):
  - h: CNN on 3×6×7 (player tokens + empty) → flatten → MLP 256 → s_0 (128 dim)
  - g: MLP (128 + 7-onehot action) → 128 (next s) + scalar reward
  - f: MLP 128 → (7-way softmax policy) + scalar value

MCTS:
  - At each move: run N=50 simulations
  - Each sim: descend tree using PUCT, expand at leaf using f(s), backup value
  - Action chosen by visit count distribution (with temperature)

REPLAY + TRAINING:
  - Self-play games stored in replay buffer
  - Each step in replay = (obs, π_target, z_value_target, action_played, reward)
  - π_target = MCTS visit distribution at that step
  - z_value_target = bootstrapped n-step return + MCTS root value mixin
  - Loss = CE(f.policy, π_target) + MSE(f.value, z_value_target) + MSE(g.reward, actual_reward)
```

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/c3-muzero/
├── README.md
├── configs/
│   ├── smoke.yaml
│   ├── base.yaml
│   └── ablations/
│       ├── no_reanalyze.yaml
│       ├── n_sims_25.yaml
│       └── n_sims_100.yaml
├── src/
│   ├── connect4.py              # Env from scratch (or PettingZoo wrapper)
│   ├── networks.py              # h, g, f
│   ├── mcts.py                  # MCTS w/ PUCT
│   ├── replay_buffer.py
│   ├── selfplay.py              # Self-play workers
│   ├── reanalyze.py             # Re-MCTS old games
│   ├── trainer.py
│   └── elo.py                   # Elo computation
├── eval/
│   ├── vs_minimax.py            # head-to-head vs minimax baseline
│   ├── vs_random.py
│   └── selfplay_elo.py
├── notebooks/{train, analysis, demo}.ipynb
├── results/.gitkeep
└── scripts/{train, eval, push, play_human}
```

## Tasks

### Phase 1: Connect-4 Env (`src/connect4.py`)
- [ ] **Task 1.1** — 6×7 board, two players, drop tokens. Implement: `reset()`, `step(action) -> (obs, reward, terminated, truncated, info)`, `legal_actions()`, `render(mode)`.
- [ ] **Task 1.2** — Reward: +1 win, -1 loss, 0 draw, 0 during play.

### Phase 2: Networks (`src/networks.py`)
- [ ] **Task 2.1** — Representation (h): Conv(3→64, 3×3) + Conv(64→128, 3×3) + flatten + Linear → 128.
- [ ] **Task 2.2** — Dynamics (g): MLP (128 + 7) → 128 + reward (scalar).
- [ ] **Task 2.3** — Prediction (f): MLP 128 → policy (7-logits) + value (scalar in tanh).

### Phase 3: MCTS (`src/mcts.py`)
- [ ] **Task 3.1** — Node class: holds prior, visit_count, value_sum, children dict.
- [ ] **Task 3.2** — PUCT formula: `Q + C * P * sqrt(N_parent) / (1 + N_child)`, C from MuZero paper.
- [ ] **Task 3.3** — Simulation: descend → expand leaf via f(s_leaf) → backup value with reward bootstrap.
- [ ] **Task 3.4** — Add Dirichlet noise to root prior during self-play (α=0.3, ε=0.25 standard).
- [ ] **Task 3.5** — Action selection from root visit counts: temperature 1.0 first 30 moves, temperature 0 (argmax) after.

### Phase 4: Self-Play (`src/selfplay.py`)
- [ ] **Task 4.1** — Worker function: plays a game, returns trajectory of (obs, MCTS_policy, action, reward).
- [ ] **Task 4.2** — Use `torch.multiprocessing` for parallel self-play games. Workers pull current net weights from shared memory.
- [ ] **Task 4.3** — Compute value target: n-step return with bootstrap from MCTS root value (n=10).

### Phase 5: Reanalyze (`src/reanalyze.py`)
- [ ] **Task 5.1** — For each replay sample, re-run MCTS with current network to get fresh policy target. This is what makes MuZero sample-efficient.
- [ ] **Task 5.2** — Reanalyze fraction: 80% of samples are reanalyzed.

### Phase 6: Trainer (`src/trainer.py`)
- [ ] **Task 6.1** — Main loop: spawn self-play workers, collect games, train every K steps.
- [ ] **Task 6.2** — Loss = CE(policy, π_target) + MSE(value, z) + MSE(reward, r).
- [ ] **Task 6.3** — Log: loss components, mean game length, self-play Elo (vs frozen checkpoint).

### Phase 7: Evaluation
- [ ] **Task 7.1** — `vs_random.py`: 100 games (50 as P1, 50 as P2). Should be ≥95% win rate.
- [ ] **Task 7.2** — `vs_minimax.py`: minimax with depth 4, simple heuristic (count 3-in-a-rows). Win rate ≥70%.
- [ ] **Task 7.3** — `selfplay_elo.py`: snapshot checkpoints every 1000 train steps, round-robin tournament, compute Elo curve.

### Phase 8: Notebooks
- [ ] **Task 8.1** — Visualizations:
  - Elo curve over training
  - MCTS visit distribution heatmap (which moves does it consider)
  - Loss breakdown over training
  - Head-to-head vs minimax win rate over training
- [ ] **Task 8.2** — `scripts/play_human.py`: terminal interface for human vs MuZero.

## Acceptance Criteria
- [ ] All 3 networks implemented and tested in isolation
- [ ] MCTS correctness: visits sum to N_simulations, PUCT formula correct
- [ ] Self-play generates games with reasonable length (avg 15–30 moves)
- [ ] vs Random ≥ 95%
- [ ] vs Minimax-depth-4 ≥ 70%
- [ ] Elo curve shows monotonic improvement
- [ ] Reanalyze ablation shows it matters (no_reanalyze should be visibly worse)
- [ ] Human-play script works
- [ ] Checkpoint on HF Hub

## Compute Budget
- Dev: 10 days (MuZero is genuinely hard)
- Training: ~25hr CPU or ~12hr Kaggle P100 (most time is in self-play, GPU underutilized)

## Common Pitfalls
1. **Value backup direction** — alternates sign each ply (zero-sum game). Easy to introduce a sign error and have agent train backwards.
2. **Reward not bootstrapped correctly** — for terminal moves, value should be +1/-1, not 0. Check edge case.
3. **Dirichlet noise only at root** — adding it to all nodes destroys planning.
4. **Reanalyze drift** — current network is stronger; fresh MCTS policies replace stale ones. Without reanalyze, sample efficiency collapses.
5. **Self-play deadlock** — single-process self-play is too slow; multi-process can deadlock on shared CUDA tensors. Use CPU for inference inside workers, GPU only for training.

## References
- MuZero paper: https://arxiv.org/abs/1911.08265
- AlphaZero paper (good prereq): https://arxiv.org/abs/1712.01815
- EfficientZero (improvements): https://arxiv.org/abs/2111.00210
- Pseudocode in MuZero appendix is gold — implement it line by line.
