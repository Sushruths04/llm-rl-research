# Project D2 — WebArena-Lite: Browser Agent with SFT + PPO (Track D)

## Goal

Train a `Qwen2.5-1.5B-Instruct` agent to navigate a browser and complete tasks on a *subset* of WebArena. Two-stage: SFT on Mind2Web traces (Stage 1), then PPO on WebArena tasks with success reward (Stage 2). Report task success rate.

**Success number:** ≥ 20% success rate on a 30-task subset (full WebArena uses ~800 tasks; even modest scores from a 1.5B model stand out — frontier models hover 30–40%).

## Why This Project Exists

Browser agents are the highest-attention agent benchmark of 2024–2026. Even modest WebArena numbers from a 1.5B model are competitive signal — most published results are from 7B+ models or proprietary frontier LLMs.

## Prerequisites

- Track 0 + A1 complete
- Docker (for WebArena container) + Kaggle T4
- Mind2Web dataset (~5GB)
- WebArena setup (use the `vwa-classifieds`, `vwa-shopping` lite docker images — full WebArena is much heavier)

## Architecture

```
OBSERVATION:
  - Accessibility tree (HTML → ARIA-pruned text representation, ~3k tokens)
  - Current URL
  - Previous action

ACTION SPACE (discrete + text payload):
  - click(element_id)
  - type(element_id, text)
  - scroll(direction)
  - go_back, go_forward
  - done(answer)   # task termination

ROLLOUT:
  Up to 30 steps per episode.
  Each step: model generates next action (text), parsed, executed in browser.
  Reward: 1.0 if task success criteria met, 0 otherwise. Optionally dense reward via "page changed in correct direction".

TRAINING:
  Stage 1 (SFT): supervised on Mind2Web traces. Cross-entropy on action tokens.
  Stage 2 (PPO): online rollouts in WebArena Lite, sparse success reward.
```

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/d2-web-agent/
├── README.md
├── configs/
│   ├── smoke.yaml
│   ├── sft_base.yaml
│   ├── ppo_base.yaml
│   └── ablations/
│       ├── sft_only.yaml         # No RL
│       ├── ppo_no_sft.yaml       # Skip SFT
│       └── pruned_dom.yaml       # Stricter DOM pruning
├── src/
│   ├── browser_env.py            # WebArena gym wrapper
│   ├── obs_processor.py          # DOM → ARIA text
│   ├── action_parser.py          # Text → executable action
│   ├── sft_trainer.py
│   ├── ppo_trainer.py            # Reuse A1 / rl-portfolio LLM-PPO patterns
│   ├── data_mind2web.py
│   └── model_setup.py
├── eval/
│   ├── webarena_lite.py          # 30 tasks across shopping/classifieds
│   └── run_all.py
├── notebooks/{train_sft, train_ppo, analysis}.ipynb
├── infra/
│   └── webarena_compose.yml      # docker-compose for lite WebArena instance
├── results/.gitkeep
└── scripts/{train_sft, train_ppo, eval, record_demo, push}
```

## Tasks

### Phase 1: WebArena Setup
- [ ] **Task 1.1** — Pull WebArena lite docker images (shopping + classifieds). `docker-compose up -d`.
- [ ] **Task 1.2** — `src/browser_env.py`: Playwright-based gym wrapper. `reset(task) -> obs`, `step(action) -> (obs, reward, done, info)`.
- [ ] **Task 1.3** — `src/obs_processor.py`: Playwright accessibility tree → pruned text with element IDs (this is the BrowserGym format).

### Phase 2: Mind2Web Data + SFT
- [ ] **Task 2.1** — `data_mind2web.py`: load Mind2Web from HF (`osunlp/Mind2Web`), filter to short episodes (<15 steps).
- [ ] **Task 2.2** — Convert traces to (obs, action_string) pairs.
- [ ] **Task 2.3** — SFT trainer: standard causal LM loss on action tokens only.

### Phase 3: PPO Stage
- [ ] **Task 3.1** — Initialize from SFT checkpoint. Add value head.
- [ ] **Task 3.2** — Rollout: 8 parallel browser sessions in Docker, 30 max steps each, success reward.
- [ ] **Task 3.3** — PPO update over collected episodes. Standard hyperparams. KL to SFT for stability.

### Phase 4: Evaluation
- [ ] **Task 4.1** — `webarena_lite.py`: 30 hand-picked tasks (10 each from shopping, classifieds, reddit-clone). Strict success-only scoring.
- [ ] **Task 4.2** — Report per-domain success rate.

### Phase 5: Notebooks + Demo
- [ ] **Task 5.1** — Analysis: success rate over training, step-count distribution, common failure modes.
- [ ] **Task 5.2** — Demo: screen-record the agent completing 3 tasks. Use Playwright's video recording.

## Acceptance Criteria
- [ ] WebArena lite docker stack runs locally
- [ ] SFT checkpoint trained, action prediction accuracy ≥ 60% on held-out Mind2Web
- [ ] PPO improves success rate by ≥ 5pt over SFT-only
- [ ] WebArena-lite (30 tasks) success ≥ 20%
- [ ] 2 ablations done
- [ ] Demo video for 3 tasks
- [ ] Blog post

## Compute Budget
- Dev: 7 days (browser env is fiddly)
- SFT: ~10hr T4
- PPO: ~20hr T4 (split sessions; browser rollouts slow)

## Common Pitfalls
1. **Playwright + headless flakiness** — random timeouts, dropped frames. Implement retries with exponential backoff.
2. **Token budget on obs** — full accessibility tree can be 10k+ tokens. Aggressively prune (drop hidden elements, drop non-interactive, collapse repeating list items).
3. **Action parsing failures** — model emits malformed action text. Use a strict regex parser with retry; failed parse = no-op step (not crash).
4. **Sparse reward** — most episodes get 0 reward. Use SFT initialization (critical), increase rollout count, optionally reward shaping for URL-pattern matches.
5. **Docker resource consumption** — 8 parallel browsers eat RAM. Reduce to 4 if Kaggle OOMs.
6. **WebArena task licensing** — some tasks have specific evaluation criteria; verify the lite subset you use.

## References
- WebArena: https://webarena.dev/
- Mind2Web: https://osu-nlp-group.github.io/Mind2Web/
- BrowserGym: https://github.com/ServiceNow/BrowserGym (uses similar action space)
- Visual-WebArena: https://jykoh.com/vwa
