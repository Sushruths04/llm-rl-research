# Project B1 — OpenVLA-Mini: Vision-Language-Action Model on LIBERO (FLAGSHIP — Track B)

## Goal

Build a Vision-Language-Action (VLA) model from scratch: frozen DINOv2 vision encoder + frozen Qwen2.5-0.5B language embeddings + trainable 30M-param cross-attention transformer + action head. Train on LIBERO-Spatial via behavior cloning (Stage 1), then RL-fine-tune with PPO in simulation (Stage 2). Report success rate on the official LIBERO benchmark.

**Success number:** LIBERO-Spatial success rate ≥ 40% (OpenVLA-7B paper hits ~84%; our ~30M-param model targets a fraction proportional to scale).

## Why This Project Exists

VLAs are *the* defining architecture of 2024–2026 robotics (RT-2, OpenVLA, Pi-0, Magma). LIBERO is the standard manipulation benchmark. Almost no public portfolio outside of big labs has a working VLA + LIBERO eval. This project is the highest-signal robotics flagship you can build on a free GPU.

## Prerequisites

- Track 0 complete
- LIBERO installed (`pip install libero-rl`) — note: requires `mujoco==3.1.0`, `robosuite==1.4.1`
- ~30GB free for LIBERO data
- Kaggle account (need 30hr P100 sessions — Colab T4 also OK but slower)
- HF account
- Familiarity with: behavior cloning, PPO (use rl-portfolio impl as reference)

## Architecture

```
INPUT:
  - RGB image 224×224×3
  - Robot state (joint positions + gripper, 7 dim)
  - Language instruction (string, ≤32 tokens)

VISION:
  DINOv2-base (frozen, 86M params)
  → 256 patch tokens × 768 dim

LANGUAGE:
  Qwen2.5-0.5B (frozen — only token embeddings used)
  → ≤32 text tokens × 896 dim → linear project to 768

FUSION:
  Vision tokens [256] ⊕ Text tokens [≤32] ⊕ State token [1, MLP-projected]
  → cross-attention transformer (3 layers, 8 heads, dim 768, ~30M params, TRAINABLE)

ACTION HEAD:
  - Discrete action chunking: predict 8-step action sequence
  - Each action: 7-DoF delta pose (xyz, rpy, gripper)
  - Quantize each dim to 256 bins → 8 × 7 = 56 classification heads
  - (Alternative: regression head — implement both, ablate)
```

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/b1-openvla-mini/
├── README.md
├── configs/
│   ├── smoke.yaml
│   ├── bc_base.yaml              # Stage 1
│   ├── ppo_finetune.yaml         # Stage 2
│   └── ablations/
│       ├── no_language.yaml      # Text dropped, vision-only
│       ├── action_regression.yaml# MSE regression head instead of discrete
│       ├── no_action_chunking.yaml# predict 1 step instead of 8
│       └── frozen_vision_lora.yaml# LoRA on DINOv2 instead of full freeze
├── src/
│   ├── __init__.py
│   ├── vla_model.py              # The model class
│   ├── vision_encoder.py         # DINOv2 wrapper
│   ├── text_encoder.py           # Qwen embedding wrapper
│   ├── action_head.py            # Discrete + regression variants
│   ├── data_libero.py            # HDF5 loader for LIBERO demos
│   ├── bc_trainer.py             # Stage 1 trainer (subclass BaseTrainer)
│   ├── ppo_finetune.py           # Stage 2 trainer
│   ├── env_wrapper.py            # LIBERO Gym wrapper, batched
│   └── action_decoder.py         # Bin index → continuous action
├── eval/
│   ├── libero_spatial.py
│   ├── libero_object.py          # (Optional second suite)
│   └── run_all.py
├── notebooks/
│   ├── kaggle_train_bc.ipynb
│   ├── kaggle_train_ppo.ipynb
│   ├── analysis.ipynb            # success-rate-by-task, action histograms
│   └── demo.ipynb                # render policy on 3 tasks
├── results/.gitkeep
├── assets/                       # rendered demo MP4s, architecture diagram
└── scripts/{train_bc, train_ppo, eval, record_demo, push_ckpt}
```

## Tasks

### Phase 1: LIBERO Setup

- [ ] **Task 1.1** — Install LIBERO: `pip install libero-rl mujoco==3.1.0`. Test: `python -c "from libero.libero import benchmark; print(benchmark.get_benchmark_dict())"`.
- [ ] **Task 1.2** — Download LIBERO-Spatial demonstrations to `data/libero/spatial/`. ~10 task suites × ~50 demos each. HuggingFace: `openvla/modified_libero_rlds` (use the `libero_spatial_no_noops` split). ~3GB.
- [ ] **Task 1.3** — `src/data_libero.py`: load demos from HDF5, return `{rgb: (T,224,224,3), state: (T,7), action: (T,7), instruction: str}` per episode.

### Phase 2: Model Components

- [ ] **Task 2.1** — `src/vision_encoder.py`: wraps `facebook/dinov2-base`. Method `encode(rgb_batch) -> (B, 256, 768)`. Freeze all params.
- [ ] **Task 2.2** — `src/text_encoder.py`: wraps Qwen2.5-0.5B. Only uses embedding lookup + a linear projection to 768. Freeze.
- [ ] **Task 2.3** — `src/vla_model.py`: assembles vision + text + state → cross-attention transformer (3 layers, 8 heads, dim 768). Outputs hidden state for action head.
- [ ] **Task 2.4** — `src/action_head.py`: two variants:
  - `DiscreteActionHead`: predicts 56 categorical (8 steps × 7 dims, 256 bins each)
  - `RegressionActionHead`: predicts 56 floats with MSE loss

### Phase 3: Stage 1 — Behavior Cloning

- [ ] **Task 3.1** — `src/bc_trainer.py`: subclass `BaseTrainer`. Loss = cross-entropy on action bins (or MSE for regression head).
- [ ] **Task 3.2** — `configs/bc_base.yaml`:
  ```yaml
  model:
    vision: dinov2-base
    text: Qwen2.5-0.5B
    fusion_layers: 3
    fusion_dim: 768
    action_head: discrete
    action_bins: 256
    action_chunk: 8
  data:
    suite: libero_spatial
    rgb_size: 224
  training:
    epochs: 30
    batch_size: 64
    lr: 3e-4
    weight_decay: 1e-4
    grad_accum: 1
    eval_every: 1  # epochs
  logging: {project: b1-openvla-mini-bc, wandb: true}
  ```
- [ ] **Task 3.3** — Train. ~12hr on P100. Save best checkpoint by held-out BC accuracy.

### Phase 4: Sim Env Wrapper (`src/env_wrapper.py`)

- [ ] **Task 4.1** — LIBERO Gym wrapper: returns `obs={rgb, state, instruction}`, action is 7-DoF, reward = -dist-to-goal + 1 on success.
- [ ] **Task 4.2** — Vectorized version using `gym.vector.AsyncVectorEnv` with 8 workers (P100 can handle).

### Phase 5: Stage 2 — PPO Fine-Tune

- [ ] **Task 5.1** — `src/ppo_finetune.py`: subclass `BaseTrainer`. Initialize policy from Stage 1 checkpoint. Add value head. Reuse PPO logic from `/home/laptop/AUtonomous/rl-portfolio/06-llm-agent-textworld/` (LLM-PPO patterns) and `/home/laptop/AUtonomous/rl-portfolio/01-offline-to-online/`.
- [ ] **Task 5.2** — `configs/ppo_finetune.yaml`: 500k env steps, n_envs=8, rollout 256 steps, mini-batch 64, 4 epochs per rollout, clip 0.2, GAE λ=0.95, entropy 0.001.
- [ ] **Task 5.3** — Action sampling: at training time, sample from discrete action head; at eval, take argmax.
- [ ] **Task 5.4** — Log: episode return, success rate (rolling 100 episodes), KL from BC policy.

### Phase 6: Evaluation (`eval/libero_spatial.py`)

- [ ] **Task 6.1** — For each of 10 LIBERO-Spatial tasks: run 20 evaluation episodes, deterministic policy, record success/fail.
- [ ] **Task 6.2** — Report per-task success rate + overall mean. Save to `results/b1-openvla-mini/eval.json`.
- [ ] **Task 6.3** — Compare two checkpoints: BC-only vs BC+PPO.

### Phase 7: Notebooks + Demo

- [ ] **Task 7.1** — `analysis.ipynb`:
  - Training curves (BC + PPO)
  - Success rate by task (bar chart)
  - Action distribution per dim (histogram) — sanity check for mode collapse
  - 3 case studies: successful rollout, failed rollout, edge case
- [ ] **Task 7.2** — `demo.ipynb` + `scripts/record_demo.py`: render 3 rollouts as MP4 with overlay (instruction text, current step). Save to `assets/demo_<task>.mp4`.
- [ ] **Task 7.3** — Compose `assets/architecture.png` (use draw.io or matplotlib).

### Phase 8: Write-Up + Push

- [ ] **Task 8.1** — Push checkpoint to HF Hub as `<user>/openvla-mini-libero-spatial`.
- [ ] **Task 8.2** — README: results table (per-task success rates), architecture diagram, demo links, eval methodology.
- [ ] **Task 8.3** — Blog post: "Training a VLA on a free GPU — what works at 30M params".

## Acceptance Criteria

- [ ] BC stage trained, held-out accuracy ≥ 65%
- [ ] PPO stage trained, success rate on training tasks ≥ 60%
- [ ] LIBERO-Spatial eval: ≥ 40% overall success rate (10 tasks × 20 episodes each)
- [ ] At least 2 ablations completed (no_language, action_regression)
- [ ] Checkpoint on HF Hub
- [ ] 3 demo videos rendered
- [ ] Architecture diagram in README
- [ ] Blog post drafted

## Compute Budget

| Phase | Hardware | Time |
|---|---|---|
| Dev + smoke | CPU laptop | 1 week |
| BC training | Kaggle P100 | ~12hr |
| PPO fine-tune | Kaggle P100 | ~15hr (split across 2 sessions) |
| Eval | Kaggle P100 | ~3hr (200 rollouts) |

## Common Pitfalls

1. **LIBERO install hell** — MuJoCo + robosuite + LIBERO are version-fragile. Use Docker if possible, or pin: `mujoco==3.1.0`, `robosuite==1.4.1`, `libero-rl==0.1.0`.
2. **GPU OOM on Kaggle** — DINOv2-base + 30M trainable + batch 64 = ~10GB. P100 has 16GB. If OOM: drop batch to 32 + grad-accum 2.
3. **Action chunking and execution** — predicted 8-step chunk; when executing in env, *only execute the first action* then re-predict (receding-horizon control). Don't blindly play out all 8.
4. **Discrete action quantization** — 256 bins per dim per axis. Make sure bin centers match LIBERO action ranges. Use `np.linspace(action_low, action_high, 256)`.
5. **DINOv2 patch token order** — register tokens vs no register tokens variants exist. Use `facebook/dinov2-base` (no registers) for compatibility.
6. **HDF5 + multiprocessing** — LIBERO data in HDF5 doesn't play nice with `num_workers>0`. Either use `num_workers=0` or pre-extract to numpy.
7. **Sim rendering speed** — LIBERO uses GPU rendering with offscreen contexts. On Kaggle, set `MUJOCO_GL=egl`. Each env step ~10ms.

## References

- OpenVLA paper: https://arxiv.org/abs/2406.09246
- OpenVLA codebase: https://github.com/openvla/openvla
- LIBERO benchmark: https://libero-project.github.io/
- DINOv2: https://arxiv.org/abs/2304.07193
- Action chunking transformer (ACT): https://arxiv.org/abs/2304.13705
- Existing PPO ref: `/home/laptop/AUtonomous/rl-portfolio/06-llm-agent-textworld/`
