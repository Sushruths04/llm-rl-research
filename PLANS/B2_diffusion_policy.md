# Project B2 — Diffusion Policy on Robomimic (Track B)

## Goal

Implement Diffusion Policy (Chi et al. CoRL 2023) from scratch — 1D temporal UNet that denoises action sequences conditioned on observation history. Train on Robomimic (Lift, Can, Square) and beat behavior cloning baseline. Demonstrate DDIM sampling + classifier-free guidance.

**Success number:** Match or beat the paper's reported numbers within 5 absolute points on Lift (paper ~99%) and Can (paper ~99%); Square (~95%) is harder, aim ≥ 85%.

## Why This Project Exists

Diffusion Policies are the dominant manipulation-from-state architecture of 2024–2026. Pi-0 uses the flow-matching variant. Implementing the foundational version from scratch (no `diffusers` library shortcut) proves you can read a paper and ship it.

## Prerequisites

- Track 0 complete
- Robomimic installed: `pip install robomimic robosuite==1.4.1`
- Robomimic dataset: download Lift, Can, Square (proficient-human demos), ~5GB total
- Kaggle P100

## Architecture

```
INPUT:
  - Obs history: last 2 frames, each = 9 dim state vector (or 3-channel image)
  - Goal: denoise action sequence of length 16, dim 7

DIFFUSION:
  - Noise schedule: DDPM with 100 steps (squared cosine)
  - Sampling: DDIM with 10 steps at inference

UNET (1D, ~30M params):
  - Input: noisy action sequence (B, T=16, 7)
  - Down: 3 residual blocks with FiLM conditioning from obs encoder
  - Mid: 2 blocks
  - Up: 3 residual blocks with skip connections
  - Output: predicted noise (B, T=16, 7)

OBS ENCODER:
  - State: MLP (9 → 128 → 256)
  - Image: ResNet18 (frozen) → linear (512 → 256)
  - Output: condition vector dim 256, fed to UNet via FiLM

INFERENCE:
  1. Sample x_T ~ N(0, I), shape (T=16, 7)
  2. For t in [T...0] (10 steps DDIM): x_{t-1} = denoise(x_t, obs, t)
  3. Execute action[0]; observe new obs; replan
```

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/b2-diffusion-policy/
├── README.md
├── configs/
│   ├── smoke.yaml
│   ├── lift.yaml
│   ├── can.yaml
│   ├── square.yaml
│   └── ablations/
│       ├── num_diffusion_steps_50.yaml
│       ├── ddpm_inference.yaml      # vs DDIM (10 steps)
│       ├── classifier_free_guidance.yaml
│       └── action_chunk_8.yaml
├── src/
│   ├── unet1d.py                  # The denoiser
│   ├── film.py                    # FiLM conditioning
│   ├── obs_encoder.py             # State/Image encoder
│   ├── ddim.py                    # Sampling
│   ├── noise_schedule.py
│   ├── diffusion_policy.py        # The full policy class
│   ├── data_robomimic.py          # HDF5 loader, sliding-window sequences
│   ├── trainer.py
│   └── env_wrapper.py             # Robomimic env wrapper
├── eval/
│   ├── lift_eval.py
│   ├── can_eval.py
│   ├── square_eval.py
│   └── bc_baseline.py             # MLP BC for comparison
├── notebooks/{kaggle_train, analysis, demo}.ipynb
├── results/.gitkeep
└── scripts/{train, eval, record_demo, push}
```

## Tasks

### Phase 1: Data
- [ ] **Task 1.1** — Download Robomimic Lift/Can/Square low-dim datasets via `python -m robomimic.scripts.download_datasets --tasks lift can square --dataset_types ph`
- [ ] **Task 1.2** — `data_robomimic.py`: sliding-window loader, returns `(obs_history[2], action_chunk[16])` pairs.

### Phase 2: UNet Denoiser (`src/unet1d.py`)
- [ ] **Task 2.1** — Implement 1D temporal UNet from scratch (no `diffusers`). 3 down blocks (channels 256, 512, 1024), 2 mid blocks, 3 up blocks. Each block: GroupNorm + Mish + Conv1D + residual.
- [ ] **Task 2.2** — FiLM conditioning: per-block linear projection from condition vector to (scale, shift) modulating GroupNorm output.
- [ ] **Task 2.3** — Timestep embedding: sinusoidal + MLP (standard).

### Phase 3: Noise Schedule + Sampling
- [ ] **Task 3.1** — `noise_schedule.py`: squared-cosine schedule, 100 steps.
- [ ] **Task 3.2** — `ddim.py`: DDIM sampler, 10 steps inference. Optional classifier-free guidance (drop condition with p=0.1 during training, scale at inference).

### Phase 4: Diffusion Policy Wrapper (`src/diffusion_policy.py`)
- [ ] **Task 4.1** — Class with `.predict_action(obs_history) -> action_chunk` (runs DDIM) and `.training_loss(obs_history, action_chunk_gt) -> loss`.
- [ ] **Task 4.2** — Receding horizon execution: in env loop, predict 16, execute 8, replan.

### Phase 5: Training
- [ ] **Task 5.1** — `trainer.py`: BC-style on (obs, action_chunk_gt) pairs. Loss = MSE on predicted noise.
- [ ] **Task 5.2** — Configs per task. ~1000 epochs (Robomimic is small).
- [ ] **Task 5.3** — EMA of model weights (decay 0.999) for evaluation.

### Phase 6: Evaluation
- [ ] **Task 6.1** — For each task: 50 evaluation rollouts, success rate.
- [ ] **Task 6.2** — `bc_baseline.py`: 3-layer MLP behavior cloning baseline trained on same data, evaluated same way. Provides the comparison.

### Phase 7: Notebooks + Demo
- [ ] **Task 7.1** — Analysis: success rate per task, diffusion-step ablation curve (DDIM N=1,5,10,20,50,100), action smoothness (jerk) plot — diffusion is famously smoother than BC.
- [ ] **Task 7.2** — Demo: render 1 successful rollout per task. Render the *denoising process* itself for one trajectory (8 frames showing noisy → clean action chunk).

## Acceptance Criteria
- [ ] Lift ≥ 95%
- [ ] Can ≥ 90%
- [ ] Square ≥ 85%
- [ ] BC baseline run for comparison
- [ ] 2 ablations done
- [ ] Denoising process visualization in notebook
- [ ] Demo videos
- [ ] Checkpoint on HF Hub

## Compute Budget
- Dev: 5 days CPU
- Training per task: ~6hr P100
- Total compute: ~25hr P100 across all tasks + ablations

## Common Pitfalls
1. **EMA matters** — non-EMA models perform 10–20% worse on Robomimic. Always evaluate with EMA weights.
2. **Action normalization** — normalize to [-1, 1] per dim using dataset statistics. Diffusion assumes unit-variance noise.
3. **Receding horizon vs full chunk** — executing full 16 actions blindly degrades performance. Use receding-horizon (predict 16, execute 8).
4. **GroupNorm before FiLM** — order matters. GroupNorm first, then FiLM modulation, then activation.
5. **DDIM != DDPM at low step count** — DDIM diverges from DDPM training distribution. Either train with DDPM noise + sample with DDIM (works empirically) or use DDIM training noise schedule.

## References
- Diffusion Policy paper: https://arxiv.org/abs/2303.04137
- Diffusion Policy code (study, don't copy): https://github.com/real-stanford/diffusion_policy
- DDIM paper: https://arxiv.org/abs/2010.02502
- Robomimic: https://robomimic.github.io/
