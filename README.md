# RL Advanced Portfolio

Advanced Reinforcement Learning and Agentic AI portfolio — 13 projects across 4 tracks.

## Portfolio Overview

This repository contains implementations of frontier RL and agentic AI systems, from GRPO-based reasoning models to Vision-Language-Action architectures for robotics. Each project is designed to be reproducible on free-tier compute (Colab T4 / Kaggle P100) and produces public artifacts: HuggingFace checkpoints, evaluation JSON, analysis notebooks, and demo videos.

## Shared Infrastructure

All projects use a common infrastructure layer (`shared/`) providing:
- **DualLogger**: wandb + TensorBoard unified logging
- **BaseTrainer**: Accelerate-based distributed training wrapper
- **Config loader**: YAML configs with dotted access and CLI overrides
- **Checkpoint manager**: HF Hub push/pull utilities
- **Eval harness**: Registry-pattern evaluation with standardized JSON output
- **Reproducibility**: Deterministic seeding across all RNG sources
- **Cloud runners**: Bootstrap scripts for Colab and Kaggle

## Projects

| Project | Track | Status | Description |
|---------|-------|--------|-------------|
| [Track 0](./shared/) | Foundation | 🔄 In Progress | Shared infrastructure layer |
| [A1: R1-Zero-Mini](./projects/a1-r1-zero-mini/) | LLM/Reasoning | ✅ Evaluated | GRPO reasoning on GSM8K+MATH |
| [A2: PRM Tree Search](./projects/a2-prm-tree-search/) | LLM/Reasoning | ✅ Trained | Process reward model + beam search |
| [A3: RLAIF Constitutional](./projects/a3-rlaif-constitutional/) | LLM/Reasoning | ✅ Trained | Constitutional AI self-critique agent |
| [B1: OpenVLA-Mini](./projects/b1-openvla-mini/) | Robotics/VLA | ⏳ Planned | VLA on LIBERO with BC + PPO |
| [B2: Diffusion Policy](./projects/b2-diffusion-policy/) | Robotics/VLA | ✅ Trained | Diffusion policy on Robomimic |
| [B3: Flow Matching Utility](./projects/b3-flow-matching-utility/) | Robotics/VLA | 📝 Sketch | Conditional flow matching utilities |
| [C1: DreamerV3 RSSM](./projects/c1-dreamerv3-rssm/) | RL Research | 📝 Sketch | RSSM + symlog (DreamerV3 fragment) |
| [C2: Transformer World Model](./projects/c2-transformer-world-model/) | RL Research | ✅ Trained | IRIS/STORM on Atari100k |
| [C3: MuZero MCTS Demo](./projects/c3-muzero-mcts-demo/) | RL Research | 📝 Sketch | MCTS planning demo (no learned networks) |
| [D1: Code Agent GRPO](./projects/d1-code-agent-grpo/) | Agents | ✅ Trained | Code agent with test-pass reward |
| [D2: Web Agent Toy](./projects/d2-web-agent-toy/) | Agents | 📝 Sketch | PPO on hand-coded mock web pages |
| [D3: ReAct Reflect](./projects/d3-react-reflect/) | Agents | ✅ Trained | ReAct + retrieval + self-reflection |

## Architecture

```
rl-advanced/
├── shared/                    ← Shared infrastructure (all projects import from here)
│   ├── trainer.py             ← Accelerate-based training loop
│   ├── logging_wb.py          ← DualLogger (wandb + TensorBoard)
│   ├── config.py              ← YAML config loader with dotted access
│   ├── checkpoint_manager.py  ← HF Hub push/pull
│   ├── eval_harness.py        ← Registry-pattern evaluation
│   ├── colab_runner.py        ← Colab bootstrap
│   ├── kaggle_runner.py       ← Kaggle bootstrap
│   ├── distributed.py         ← Accelerate config helpers
│   └── seed.py                ← Reproducibility utilities
├── projects/                  ← Flagship projects
│   ├── a1-r1-zero-mini/
│   ├── a2-prm-tree-search/
│   ├── ...
├── infra/                     ← Deployment infrastructure
│   ├── docker/Dockerfile
│   ├── colab/bootstrap.ipynb
│   ├── kaggle/bootstrap.ipynb
│   └── ci/smoke.yml
└── tests/                     ← Shared module tests
```

## How to Reproduce

### Prerequisites
- Python 3.11+
- pip
- (Optional) HuggingFace account for checkpoint sharing
- (Optional) Weights & Biases account for experiment tracking

### Setup
```bash
cd /home/laptop/AUtonomous/rl-advanced
pip install -e .
```

### Run a Project
```bash
# Smoke test (CPU, <5 min)
python projects/a1-r1-zero-mini/scripts/train.py --config configs/smoke.yaml

# Full training (GPU)
python projects/a1-r1-zero-mini/scripts/train.py --config configs/base.yaml
```

### Evaluate
```bash
python -m shared.eval_harness --project a1-r1-zero-mini \
    --benchmark gsm8k --checkpoint checkpoints/final \
    --output results/a1-r1-zero-mini/gsm8k.json
```

## Tech Stack

- **Deep Learning**: PyTorch 2.5.1, CUDA 12.1
- **Training**: HuggingFace Accelerate, DeepSpeed (ZeRO), FlashAttention
- **LLM**: Transformers 4.47.1, PEFT (LoRA/QLoRA), TRL, vLLM 0.6.5
- **Quantization**: bitsandbytes (4-bit NF4)
- **Tracking**: Weights & Biases, TensorBoard
- **Robotics**: Gymnasium, LIBERO, Robomimic, MuJoCo, Meta-World
- **Evaluation**: Custom eval harness with standardized JSON output

## Research Documentation

All projects are documented in the companion Obsidian vault at:
`/home/laptop/AUtonomous/RL_Research_Vault/`

The vault contains:
- Architecture deep-dives with diagrams
- Mathematical explanations of all algorithms
- Experiment tracking and results
- Debugging war stories
- Interview preparation materials
- Paper summaries
- Dataset documentation
