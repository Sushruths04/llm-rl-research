<p align="center"><img src="../docs/banner.svg" alt="LLM + RL Research" width="100%"></p>

<p align="center"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"> <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"> <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"></p>

<p align="center">
<img src="../projects/a1_r1_zero_mini/assets/reward_curve.png" width="80%" alt="Reward during GRPO training" title="Reward during GRPO training">
<br><sub>Reward during GRPO training</sub></p>

## At a glance

```mermaid
flowchart TB
n0["Shared training code"] --> n1["Reasoning: GRPO"]
n0 --> n2["Robot policies: VLA, diffusion"]
n0 --> n3["World models: RSSM, transformer"]
n0 --> n4["Agents: code, web, ReAct"]
classDef s fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#111827
class n0,n1,n2,n3,n4 s
```

Advanced reinforcement learning projects focused on language model training, vision-language-action policies, world models, and RL-trained agents. Built on a shared training infrastructure and runs on consumer hardware (8 GB GPU).

---

## Projects

### Track A — LLM Alignment & Reasoning

| Project | Topic | Status |
|---------|-------|--------|
| [a1 — R1-Zero Mini](../projects/a1_r1_zero_mini/) | GRPO on Qwen2.5-Math-1.5B (GSM8K) | ✅ GPU-trained (200 steps, RTX A2000) |
| [a2 — PRM Tree Search](../projects/a2_prm_tree_search/) | Process reward model + beam search on Math-Shepherd | ✅ Trained |
| [a3 — RLAIF Constitutional](../projects/a3_rlaif_constitutional/) | Constitutional AI with LLM judge | ✅ Trained |

### Track B — Vision-Language-Action

| Project | Topic | Status |
|---------|-------|--------|
| [b1 — OpenVLA Mini](../projects/b1_openvla_mini/) | Small VLA policy (DINOv2 + Qwen, LIBERO) | ✅ Implemented |
| [b2 — Diffusion Policy](../projects/b2_diffusion_policy/) | UNet1D + DDIM for action prediction | ✅ Trained (215 MB checkpoint) |
| [b3 — Flow Matching](../projects/b3_flow_matching_utility/) | Conditional flow matching utility | ✅ Implemented |

### Track C — World Models

| Project | Topic | Status |
|---------|-------|--------|
| [c1 — DreamerV3 RSSM](../projects/c1_dreamerv3_rssm/) | Recurrent state-space model (RSSM + symlog) | ✅ Implemented |
| [c2 — Transformer World Model](../projects/c2_transformer_world_model/) | Causal transformer over obs/act/reward tokens | ✅ Trained |
| [c3 — MuZero MCTS Demo](../projects/c3_muzero_mcts_demo/) | MCTS planning demo | ✅ Implemented |

### Track D — RL Agents

| Project | Topic | Status |
|---------|-------|--------|
| [d1 — Code Agent GRPO](../projects/d1_code_agent_grpo/) | GRPO-trained code agent with subprocess sandbox | ✅ Trained |
| [d2 — Web Agent](../projects/d2_web_agent_toy/) | Lightweight web navigation agent (toy env) | ✅ Implemented |
| [d3 — ReAct + Reflect](../projects/d3_react_reflect/) | ReAct reasoning loop with reflection | ✅ Trained |

---

## Flagship: a1 R1-Zero Mini

Full GRPO training pipeline on Qwen2.5-Math-1.5B (4-bit NF4 + LoRA r=32) verified on RTX A2000 8 GB:

- **Dataset:** GSM8K (7273 train, 200 held-out)
- **Training:** 200 steps, ~42 minutes, ~1.75 GB peak GPU memory
- **Pipeline verified:** model load → generate → reward → loss → backward → checkpoint
- **Format learning:** model learned `\boxed{}` format (3/10 used it post-training vs 0 pre-training)
- **Architecture:** clipped surrogate GRPO loss, group-relative advantages (G=2), adaptive KL controller, vLLM rollout hook

Needs more steps and a larger group size (G≥8) for answer-level accuracy on GSM8K — the pipeline is complete.

---

## Shared Infrastructure

`shared/` provides reusable components used across all projects:

- `trainer.py` — `BaseTrainer` with gradient accumulation, mixed precision, checkpointing
- `checkpoint_manager.py` — versioned checkpoint save/load
- `eval_harness.py` — standard eval loop
- `logging_wb.py` — W&B + console logging
- `distributed.py` — multi-GPU setup via Accelerate
- `colab_runner.py` / `kaggle_runner.py` — cloud notebook launchers

---

## Structure

```
llm-rl-research/
├── projects/
│   ├── a1_r1_zero_mini/
│   │   ├── src/          # grpo_trainer, kl_controller, reward, data, model_setup
│   │   ├── configs/
│   │   ├── scripts/
│   │   └── README.md
│   ├── a2_prm_tree_search/
│   └── ...
├── shared/               # Shared trainer, checkpoint, logging infrastructure
├── infra/
│   ├── docker/           # Dockerfile for reproducible environment
│   └── ci/               # Smoke test config
├── tests/
├── pyproject.toml
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
# or
pip install -e .
```

Train the flagship GRPO project:
```bash
python projects/a1_r1_zero_mini/train.py --config projects/a1_r1_zero_mini/configs/gsm8k_lora.yaml
```

Docker:
```bash
docker build -f infra/docker/Dockerfile -t llm-rl-research .
docker run --gpus all llm-rl-research
```

---

## Hardware

- GPU: NVIDIA RTX A2000 Laptop 8 GB (a1 training verified)
- RAM: 32 GB
- Most Track B/C/D projects run on CPU for prototyping; Track A requires GPU for LLM training
