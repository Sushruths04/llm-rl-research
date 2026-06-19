# Master Plan — Senior-Level RL/AI Portfolio

## Where Everything Lives

- **Existing baseline work (DO NOT TOUCH):** `/home/laptop/AUtonomous/rl-portfolio/` (the 8 finished baseline projects) and `/home/laptop/AUtonomous/RL_Vault/` (notes vault)
- **All new advanced work:** `/home/laptop/AUtonomous/rl-advanced/`
- **Plans for executor agents (this folder):** `/home/laptop/AUtonomous/rl-advanced/PLANS/`

## How to Use These Plans With a Local Executor Agent

Each plan file in this folder is **self-contained and paste-ready** for a cheaper executor model (Sonnet/Haiku). To execute a project, paste the entire content of that plan file as the first prompt to the executor and tell it: *"Execute this plan end-to-end. Mark each task complete as you go. Do not skip the acceptance criteria."*

Plans are written so the executor never needs to look outside its own file — file paths, commands, configs, and acceptance criteria are all inline.

## Plan Index

| File | Project | Track | Status | Required Before |
|---|---|---|---|---|
| `01_TRACK_0_SHARED_INFRA.md` | Shared infra | Foundation | TODO | ALL flagships |
| `A1_r1_zero_mini.md` | R1-Zero-Mini (GRPO on math) | A: LLM/Reasoning | TODO | Track 0 |
| `A2_prm_tree_search.md` | Process Reward Model + search | A: LLM/Reasoning | TODO | A1 (reuse Qwen Math) |
| `A3_rlaif_constitutional.md` | RLAIF self-critique agent | A: LLM/Reasoning | TODO | A1 |
| `B1_openvla_mini.md` | OpenVLA-Mini on LIBERO | B: Robotics/VLA | TODO | Track 0 |
| `B2_diffusion_policy.md` | Diffusion Policy on Robomimic | B: Robotics/VLA | TODO | Track 0 |
| `B3_flow_matching_utility.md` | Flow matching utilities | B: Robotics/VLA | TODO | B1 + B2 |
| `C1_dreamerv3_rssm.md` | DreamerV3 RSSM fragment | C: RL Research | TODO | Track 0 |
| `C2_transformer_world_model.md` | IRIS/STORM on Atari100k | C: RL Research | TODO | Track 0 |
| `C3_muzero_mcts_demo.md` | MCTS planning demo | C: RL Research | TODO | Track 0 |
| `D1_code_agent_grpo.md` | Code agent with test-pass reward | D: Agents | TODO | Track 0 (reuse GRPO from A1) |
| `D2_web_agent_toy.md` | PPO on mock web pages | D: Agents | TODO | Track 0 |
| `D3_react_reflect.md` | ReAct + retrieval agent | D: Agents | TODO | Track 0 |

## Track Summaries

### Track A — LLM / Reasoning RL Engineer
**Target jobs:** DeepSeek, Anthropic post-training/alignment, OpenAI, xAI, Mistral.
**Hot 2026 themes:** verifiable rewards, GRPO, process reward models, RLAIF, reasoning models.
**Flagship:** A1 (R1-Zero-Mini).
**Required compute:** Colab T4 ~30hr per flagship.

### Track B — Robotics / Vision-Language-Action Engineer
**Target jobs:** Physical Intelligence (pi-0), Figure, 1X, Skild AI, Covariant, Tesla Optimus.
**Hot 2026 themes:** VLAs (OpenVLA, RT-2), diffusion policies, flow matching, LIBERO/Meta-World benchmarks.
**Flagship:** B1 (OpenVLA-Mini).
**Required compute:** Kaggle P100 ~30hr per flagship.

### Track C — RL Research Engineer
**Target jobs:** DeepMind, FAIR, generalist research labs.
**Hot 2026 themes:** transformer world models (IRIS, STORM), DreamerV3, MuZero/EfficientZero.
**Flagship:** C1 (DreamerV3-Full on Crafter).
**Required compute:** Kaggle P100 ~25hr per flagship.

### Track D — AI Agent / Agentic Systems Engineer
**Target jobs:** Adept, Sierra, Cognition (Devin), Anthropic agent team, agent startups.
**Hot 2026 themes:** tool-use agents, verifiable rewards on code, browser/OS agents, SWE-bench/WebArena.
**Flagship:** D1 (Code Agent with GRPO).
**Required compute:** Kaggle T4 ~25hr per flagship.

## Decision Matrix

| Factor | A | B | C | D |
|---|---|---|---|---|
| 2026 job market heat | 🔥🔥🔥 | 🔥🔥🔥 | 🔥🔥 | 🔥🔥🔥 |
| Demo wow-factor (interview) | high (chat) | very high (robot video) | medium (plots) | high (live agent) |
| Hardest to fake | yes | yes | yes | yes |
| Builds on existing rl-portfolio | P6, P7 | P8 | P0, P2 | P6 |
| Compute friendliness on free tier | medium | medium | medium | medium |
| Cross-track value of flagship | very high (A1 stack reused in A2, A3, D1) | medium | low | medium |

## Recommended Sequencing

If you want maximum portfolio breadth with minimum redundancy:

1. **Week 1:** Execute `01_TRACK_0_SHARED_INFRA.md`. Everything below depends on it.
2. **Weeks 2–3:** Execute `A1_r1_zero_mini.md`. Highest cross-track value — gives you the LLM+RL+vLLM stack used by A2, A3, D1.
3. **Weeks 4–7:** Pick **one** of: `B1_openvla_mini.md` (if you lean robotics) or `C1_dreamerv3_rssm.md` (if you lean research). Both are 3–4 week flagships.
4. **Weeks 8–9:** Execute `D1_code_agent_grpo.md`. Low marginal effort (reuses A1's GRPO/vLLM/eval stack) and adds an agent flagship to your portfolio.

After this sequence you have: 1 LLM/reasoning flagship + 1 robotics-or-research flagship + 1 agent flagship. That's three transformer-heavy, benchmark-evaluated, demo-able projects covering 3 of the 4 tracks. Strong portfolio.

## What NOT to do (scope guard, applies to all plans)

- ❌ Do not touch `/home/laptop/AUtonomous/rl-portfolio/` — that work is done.
- ❌ Do not try to beat published SOTA. Reproduce within reasonable error bars.
- ❌ Do not train models >2B params with full fine-tuning. Use QLoRA on larger ones.
- ❌ Do not add features beyond what the per-project plan specifies.
- ❌ Do not skip the acceptance criteria. Every flagship must produce: HF-Hub checkpoint + eval JSON + analysis notebook + demo video + 1-page write-up.

## Acceptance Criteria — Portfolio-Level

The portfolio is "done" when:
- [ ] Track 0 shared infra is complete and reused by ≥3 flagships
- [ ] At least 3 flagship projects are fully complete (HF Hub + eval + notebook + demo + write-up)
- [ ] Each completed flagship has a public GitHub link, a Loom video, and a blog post
- [ ] The top-level `/home/laptop/AUtonomous/rl-advanced/README.md` summarizes the portfolio for interview viewing
