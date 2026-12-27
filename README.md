<img src="docs/media/header.webp" width="100%" alt="RL for language models. Twelve small studies that fit on one 8 GB graphics card.">

Twelve small studies on training language models with rewards: the model tries, a rule checks the result, and better attempts become more likely. Topics range from maths to robot actions.

## How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="Ask: The model gets a problem. Answer: It writes several attempts. Score: A rule checks each attempt. Improve: Better attempts become more likely.">

## The projects

| Track | Projects |
|---|---|
| Reasoning and alignment | [R1-Zero Mini](projects/a1_r1_zero_mini/) · [Reward every step](projects/a2_prm_tree_search/) · [Learning from written rules](projects/a3_rlaif_constitutional/) |
| Robot policies | [Small vision-language-action model](projects/b1_openvla_mini/) · [Diffusion policy](projects/b2_diffusion_policy/) · [Flow matching](projects/b3_flow_matching_utility/) |
| World models | [DreamerV3 core](projects/c1_dreamerv3_rssm/) · [Transformer world model](projects/c2_transformer_world_model/) · [Planning with MuZero](projects/c3_muzero_mcts_demo/) |
| Agents | [Coding agent](projects/d1_code_agent_grpo/) · [Web agent, toy world](projects/d2_web_agent_toy/) · [Reason, act, reflect](projects/d3_react_reflect/) |

**Start with [R1-Zero Mini](projects/a1_r1_zero_mini/).** It trains a 1.5-billion-parameter maths model with rewards that a simple rule can check, following the idea behind DeepSeek R1-Zero.

These are study builds. Some are full training pipelines, others are short demos.

## Run one

```bash
git clone https://github.com/Sushruths04/llm-rl-research.git
cd llm-rl-research
pip install -r requirements.txt
python projects/a1_r1_zero_mini/scripts/train.py --config configs/smoke.yaml
```

The shared training code is in [`shared/`](shared).

<sub><a href="docs/README_previous.md">Earlier version of this page</a></sub>
