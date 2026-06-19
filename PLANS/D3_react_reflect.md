# Project D3 — ReAct + Retrieval Agent with Self-Reflection (Track D)

## Goal

Build a multi-hop QA agent using the ReAct loop (Thought → Action → Observation) with retrieval as the primary tool + a self-reflection step. Evaluate on HotpotQA dev set (1k random subset) with strict EM scoring.

**Success number:** HotpotQA EM ≥ 35% with a 1.5B base model (frontier models hit 50–60%; lean small-model baselines hover 25–30%).

## Why This Project Exists

Lower-scope than D1/D2, but a great "agent fundamentals" project that rounds out Track D. Shows you can wire retrieval, tool use, multi-hop reasoning, and self-reflection without LLM-as-judge.

## Prerequisites

- Track 0 complete
- ~10GB disk for Wikipedia dump or BM25 index
- T4 or even strong CPU

## Architecture

```
TOOLS (3):
  - search(query) -> top-3 passages
  - lookup(entity) -> Wikipedia first-paragraph
  - finish(answer) -> terminate

REACT LOOP:
  Thought_t → Action_t → Observation_t (tool output) → ...
  Max 8 iterations.

SELF-REFLECTION (every 3 iterations OR on tool-failure):
  Model emits "Reflection:" block — what's been tried, what's missing, next step.
  Appended to context for next iteration.

NO TRAINING — this is an inference-time agent flagship.
Builds and benchmarks the agent system using a base instruction-tuned model
(Qwen2.5-1.5B-Instruct or Llama-3.2-1B-Instruct).

OPTIONAL Stage 2: small-scale SFT on successful trajectories from initial runs.
```

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/d3-react-reflect/
├── README.md
├── configs/
│   ├── base.yaml
│   ├── no_reflection.yaml
│   ├── no_lookup_tool.yaml
│   └── sft_self_distill.yaml     # optional Stage 2
├── src/
│   ├── react_agent.py            # The ReAct loop
│   ├── tools/
│   │   ├── search.py             # BM25 over Wikipedia
│   │   ├── lookup.py             # Wikipedia API
│   │   └── finish.py
│   ├── reflection.py
│   ├── prompts.py
│   ├── wiki_index.py             # Build BM25 index of Wikipedia abstracts
│   └── trajectory_logger.py      # Save full traces for analysis
├── eval/
│   ├── hotpot_eval.py            # 1k random dev problems
│   └── ablations.py
├── notebooks/{eval, analysis, demo}.ipynb
├── data/
│   └── wiki_abstracts/           # cached
├── results/.gitkeep
└── scripts/{eval, build_index, record_demo, push}
```

## Tasks

### Phase 1: Wikipedia Index
- [ ] **Task 1.1** — Download Wikipedia abstracts dump (or use HF `wikipedia` dataset, English).
- [ ] **Task 1.2** — Build BM25 index using `rank_bm25` or `pyserini`. Cache to disk.
- [ ] **Task 1.3** — `search(query, top_k=3)` returns title + first-paragraph snippet.

### Phase 2: Tools
- [ ] **Task 2.1** — `search.py` — BM25 query → 3 passages.
- [ ] **Task 2.2** — `lookup.py` — Wikipedia API (or local index) for exact entity → first paragraph.
- [ ] **Task 2.3** — `finish.py` — Validate answer format, return termination signal.

### Phase 3: ReAct Loop (`src/react_agent.py`)
- [ ] **Task 3.1** — Prompts in `prompts.py`. ReAct template with Thought/Action/Observation cycle.
- [ ] **Task 3.2** — Action parser: regex for `Action: <tool>[arg]`. On parse fail, emit error observation, continue.
- [ ] **Task 3.3** — Max 8 iterations, then forced `finish`.

### Phase 4: Reflection (`src/reflection.py`)
- [ ] **Task 4.1** — Trigger condition: after iteration 3, or after any tool returns empty.
- [ ] **Task 4.2** — Reflection prompt: "Given the trace so far, what's the next best action? Be brief."
- [ ] **Task 4.3** — Reflection text appended to context, ReAct continues.

### Phase 5: Evaluation
- [ ] **Task 5.1** — `hotpot_eval.py`: load HotpotQA dev (HF: `hotpot_qa`, "distractor"), random subsample 1000.
- [ ] **Task 5.2** — Score: official Exact Match + F1. Use `normalize_answer` from official scorer.
- [ ] **Task 5.3** — Save trajectories of failed and succeeded cases for analysis.

### Phase 6: Optional Stage 2 — Self-Distillation
- [ ] **Task 6.1** — Filter trajectories where final answer matches gold (positive set).
- [ ] **Task 6.2** — SFT base model on these trajectories. Compare post-SFT EM to pre-SFT.

### Phase 7: Notebooks + Demo
- [ ] **Task 7.1** — Analysis: EM by hop count (1-hop vs 2-hop), avg iterations per question, tool-use distribution, reflection-triggered vs not.
- [ ] **Task 7.2** — Demo: walk through 3 questions visibly — show Thought/Action/Observation/Reflection trace.

## Acceptance Criteria
- [ ] Wikipedia BM25 index built and queryable
- [ ] ReAct loop runs end-to-end on 5 sample questions
- [ ] HotpotQA-1k EM ≥ 35%
- [ ] 2 ablations (no_reflection, no_lookup) completed
- [ ] If Stage 2 done: post-SFT EM ≥ 5pt above pre-SFT
- [ ] Demo video for 3 questions
- [ ] Blog post: "Building a multi-hop agent on a laptop"

## Compute Budget
- Dev: 4 days
- Index build: ~2hr CPU
- Eval 1k problems: ~6hr T4 (model gen) or ~12hr CPU
- Optional SFT: ~5hr T4

## Common Pitfalls
1. **BM25 quality matters** — bad retrieval → no chance of correct answer. Sanity-test the index against 10 hand-picked queries.
2. **Action parsing fragility** — model sometimes formats actions inconsistently. Strict parser with helpful error observation works better than lenient.
3. **Reflection prompt drift** — reflection can become repetitive. Cap reflection-triggered-per-episode at 2.
4. **HotpotQA distractor vs fullwiki** — `distractor` setting provides candidate paragraphs. `fullwiki` is harder (must retrieve). Use `fullwiki` for honest measurement, `distractor` for a sanity ceiling.
5. **Token budget on long traces** — by iteration 7, context is huge. Truncate older observations or use summarization step.

## References
- ReAct paper: https://arxiv.org/abs/2210.03629
- Reflexion paper: https://arxiv.org/abs/2303.11366
- HotpotQA: https://hotpotqa.github.io/
