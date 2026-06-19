# Project D1 — Code Agent with GRPO + Unit-Test Reward (FLAGSHIP — Track D)

## Goal

Take `Qwen/Qwen2.5-Coder-1.5B-Instruct` and train via GRPO on a multi-turn code-fix loop where reward = unit tests pass. The agent writes code, runs it in a sandboxed Python environment, sees the test output, and revises. Evaluate on HumanEval+ and a 10–20 problem SWE-bench-Lite subset.

**Success number:** HumanEval+ pass@1 ≥ 50% (Qwen2.5-Coder-1.5B-Instruct base is ~42%). SWE-bench-Lite subset ≥ 2/20 problems solved (small models really struggle here; even 1–2 is meaningful).

## Why This Project Exists

Code agents with verifiable rewards (tests pass = reward) are the highest-leverage agent training setup of 2026. Combines: RL + LLMs + tool use + verifiable rewards. All four hottest themes. SWE-bench numbers are recognized by every agent recruiter.

## Prerequisites

- Track 0 + A1 complete (reuse GRPO trainer + vLLM stack)
- Docker for sandbox isolation (or `subprocess` with strict timeout for laptop)
- Kaggle T4

## Architecture

```
MULTI-TURN ROLLOUT (max 3 turns):

Turn 1: [problem statement + system prompt] → model writes solution.py
Turn 2: [solution.py + test runner output] → model writes revised solution.py
Turn 3: [revised + new test output] → model writes final solution.py

REWARD:
  - Per turn: r_t = fraction of tests passing
  - Final reward = r_final + 0.1 * (r_final - r_initial)   # bonus for improvement
  - Anti-hack: 0 reward if solution doesn't even compile

GRPO:
  - Group size 4 (rollouts are expensive — each is 3 generations + 3 test runs)
  - Only the final answer's logprobs receive policy gradient (turns 1, 2 are "thoughts")
  - KL to ref model
```

## Folder Structure

```
/home/laptop/AUtonomous/rl-advanced/projects/d1-code-agent-grpo/
├── README.md
├── configs/
│   ├── smoke.yaml
│   ├── base.yaml
│   └── ablations/
│       ├── single_turn.yaml
│       ├── group_size_8.yaml
│       └── no_improvement_bonus.yaml
├── src/
│   ├── code_env.py              # Sandboxed Python runner + test scorer
│   ├── multi_turn_rollout.py
│   ├── grpo_trainer.py          # Inherit from A1's GRPO trainer
│   ├── data.py                  # APPS / MBPP loaders
│   ├── reward.py
│   └── model_setup.py
├── eval/
│   ├── humaneval_plus.py
│   ├── mbpp.py
│   ├── swe_bench_lite.py        # 10–20 task subset
│   └── run_all.py
├── notebooks/{train, eval, analysis}.ipynb
├── data/swe_bench_subset/       # local cached problems
├── results/.gitkeep
└── scripts/{train, eval, record_demo, push}
```

## Tasks

### Phase 1: Sandboxed Code Runner (`src/code_env.py`)
- [ ] **Task 1.1** — `run_tests(solution_code: str, test_cases: list[str], timeout_sec: int = 5) -> {passed: int, total: int, stderr: str, traceback: str}`. Uses `subprocess.run` with timeout. **Critical:** never `exec()` in-process; always subprocess.
- [ ] **Task 1.2** — If Docker available: run inside a `python:3.11-slim` container with `--memory=512m --cpus=0.5 --network=none --read-only`. Falls back to `subprocess` with strict timeout otherwise.
- [ ] **Task 1.3** — Truncate stderr/traceback to ≤500 chars before feeding to model (token budget).

### Phase 2: Data (`src/data.py`)
- [ ] **Task 2.1** — APPS dataset (HF: `codeparrot/apps`) interview-level split: ~3000 problems with tests.
- [ ] **Task 2.2** — MBPP (HF: `mbpp`): 974 problems, simpler.
- [ ] **Task 2.3** — Prompt template:
  ```
  System: "You are a Python programmer. Write a solution that passes the given tests. Put your code in a ```python``` block."
  User: "<problem>\n\nTests:\n```python\n<tests>\n```"
  ```
- [ ] **Task 2.4** — Code-extraction utility: pull first ```python block from generation.

### Phase 3: Multi-Turn Rollout (`src/multi_turn_rollout.py`)
- [ ] **Task 3.1** — `rollout(problem, model, max_turns=3) -> list[(turn, code, test_output, reward)]`.
- [ ] **Task 3.2** — Each turn: generate via vLLM → extract code → run tests → format feedback string → append to conversation.

### Phase 4: Reward (`src/reward.py`)
- [ ] **Task 4.1** — `compute_reward(trajectory)`: `r_final + 0.1 * max(0, r_final - r_initial)`. Zero if code doesn't parse.

### Phase 5: GRPO Trainer (`src/grpo_trainer.py`)
- [ ] **Task 5.1** — Copy A1 trainer; modify rollout to use multi-turn; only final-turn tokens get gradient.

### Phase 6: Configs + Training
- [ ] **Task 6.1** — `configs/base.yaml`: 1500 steps, batch_problems=4, group=4, max_tokens_per_turn=512.
- [ ] **Task 6.2** — Train on APPS interview split; keep MBPP held out for in-training eval.

### Phase 7: Evaluation
- [ ] **Task 7.1** — `humaneval_plus.py`: HF `evalplus/humanevalplus`. Single-turn pass@1 (greedy).
- [ ] **Task 7.2** — `mbpp.py`: full MBPP single-turn pass@1.
- [ ] **Task 7.3** — `swe_bench_lite.py`: take 10–20 short Python-only issues from SWE-bench-Lite. Use multi-turn rollout, score by test-pass.
- [ ] **Task 7.4** — `run_all.py`: writes `results/d1-code-agent-grpo/eval.json` with base-model and trained-model side-by-side.

### Phase 8: Notebooks + Demo
- [ ] **Task 8.1** — Analysis: pass@1 over training, turn-1 vs turn-3 pass rate (proves multi-turn helps), error mode analysis (timeout vs syntax vs wrong logic).
- [ ] **Task 8.2** — Demo: live recording of agent solving 3 problems with visible turn-by-turn revision. Save to `assets/demo.mp4`.

## Acceptance Criteria
- [ ] HumanEval+ pass@1 ≥ 50%
- [ ] MBPP pass@1 ≥ 65%
- [ ] SWE-bench-Lite subset: ≥2/20 solved
- [ ] At least 2 ablations done
- [ ] Sandbox never executes code in-process (security)
- [ ] LoRA on HF Hub
- [ ] Demo video
- [ ] Blog post: "Training a code agent on a single GPU"

## Compute Budget
- Dev: 5 days CPU
- Training: ~25hr Kaggle T4
- Eval HumanEval+ MBPP: ~3hr
- Eval SWE-bench subset: ~5hr (slow due to multi-turn)

## Common Pitfalls
1. **NEVER exec() in-process** — model will eventually generate `os.system('rm -rf /')` style code. Subprocess + timeout + read-only + no network = mandatory.
2. **Test timeout** — set 5–10s strict; some APPS tests have infinite loops. Without timeout your training hangs.
3. **Stderr feedback formatting** — long tracebacks blow context window. Truncate, keep last 500 chars (where exception type usually is).
4. **Reward hacking via `assert True`** — model might learn to define functions that match `__name__` patterns rather than solve the problem. Mitigation: run hidden tests not shown to model. Use `evalplus` for held-out hidden tests.
5. **vLLM + adapter reload** — same as A1.
6. **SWE-bench setup is heavy** — full SWE-bench requires repo checkouts + Conda envs per problem. Use a *subset* of 10–20 Python-only short issues to keep tractable.

## References
- DeepSeek-Coder GRPO: https://arxiv.org/abs/2401.14196
- HumanEval+: https://github.com/evalplus/evalplus
- SWE-bench: https://www.swebench.com/
- APPS: https://huggingface.co/datasets/codeparrot/apps
