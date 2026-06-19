# Track 0 — Shared Infrastructure (REQUIRED FIRST)

## Goal

Build the shared infrastructure that every flagship project below will use. Without this, every flagship reinvents logging, eval, checkpointing, and Colab/Kaggle launchers — wasting time and producing inconsistent results. Acceptance: one Python module + helper scripts that ≥3 flagships import and use unchanged.

## Why This Exists

Senior engineers ship reusable infra. Junior engineers copy-paste training loops. A portfolio that has 1 shared infra layer powering 5 projects looks 10× more senior than 5 isolated scripts. This phase exists so the reviewer sees engineering taste.

## Folder Structure to Create

```
/home/laptop/AUtonomous/rl-advanced/
├── README.md                       # Portfolio-level README (placeholder for now)
├── pyproject.toml                  # Package config so projects can `from shared import ...`
├── requirements.txt                # Pinned deps
├── .gitignore
├── shared/
│   ├── __init__.py
│   ├── trainer.py                  # Accelerate-based trainer wrapper
│   ├── logging_wb.py               # wandb + tensorboard dual logger
│   ├── eval_harness.py             # Unified eval entry point
│   ├── colab_runner.py             # Colab cell helper
│   ├── kaggle_runner.py            # Kaggle notebook helper
│   ├── checkpoint_manager.py       # HF Hub push/pull
│   ├── distributed.py              # accelerate config helpers
│   ├── seed.py                     # Reproducibility helper
│   └── config.py                   # YAML config loader with dotted access
├── infra/
│   ├── docker/
│   │   └── Dockerfile              # CUDA 12 base, common deps
│   ├── colab/
│   │   └── bootstrap.ipynb         # Single-cell bootstrap notebook
│   ├── kaggle/
│   │   └── bootstrap.ipynb
│   └── ci/
│       └── smoke.yml               # GitHub Actions: import test + tiny smoke
├── projects/                       # (empty for now; flagships land here)
└── tests/
    └── test_shared.py              # Pytest for shared modules
```

## Prerequisites

- Python 3.11 installed
- pip
- git
- A Hugging Face account (free) — needed for `huggingface-cli login`
- A wandb account (free) — needed for `wandb login`
- (Optional now, required later) Google Drive account for Colab checkpoint storage
- (Optional now, required later) Kaggle account with API token

## Tasks

### Phase 1: Repo Scaffold

- [ ] **Task 1.1** — Create folder structure
  ```bash
  cd /home/laptop/AUtonomous/rl-advanced
  mkdir -p shared infra/{docker,colab,kaggle,ci} projects tests
  touch shared/__init__.py tests/__init__.py
  ```

- [ ] **Task 1.2** — Write `pyproject.toml` so `from shared import X` works from any project
  ```toml
  [project]
  name = "rl-advanced"
  version = "0.1.0"
  requires-python = ">=3.11"
  [tool.setuptools.packages.find]
  include = ["shared*", "projects*"]
  ```

- [ ] **Task 1.3** — Write `requirements.txt` with pinned versions:
  ```
  torch==2.5.1
  accelerate==1.2.1
  transformers==4.47.1
  datasets==3.2.0
  peft==0.14.0
  bitsandbytes==0.45.0
  trl==0.13.0
  wandb==0.19.1
  tensorboard==2.18.0
  huggingface-hub==0.27.0
  pydantic==2.10.4
  pyyaml==6.0.2
  numpy==1.26.4
  pytest==8.3.4
  jupyter==1.1.1
  ```

- [ ] **Task 1.4** — Write `.gitignore`:
  ```
  __pycache__/
  *.pyc
  .venv/
  venv/
  wandb/
  runs/
  checkpoints/
  *.pt
  *.bin
  *.safetensors
  .ipynb_checkpoints/
  data/
  results/*/
  !results/.gitkeep
  ```

- [ ] **Task 1.5** — `pip install -e .` from `/home/laptop/AUtonomous/rl-advanced/`. Verify with `python -c "import shared"`.

### Phase 2: Logging Module (`shared/logging_wb.py`)

- [ ] **Task 2.1** — Implement `DualLogger` class with this interface:
  ```python
  class DualLogger:
      def __init__(self, project: str, run_name: str, config: dict,
                   use_wandb: bool = True, use_tb: bool = True,
                   logdir: str = "runs"): ...
      def log(self, metrics: dict[str, float], step: int) -> None: ...
      def log_video(self, key: str, frames: np.ndarray, step: int, fps: int = 30) -> None: ...
      def log_image(self, key: str, image: np.ndarray, step: int) -> None: ...
      def close(self) -> None: ...
  ```
  Internally: lazy-init wandb if `WANDB_DISABLED` not set; always create tensorboard writer at `{logdir}/{project}/{run_name}/`.

- [ ] **Task 2.2** — Write smoke test in `tests/test_shared.py` that creates a logger, logs 5 fake metrics, closes, asserts tensorboard event file exists.

### Phase 3: Config Loader (`shared/config.py`)

- [ ] **Task 3.1** — Implement `load_config(path: str) -> SimpleNamespace` that loads YAML and returns an object with dotted access: `cfg.training.lr` instead of `cfg["training"]["lr"]`. Use `pydantic` for validation if a schema is provided, else just SimpleNamespace recursive conversion.

- [ ] **Task 3.2** — Implement `merge_configs(base: dict, override: dict) -> dict` for CLI overrides like `--override training.lr=1e-4`.

### Phase 4: Trainer Wrapper (`shared/trainer.py`)

- [ ] **Task 4.1** — Implement `BaseTrainer` class wrapping `accelerate.Accelerator`. Interface:
  ```python
  class BaseTrainer:
      def __init__(self, model, optimizer, scheduler, dataloader,
                   logger: DualLogger, accelerator: Accelerator,
                   grad_accum_steps: int = 1, mixed_precision: str = "bf16",
                   max_grad_norm: float = 1.0): ...
      def train_step(self, batch) -> dict[str, float]: raise NotImplementedError
      def eval_step(self, batch) -> dict[str, float]: ...
      def save_checkpoint(self, path: str) -> None: ...
      def load_checkpoint(self, path: str) -> None: ...
      def fit(self, num_steps: int, eval_every: int = 1000,
              save_every: int = 5000) -> None: ...
  ```
  Subclasses override `train_step` and `eval_step`.

- [ ] **Task 4.2** — Make sure resume-from-checkpoint works: save the optimizer state, scheduler state, step counter, RNG state.

### Phase 5: Checkpoint Manager (`shared/checkpoint_manager.py`)

- [ ] **Task 5.1** — Functions:
  ```python
  def push_ckpt(local_path: str, repo_id: str, repo_type: str = "model") -> str:
      """Push to HF Hub. Returns the URL. Creates repo if not exists."""
  def pull_ckpt(repo_id: str, local_path: str, repo_type: str = "model") -> str:
      """Pull from HF Hub."""
  def list_ckpts(repo_id: str, repo_type: str = "model") -> list[str]: ...
  ```

- [ ] **Task 5.2** — Write doc string showing usage. Smoke-test against a dummy repo (`<user>/rl-advanced-test`).

### Phase 6: Eval Harness (`shared/eval_harness.py`)

- [ ] **Task 6.1** — Implement registry pattern:
  ```python
  EVAL_REGISTRY: dict[str, Callable] = {}
  def register_eval(name: str):
      def decorator(fn):
          EVAL_REGISTRY[name] = fn
          return fn
      return decorator
  ```

- [ ] **Task 6.2** — CLI entry point:
  ```bash
  python -m shared.eval_harness --project <X> --benchmark <name> \
      --checkpoint <path> --output results/<X>/<name>.json
  ```
  Loads checkpoint, calls the registered eval fn, writes JSON.

- [ ] **Task 6.3** — Define JSON schema for results:
  ```json
  {
    "project": "a1-r1-zero-mini",
    "benchmark": "gsm8k",
    "checkpoint": "user/r1-zero-mini-v1",
    "timestamp": "2026-05-18T12:00:00Z",
    "metrics": {"accuracy": 0.42, "n_samples": 1319},
    "baselines": {"qwen-base": 0.32},
    "hyperparams": {...}
  }
  ```

### Phase 7: Colab / Kaggle Runners

- [ ] **Task 7.1** — `shared/colab_runner.py` exports a `bootstrap()` function that:
  1. Mounts Google Drive at `/content/drive`
  2. Clones the rl-advanced repo from GitHub (URL passed as arg)
  3. Runs `pip install -e .`
  4. Sets HF_HOME to drive
  5. Logs into wandb (token from drive)
  
- [ ] **Task 7.2** — `infra/colab/bootstrap.ipynb` is a one-cell notebook that runs `from shared.colab_runner import bootstrap; bootstrap(repo="...", project="A1")` then jumps to the project's training script.

- [ ] **Task 7.3** — Same for Kaggle (`shared/kaggle_runner.py` + `infra/kaggle/bootstrap.ipynb`) but using Kaggle datasets / outputs instead of Drive.

### Phase 8: Reproducibility (`shared/seed.py`)

- [ ] **Task 8.1** — `set_seed(seed: int)` that seeds python random, numpy, torch (cpu+cuda), sets `torch.backends.cudnn.deterministic = True`.

### Phase 9: CI Smoke

- [ ] **Task 9.1** — `infra/ci/smoke.yml` GitHub Actions workflow:
  - Triggers on push/PR
  - Installs deps
  - Runs `pytest tests/`
  - Runs `python -c "import shared; print(shared.__version__ if hasattr(shared, '__version__') else 'ok')"`

### Phase 10: Top-Level README

- [ ] **Task 10.1** — Write `/home/laptop/AUtonomous/rl-advanced/README.md`:
  - Section: "Portfolio Overview" — 1 paragraph
  - Section: "Projects" — table mirroring `PLANS/00_MASTER_PLAN.md` index, with status badges
  - Section: "Architecture" — explain shared infra
  - Section: "How to Reproduce" — for each project
  - (Leave project links empty for now; fill as projects complete)

## Acceptance Criteria

- [ ] All 10 phases complete
- [ ] `pytest tests/` passes
- [ ] `python -m shared.eval_harness --help` works
- [ ] `from shared import DualLogger, BaseTrainer, load_config, push_ckpt, pull_ckpt, set_seed` succeeds from `/tmp/`
- [ ] A toy project at `projects/_smoke/` exists that uses all 5 shared modules end-to-end (logs 100 fake steps, saves a checkpoint, pushes to HF Hub test repo)
- [ ] GitHub Actions CI passes on `main`

## Compute Budget

Entirely CPU-runnable. No GPU needed for this phase. ~1 week of part-time work.

## Common Pitfalls

- **Pinning dep versions matters** — `transformers` changes APIs frequently; `accelerate` integration with `transformers` is version-coupled. Use the pinned list above.
- **HF Hub repo type confusion** — use `repo_type="model"` for checkpoints; `repo_type="dataset"` for cached datasets. Mixing them silently fails.
- **wandb in Colab** — set `WANDB_API_KEY` from Drive at bootstrap, not interactively.
- **Accelerate + bitsandbytes** — bnb requires CUDA; on CPU smoke tests, skip QLoRA paths via `if torch.cuda.is_available()`.

## References

- accelerate docs: https://huggingface.co/docs/accelerate
- HF Hub Python docs: https://huggingface.co/docs/huggingface_hub
- Existing patterns to study (but don't copy directly):
  - `/home/laptop/AUtonomous/rl-portfolio/shared/logging_utils.py`
  - `/home/laptop/AUtonomous/rl-portfolio/shared/seeding.py`
