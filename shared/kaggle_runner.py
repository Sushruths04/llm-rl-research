"""
shared/kaggle_runner.py — Kaggle notebook bootstrap helper.

Provides a bootstrap() function that sets up the rl-advanced environment
in Kaggle notebooks: clones repo, installs dependencies, configures
HF cache in Kaggle's working directory, and logs into wandb.

Usage in Kaggle notebook cell:
    from shared.kaggle_runner import bootstrap
    bootstrap(
        repo_url="https://github.com/username/rl-advanced.git",
        project="A1",
    )
"""

import os
import subprocess
from pathlib import Path


def bootstrap(
    repo_url: str,
    project: str = "",
    work_dir: str = "/kaggle/working",
    hf_cache_subdir: str = "hf_cache",
    wandb_key_file: str = "/kaggle/input/wandb-key/wandb_key.txt",
) -> None:
    """
    Bootstrap the rl-advanced environment in a Kaggle notebook.

    Steps:
    1. Clone the rl-advanced repository
    2. Install the package in editable mode
    3. Set HF cache to working directory for model caching
    4. Log into wandb using key from Kaggle dataset

    Args:
        repo_url: GitHub URL of the rl-advanced repository.
        project: Project identifier (e.g., "A1", "B1").
        work_dir: Kaggle working directory path.
        hf_cache_subdir: Subdirectory for HuggingFace cache.
        wandb_key_file: Path to wandb API key file (from Kaggle dataset).
    """
    # Step 1: Clone repository
    print("[1/4] Cloning rl-advanced repository...")
    clone_dir = os.path.join(work_dir, "rl-advanced")
    if not Path(clone_dir).exists():
        subprocess.run(
            ["git", "clone", repo_url, clone_dir],
            check=True,
        )
    else:
        print(f"  Repository already exists at {clone_dir}, pulling latest...")
        subprocess.run(
            ["git", "-C", clone_dir, "pull"],
            check=True,
        )

    # Step 2: Install package
    print("[2/4] Installing rl-advanced package...")
    subprocess.run(
        ["pip", "install", "-e", clone_dir],
        check=True,
    )

    # Step 3: Set HF cache
    hf_cache = Path(work_dir) / hf_cache_subdir
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache)
    print(f"  HF cache set to: {hf_cache}")

    # Step 4: Login to wandb
    if Path(wandb_key_file).exists():
        with open(wandb_key_file, "r") as f:
            wandb_key = f.read().strip()
        os.environ["WANDB_API_KEY"] = wandb_key
        import wandb

        wandb.login(key=wandb_key)
        print("  Logged into wandb successfully.")
    else:
        print(
            f"  WARNING: wandb key file not found at {wandb_key_file}. "
            "Add a Kaggle dataset with your wandb key."
        )

    # Set MuJoCo GL for robotics projects
    os.environ["MUJOCO_GL"] = "egl"

    print(f"\nBootstrap complete! Project: {project}")
    print(f"Working directory: {clone_dir}")
