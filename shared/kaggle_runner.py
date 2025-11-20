"""Bootstrap the rl-advanced environment in a Kaggle notebook."""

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
    """Clone repo, install package, set HF cache, and log into wandb in a Kaggle notebook."""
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

    print("[2/4] Installing rl-advanced package...")
    subprocess.run(
        ["pip", "install", "-e", clone_dir],
        check=True,
    )

    hf_cache = Path(work_dir) / hf_cache_subdir
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache)
    print(f"  HF cache set to: {hf_cache}")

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
