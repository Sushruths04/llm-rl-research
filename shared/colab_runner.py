"""Bootstrap the rl-advanced environment in Google Colab."""

import os
import subprocess
from pathlib import Path


def bootstrap(
    repo_url: str,
    project: str = "",
    drive_path: str = "/content/drive",
    hf_cache_subdir: str = "rl-advanced/hf_cache",
    wandb_key_file: str = "rl-advanced/wandb_key.txt",
) -> None:
    """Mount Drive, clone repo, install package, set HF cache, and log into wandb in Colab."""
    print("[1/5] Mounting Google Drive...")
    from google.colab import drive

    drive.mount(drive_path)

    print("[2/5] Cloning rl-advanced repository...")
    clone_dir = "/content/rl-advanced"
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

    print("[3/5] Installing rl-advanced package...")
    subprocess.run(
        ["pip", "install", "-e", clone_dir],
        check=True,
    )

    hf_cache = Path(drive_path) / "MyDrive" / hf_cache_subdir
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache)
    print(f"  HF cache set to: {hf_cache}")

    wandb_key_path = Path(drive_path) / "MyDrive" / wandb_key_file
    if wandb_key_path.exists():
        with open(wandb_key_path, "r") as f:
            wandb_key = f.read().strip()
        os.environ["WANDB_API_KEY"] = wandb_key
        import wandb

        wandb.login(key=wandb_key)
        print("  Logged into wandb successfully.")
    else:
        print(
            f"  WARNING: wandb key file not found at {wandb_key_path}. "
            "Set WANDB_API_KEY manually or run `wandb login`."
        )

    print(f"\nBootstrap complete! Project: {project}")
    print(f"Working directory: {clone_dir}")
    print(f"Run: cd {clone_dir} && python -m projects.{project}.scripts.train --config configs/base.yaml")
