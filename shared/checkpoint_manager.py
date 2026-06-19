"""
shared/checkpoint_manager.py — HuggingFace Hub checkpoint push/pull utilities.

Functions for saving, loading, and listing model checkpoints on the
HuggingFace Hub. Supports both model and dataset repository types.

Usage:
    from shared import push_ckpt, pull_ckpt, list_ckpts

    # Push a checkpoint
    url = push_ckpt(
        local_path="checkpoints/final",
        repo_id="username/r1-zero-mini-v1",
        repo_type="model",
        token="hf_xxx",  # optional, uses env var HF_TOKEN if not provided
    )

    # List available checkpoints
    ckpts = list_ckpts("username/r1-zero-mini-v1")

    # Pull a checkpoint
    local_dir = pull_ckpt(
        repo_id="username/r1-zero-mini-v1",
        local_path="downloads/r1-zero-mini-v1",
    )
"""

import os
from pathlib import Path

from huggingface_hub import HfApi, login, snapshot_download


def _get_api(token: str | None = None) -> HfApi:
    """Get HfApi instance, logging in if token is provided."""
    if token is not None:
        login(token=token)
    elif os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"])
    return HfApi()


def push_ckpt(
    local_path: str,
    repo_id: str,
    repo_type: str = "model",
    commit_message: str = "Update checkpoint",
    token: str | None = None,
) -> str:
    """
    Push a local checkpoint directory to the HuggingFace Hub.

    Creates the repository if it does not exist. Uses the HfApi
    upload_folder method for efficient upload with resumability.

    Args:
        local_path: Path to local checkpoint directory.
        repo_id: Hub repository ID (e.g., "username/my-model").
        repo_type: Repository type — "model" or "dataset" (default "model").
        commit_message: Git commit message for the upload.
        token: HF access token. If None, uses HF_TOKEN env var.

    Returns:
        URL to the uploaded repository.
    """
    api = _get_api(token)

    # Create repo if it doesn't exist
    try:
        api.repo_info(repo_id=repo_id, repo_type=repo_type)
    except Exception:
        api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True)

    # Upload the checkpoint folder
    api.upload_folder(
        folder_path=local_path,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )

    # Return the repo URL
    prefix = "datasets" if repo_type == "dataset" else ""
    if prefix:
        return f"https://huggingface.co/{prefix}/{repo_id}"
    return f"https://huggingface.co/{repo_id}"


def pull_ckpt(
    repo_id: str,
    local_path: str,
    repo_type: str = "model",
    revision: str = "main",
    token: str | None = None,
) -> str:
    """
    Download a checkpoint from the HuggingFace Hub.

    Uses snapshot_download for efficient caching. If the checkpoint
    was previously downloaded, it returns the cached path.

    Args:
        repo_id: Hub repository ID (e.g., "username/my-model").
        local_path: Local directory to download to.
        repo_type: Repository type — "model" or "dataset" (default "model").
        revision: Git revision to download (default "main").
        token: HF access token. If None, uses HF_TOKEN env var.

    Returns:
        Path to the downloaded checkpoint directory.
    """
    local_dir = Path(local_path)
    local_dir.mkdir(parents=True, exist_ok=True)

    downloaded_path = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        token=token,
    )

    return downloaded_path


def list_ckpts(
    repo_id: str,
    repo_type: str = "model",
    revision: str = "main",
    token: str | None = None,
) -> list[str]:
    """
    List all files in a HuggingFace Hub repository.

    Args:
        repo_id: Hub repository ID.
        repo_type: Repository type — "model" or "dataset" (default "model").
        revision: Git revision to list (default "main").
        token: HF access token. If None, uses HF_TOKEN env var.

    Returns:
        Sorted list of file paths in the repository.
    """
    api = _get_api(token)
    files = api.list_repo_files(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
    )
    return sorted(files)
