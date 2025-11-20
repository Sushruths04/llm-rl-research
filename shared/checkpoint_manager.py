"""HuggingFace Hub checkpoint push/pull/list utilities."""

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
    """Push a local checkpoint directory to the HuggingFace Hub, creating the repo if needed."""
    api = _get_api(token)

    try:
        api.repo_info(repo_id=repo_id, repo_type=repo_type)
    except Exception:
        api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True)

    api.upload_folder(
        folder_path=local_path,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )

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
    """Download a checkpoint from the Hub using snapshot_download with local caching."""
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
    """List all files in a HuggingFace Hub repository."""
    api = _get_api(token)
    files = api.list_repo_files(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
    )
    return sorted(files)
