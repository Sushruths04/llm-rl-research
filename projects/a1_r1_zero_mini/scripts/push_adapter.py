"""Push a local LoRA adapter directory to the HF Hub."""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

from huggingface_hub import login
from shared import push_ckpt


def main():
    parser = argparse.ArgumentParser(description="Push LoRA adapter to HF Hub")
    parser.add_argument("--adapter_path", required=True, help="Path to LoRA adapter")
    parser.add_argument("--repo_id", required=True, help="HF Hub repo ID")
    parser.add_argument("--token", default=None, help="HF token (uses env var if not provided)")

    args = parser.parse_args()

    # Set token
    token = args.token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token)

    print(f"Pushing adapter from: {args.adapter_path}")
    print(f"To repo: {args.repo_id}")

    url = push_ckpt(
        local_path=args.adapter_path,
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="A1 R1-Zero-Mini LoRA adapter",
        token=token,
    )

    print(f"Adapter pushed to: {url}")


if __name__ == "__main__":
    main()
