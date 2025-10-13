#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo, upload_folder


def main():
    parser = argparse.ArgumentParser(description="Create or update a Hugging Face Space with this portfolio app.")
    parser.add_argument("--repo-id", required=True, help="Target Space repo id, e.g. username/fashion-tech-ai-portfolio")
    parser.add_argument("--private", default="false", choices=["true", "false"], help="Whether the Space should be private")
    parser.add_argument("--space-hardware", default=None, help="Optional hardware: cpu-basic, t4-small, a10g-large, etc.")
    parser.add_argument("--path", default=str(Path(__file__).resolve().parents[1] / "spaces" / "fashion-tech-ai-portfolio"), help="Local folder to upload")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable not set. Create a token at https://huggingface.co/settings/tokens")

    api = HfApi(token=token)

    # Create or update Space
    create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        private=(args.private.lower() == "true"),
        exist_ok=True,
        token=token,
        space_sdk="gradio",
    )

    if args.space_hardware:
        try:
            api.update_space_runtime(repo_id=args.repo_id, hardware=args.space_hardware)
        except Exception as e:
            print(f"Warning: could not set hardware: {e}")

    folder_path = Path(args.path)
    if not folder_path.exists():
        raise SystemExit(f"Upload path does not exist: {folder_path}")

    print(f"Uploading from {folder_path} to {args.repo_id}...")
    upload_folder(
        repo_id=args.repo_id,
        repo_type="space",
        folder_path=str(folder_path),
        commit_message="Update Fashion Tech AI portfolio Space",
        ignore_patterns=["**/.venv/**", "**/__pycache__/**", "**/.pytest_cache/**"],
        token=token,
    )
    print("Done. Visit https://huggingface.co/spaces/" + args.repo_id)


if __name__ == "__main__":
    main()
