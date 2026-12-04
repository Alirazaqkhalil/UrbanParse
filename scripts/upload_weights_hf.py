#!/usr/bin/env python3
"""Publish verified best checkpoints to YOUR Hugging Face model repo.

Safety: prints dry-run by default. Requires --publish to upload any files.
Authenticate outside the repository (hf auth login) or HF_TOKEN secret.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from huggingface_hub import HfApi
import torch

EXPECTED = {
    "unet": "unet_resnet34_best.pt",
    "deeplabv3": "deeplabv3_resnet50_best.pt",
    "segformer": "segformer_b0_best.pt",
}
SIGNATURE = "86b3a60011d607b9"


def main():
    p = argparse.ArgumentParser(description="Upload only verified UrbanParse best checkpoint files")
    p.add_argument("--repo-id", required=True, help="YOUR_USERNAME/UrbanParse")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--publish", action="store_true", help="Upload after verifying files")
    p.add_argument("--private", action="store_true", help="Create a private repo (if not existing)")
    args = p.parse_args()
    if "/" not in args.repo_id or args.repo_id.count("/") != 1:
        p.error("--repo-id must be a Hugging Face namespace/repo, not a GitHub URL")
    print("Hugging Face model repository:", args.repo_id)
    print("Actions:", "UPLOAD" if args.publish else "DRY RUN; no remote changes")
    for label, filename in EXPECTED.items():
        file = args.checkpoint_dir / filename
        if not file.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {file}")
        obj = torch.load(file, map_location="cpu", weights_only=True)
        if not isinstance(obj, dict) or "model" not in obj:
            raise ValueError(f"Invalid checkpoint: {file}")
        sig = obj.get("dataset_signature")
        if sig and not str(sig).startswith(SIGNATURE):
            raise ValueError(f"Dataset signature mismatch: {file}")
        if label == "segformer" and not isinstance(obj.get("config"), dict):
            raise ValueError("SegFormer requires saved model config")
        print(f"VERIFIED {filename} ({file.stat().st_size/1024**2:.1f} MiB) "
              f"epoch={obj.get('epoch')} mIoU={obj.get('val_miou')}")
    if not args.publish:
        print("\nRun again with --publish after checking files and the model card.")
        return
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private,
                    exist_ok=True)
    for filename in EXPECTED.values():
        api.upload_file(path_or_fileobj=str(args.checkpoint_dir / filename),
                        path_in_repo=filename, repo_id=args.repo_id, repo_type="model",
                        commit_message=f"Add verified UrbanParse {filename}")
        print("UPLOADED:", filename)
    card = Path(__file__).resolve().parents[1] / "docs/MODEL_CARD.md"
    if card.is_file():
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md",
                        repo_id=args.repo_id, repo_type="model")
        print("UPLOADED: model README.md")
    print("Published model repository:", f"https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
