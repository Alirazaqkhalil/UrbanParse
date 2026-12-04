#!/usr/bin/env python3
"""UrbanParse command-line image inference. From repo root: python scripts/predict.py --help"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from PIL import Image

# Support running directly from a source checkout without pip install -e .
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urbanparse.models import load_model
from urbanparse.inference import predict
from urbanparse.config import CHECKPOINT_FILENAMES, CLASS_NAMES


def main():
    parser = argparse.ArgumentParser(description="Run trained UrbanParse on an RGB image")
    parser.add_argument("--image", required=True, type=Path, help="Path to road-scene image")
    parser.add_argument("--model", choices=CHECKPOINT_FILENAMES, default="deeplabv3")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--hf-repo", help="Real public Hugging Face model repo, e.g. user/UrbanParse")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--opacity", type=float, default=0.5)
    parser.add_argument("--max-side", type=int, default=1280)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    network, device, ckpt, checkpoint_path = load_model(
        args.model, args.checkpoint_dir, args.hf_repo, args.device
    )
    with Image.open(args.image) as im:
        result = predict(im, network, args.model, device, args.opacity, args.max_side)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.image.save(args.output_dir / "input.png")
    Image.fromarray(result.class_ids, mode="L").save(args.output_dir / "mask_class_ids.png")
    result.colored_mask.save(args.output_dir / "mask_color.png")
    result.overlay.save(args.output_dir / "overlay.png")
    metadata = {
        "model": args.model,
        "checkpoint": checkpoint_path.name,
        "best_epoch": ckpt.get("epoch"),
        "checkpoint_validation_miou": ckpt.get("val_miou"),
        "device": str(device),
        "image_width": result.image.width,
        "image_height": result.image.height,
        "inference_ms_single_image": round(result.latency_ms, 2),
        "class_order": list(CLASS_NAMES),
        "predicted_pixels_by_class": result.counts,
        "note": "No ground truth used; not suitable for driving decisions.",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved outputs to {args.output_dir.resolve()}")
    print(f"Model: {args.model} | Device: {device} | Latency: {result.latency_ms:.1f} ms")


if __name__ == "__main__":
    main()
