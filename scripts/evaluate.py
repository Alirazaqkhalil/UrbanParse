#!/usr/bin/env python3
"""Recompute original-resolution validation mIoU on the cleaned BDD100K split."""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urbanparse.models import load_model
from urbanparse.inference import predict
from urbanparse.metrics import confusion_update, iou_from_confusion
from urbanparse.config import CHECKPOINT_FILENAMES, CLASS_NAMES


def main():
    p = argparse.ArgumentParser(description="Validate UrbanParse using BDD100K train_id masks")
    p.add_argument("--data-dir", type=Path, required=True,
                   help="BDD100K root containing data/images_10k and data/seg_maps")
    p.add_argument("--model", choices=CHECKPOINT_FILENAMES, required=True)
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--hf-repo")
    p.add_argument("--output", type=Path, default=Path("results/recomputed_iou.csv"))
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = p.parse_args()
    images_dir = args.data_dir / "data/images_10k/10k/val"
    masks_dir = args.data_dir / "data/seg_maps/labels/val"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        p.error("BDD100K validation images/masks not found; see README dataset layout")
    pairs = []
    masks_by_stem = {m.name.removesuffix("_train_id.png"): m
                     for m in masks_dir.rglob("*_train_id.png")}
    for img in sorted(images_dir.rglob("*.jpg")):
        mask = masks_by_stem.get(img.stem)
        if mask is None:
            continue
        with Image.open(img) as x, Image.open(mask) as y:
            if x.size == y.size and y.mode == "L":
                pairs.append((img, mask))
    if len(pairs) != 998:
        raise RuntimeError(f"Expected 998 cleaned validation pairs, found {len(pairs)}")
    net, device, checkpoint, path = load_model(args.model, args.checkpoint_dir,
                                              args.hf_repo, args.device)
    cf = np.zeros((19, 19), dtype=np.int64)
    # Use unresized full-resolution validation images as in the original experiment.
    # Original full-size images have max side <= 1280.
    for image_path, mask_path in tqdm(pairs, desc="Evaluation"):
        with Image.open(image_path) as img, Image.open(mask_path) as mask_file:
            truth = np.array(mask_file, dtype=np.uint8)
            result = predict(img, net, args.model, device, max_side=1280)
        if truth.shape != result.class_ids.shape:
            raise ValueError(f"Unexpected resize for {image_path.name}")
        confusion_update(cf, truth, result.class_ids)
    miou, class_iou = iou_from_confusion(cf)
    print(f"{args.model}: validation mIoU = {miou*100:.3f}%")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class_id", "class_name", "IoU_percent"])
        writer.writerows((i, name, round(float(class_iou[i] * 100), 6))
                         for i, name in enumerate(CLASS_NAMES))
    print("Per-class output:", args.output)


if __name__ == "__main__":
    main()
