"""Preprocessing and RGB semantic-segmentation inference shared by CLI and demo."""
from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from .config import PALETTE, CLASS_NAMES, NUM_CLASSES

_MEAN = np.asarray([.485, .456, .406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.asarray([.229, .224, .225], dtype=np.float32).reshape(1, 1, 3)

@dataclass
class InferenceResult:
    image: Image.Image
    class_ids: np.ndarray
    colored_mask: Image.Image
    overlay: Image.Image
    latency_ms: float
    counts: dict[str, int]


def prepare_image(image: Image.Image, max_side: int = 1280):
    if max_side < 32:
        raise ValueError("max_side must be >= 32")
    image = ImageOps.exif_transpose(image).convert("RGB")
    if max(image.size) > max_side:
        scale = max_side / max(image.size)
        new_size = (max(1, round(image.width * scale)),
                    max(1, round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.BILINEAR)
    width, height = image.size
    pad_right = (-width) % 32
    pad_bottom = (-height) % 32
    padded = ImageOps.expand(image, (0, 0, pad_right, pad_bottom), fill=(0, 0, 0))
    np_image = np.asarray(padded, dtype=np.float32) / 255.0
    normalized = (np_image - _MEAN) / _STD
    tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))
    return image, tensor.unsqueeze(0), (width, height)


@torch.inference_mode()
def predict(image: Image.Image, model: torch.nn.Module, model_id: str,
            device: torch.device, opacity: float = 0.5, max_side: int = 1280) -> InferenceResult:
    if model_id not in ("unet", "deeplabv3", "segformer"):
        raise ValueError(f"Unknown model: {model_id}")
    if not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1")
    processed, tensor, (width, height) = prepare_image(image, max_side)
    tensor = tensor.to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
    with ctx:
        if model_id == "segformer":
            logits = model(pixel_values=tensor).logits
        else:
            logits = model(tensor)
    # Original models differ in output stride; upsample logits before argmax.
    if logits.shape[-2:] != tensor.shape[-2:]:
        logits = F.interpolate(logits.float(), size=tensor.shape[-2:],
                               mode="bilinear", align_corners=False)
    raw = logits.argmax(1)[0, :height, :width].to("cpu", non_blocking=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency = (perf_counter() - start) * 1000.0
    ids = raw.numpy().astype(np.uint8)
    if int(ids.max()) >= NUM_CLASSES:
        raise ValueError("Unexpected class ID returned by model")
    colored = PALETTE[ids]
    original = np.asarray(processed, dtype=np.uint8)
    blend = np.clip(np.rint((1 - opacity) * original.astype(np.float32)
                            + opacity * colored.astype(np.float32)), 0, 255).astype(np.uint8)
    bc = np.bincount(ids.ravel(), minlength=NUM_CLASSES)
    counts = {name: int(bc[i]) for i, name in enumerate(CLASS_NAMES)}
    return InferenceResult(processed, ids, Image.fromarray(colored),
                           Image.fromarray(blend), latency, counts)
