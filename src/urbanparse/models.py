"""Load the original trained UrbanParse .pt checkpoints, without retraining."""
from __future__ import annotations
import os
from pathlib import Path
from typing import Optional
import torch
from .config import CHECKPOINT_FILENAMES, DATASET_SIGNATURE_PREFIX, NUM_CLASSES


def resolve_checkpoint(model: str, checkpoint_dir: str | Path = "checkpoints",
                       hf_repo: Optional[str] = None) -> Path:
    if model not in CHECKPOINT_FILENAMES:
        raise ValueError(f"Unknown model '{model}'; choices: {list(CHECKPOINT_FILENAMES)}")
    filename = CHECKPOINT_FILENAMES[model]
    directories = [Path(checkpoint_dir).expanduser()]
    env_dir = os.environ.get("URBANPARSE_CHECKPOINT_DIR")
    if env_dir:
        directories.insert(0, Path(env_dir).expanduser())
    # Google Drive layouts used during the original experiment.
    directories += [
        Path("/content/drive/MyDrive/UrbanParse/checkpoints"),
        Path("/content/drive/MyDrive/UrbanParse/UrbanParse/checkpoints"),
        Path("/content/drive/MyDrive/UrbanParse_Continued/checkpoints"),
    ]
    for directory in directories:
        path = directory / filename
        if path.is_file():
            return path
    repo = hf_repo or os.environ.get("URBANPARSE_MODEL_REPO")
    if repo:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="model"))
    locations = ", ".join(str(p / filename) for p in directories)
    raise FileNotFoundError(
        f"No checkpoint for '{model}'. Looked in: {locations}. "
        "Place *best.pt in checkpoints/ or set --hf-repo/URBANPARSE_MODEL_REPO "
        "to a real, publicly accessible Hugging Face model repository."
    )


def read_checkpoint(path: str | Path) -> dict:
    # weights_only=True reduces unpickling risk, but never load untrusted checkpoint files.
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or not isinstance(obj.get("model"), dict):
        raise ValueError(f"Invalid UrbanParse checkpoint: {path}")
    if obj.get("num_classes", NUM_CLASSES) != NUM_CLASSES:
        raise ValueError("Checkpoint does not have the required 19 output classes")
    signature = obj.get("dataset_signature")
    if signature and not str(signature).startswith(DATASET_SIGNATURE_PREFIX):
        raise ValueError(f"Dataset signature mismatch in {path}: {signature}")
    if "class_ious" in obj and len(obj["class_ious"]) != NUM_CLASSES:
        raise ValueError("Checkpoint has inconsistent class IoUs")
    return obj


def build_model(model_name: str, checkpoint: dict) -> torch.nn.Module:
    """Instantiate the EXACT network architecture used for each best checkpoint."""
    if model_name == "unet":
        import segmentation_models_pytorch as smp
        model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                         in_channels=3, classes=NUM_CLASSES, activation=None)
    elif model_name == "deeplabv3":
        import segmentation_models_pytorch as smp
        model = smp.DeepLabV3(encoder_name="resnet50", encoder_weights=None,
                              in_channels=3, classes=NUM_CLASSES, activation=None)
    elif model_name == "segformer":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if "config" not in checkpoint:
            raise ValueError("Original SegFormer checkpoint needs a 'config' entry")
        config = SegformerConfig.from_dict(checkpoint["config"])
        if config.num_labels != NUM_CLASSES:
            raise ValueError("SegFormer config is not 19-class")
        model = SegformerForSemanticSegmentation(config)
    else:
        raise ValueError(model_name)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


def load_model(model: str, checkpoint_dir: str | Path = "checkpoints",
               hf_repo: Optional[str] = None, device: str = "auto"):
    path = resolve_checkpoint(model, checkpoint_dir, hf_repo)
    obj = read_checkpoint(path)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)
    network = build_model(model, obj).to(device_obj).eval()
    return network, device_obj, obj, path
