"""Optional Gradio demo. Run: python app.py (model checkpoints required)."""
from __future__ import annotations
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import gradio as gr
from PIL import Image
from urbanparse.config import DISPLAY_NAMES
from urbanparse.models import load_model
from urbanparse.inference import predict

_MODEL_CACHE = {}
_LOCK = threading.Lock()


def infer(image: Image.Image | None, name: str, alpha: float):
    if image is None:
        raise gr.Error("Upload a road image first")
    with _LOCK:
        model_id = next(id for id, display in DISPLAY_NAMES.items() if display == name)
        try:
            if model_id not in _MODEL_CACHE:
                _MODEL_CACHE.clear()  # save memory on low-RAM instances
                _MODEL_CACHE[model_id] = load_model(
                    model_id,
                    checkpoint_dir=os.environ.get("URBANPARSE_CHECKPOINT_DIR", "checkpoints"),
                    hf_repo=os.environ.get("URBANPARSE_MODEL_REPO")
                )
            model, device, ckpt, _ = _MODEL_CACHE[model_id]
            result = predict(image, model, model_id, device, opacity=alpha)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
    info = (f"Model: **{name}** | Device: **{device}** | "
            f"Single-image inference: **{result.latency_ms:.1f} ms** | "
            f"Validation mIoU (BDD100K): **{ckpt['val_miou']*100:.2f}%**")
    return result.image, result.colored_mask, result.overlay, info


with gr.Blocks(title="UrbanParse") as demo:
    gr.Markdown("# UrbanParse · Road-Scene Semantic Segmentation")
    gr.Markdown("Models: U-Net, DeepLabV3, SegFormer-B0 | BDD100K (19 classes) | Research demo only")
    with gr.Row():
        image = gr.Image(type="pil", label="Upload a road-scene photo")
        with gr.Column():
            model = gr.Dropdown(choices=list(DISPLAY_NAMES.values()),
                                value=DISPLAY_NAMES["deeplabv3"], label="Model")
            alpha = gr.Slider(0, 1, value=0.5, step=0.05, label="Overlay opacity")
            go = gr.Button("Run segmentation", variant="primary")
    with gr.Row():
        inp = gr.Image(label="Input")
        seg = gr.Image(label="Color mask")
        overlay = gr.Image(label="Overlay")
    info = gr.Markdown()
    go.click(infer, inputs=[image, model, alpha], outputs=[inp, seg, overlay, info],
             concurrency_limit=1)
    gr.Markdown("**Limitations:** not validated for driving, safety-critical applications, or out-of-domain scenes.")


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")),
        share=os.environ.get("GRADIO_SHARE", "false").lower() == "true",
    )
