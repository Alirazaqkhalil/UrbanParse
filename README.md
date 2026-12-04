# UrbanParse

**Road-scene semantic segmentation with U-Net, DeepLabV3 and SegFormer-B0.**

UrbanParse is a reproducible educational computer-vision project based on the
BDD100K semantic segmentation dataset. It provides **three actual trained
checkpoint architectures**, a shared inference API, a command-line interface,
an optional Gradio demo, evaluation utilities, the original Colab training
pipeline, and measured benchmark results.

> **Project status:** trained and compared on 998 cleaned validation images.
> **GitHub repository:**  
> https://github.com/Alirazaqkhalil/UrbanParse  
> **Weights:** not included in Git;
> must be copied into `checkpoints/` or uploaded separately to an actual
> Hugging Face model repository. No deployment or URL is claimed by this ZIP.

## Highlights

- 19 semantic classes; pixel-level predictions, masks and color overlays.
- Three models: U-Net (ResNet-34), DeepLabV3 (ResNet-50), SegFormer-B0 (MiT-B0).
- Evaluated with validation mIoU, per-class IoU, inference latency and FPS.
- Works without BDD100K data for prediction once the checkpoints are available.
- CLI runs on CPU or CUDA and optional Gradio app; no retraining needed.

### Observed results

| Model | Best epoch | BDD100K val mIoU | Parameters | Tesla T4 latency* | FPS* |
|---|---:|---:|---:|---:|---:|
| **DeepLabV3 + ResNet-50** | 27 | **55.571%** | 39.638M | 88.63 ms | 11.28 |
| SegFormer-B0 | 28 | 53.415% | **3.719M** | 41.74 ms | 23.96 |
| U-Net + ResNet-34 | 30 | 50.977% | 24.439M | **33.77 ms** | **29.61** |

*One 720×1280 image, batch size 1, Tesla T4 GPU, FP16, five warmups and thirty
timed runs. Not a universal device benchmark. Peak allocated CUDA memory during
this benchmark was 0.496 GB, 0.787 GB, and 0.465 GB, respectively.*

**Known issue:** all three scored **0% IoU on `train`**, appearing in only
seven validation images. Do not use this software for autonomous driving.

## Repository layout

```text
UrbanParse/
├── README.md                       Project guide and results
├── LICENSE                         Original code license only
├── pyproject.toml                   Installable package metadata
├── requirements.txt                 Convenience installer
├── .gitignore                       Excludes models, data and secrets
├── .github/workflows/ci.yml         Automated syntax/unit checks
├── src/urbanparse/
│   ├── config.py                    BDD100K class names/colors
│   ├── models.py                    Checkpoint loading, 3 networks
│   ├── inference.py                 RGB -> mask -> overlay
│   └── metrics.py                   Confusion matrix and mIoU
├── scripts/
│   ├── predict.py                   CLI: predict from one image
│   ├── evaluate.py                  Recompute validation IoU
│   ├── upload_weights_hf.py         Controlled HF model upload
│   └── training/
│       ├── full_pipeline_colab.py   Original full training pipeline
│       └── full_pipeline_colab.ipynb
├── app.py                           Optional Gradio demo
├── checkpoints/README.md           Instructions, no weight files
├── results/                         Measured experiment CSV files
├── docs/
│   ├── REPRODUCIBILITY.md
│   ├── DEPLOYMENT.md
│   ├── GITHUB_PUBLISH.md
│   ├── MODEL_CARD.md
│   └── ARABIC_START.md
└── tests/                           CPU-friendly sanity checks
```

## Quick start: run trained models

Python **3.10+** (3.11 recommended), with enough RAM and a compatible PyTorch
installation. For GPU, install a PyTorch build matching your CUDA runtime.

```bash
git clone https://github.com/Alirazaqkhalil/UrbanParse.git
cd UrbanParse
python -m venv .venv
# Activate the venv (Windows PowerShell: .venv\Scripts\Activate.ps1)
python -m pip install -e .
```

`YOUR_USERNAME` is a placeholder, not an existing UrbanParse repository.

### Option A: local checkpoint files

Copy the **three `*_best.pt` checkpoints** from the original Google Drive into:

```text
checkpoints/
  unet_resnet34_best.pt
  deeplabv3_resnet50_best.pt
  segformer_b0_best.pt
```

### Option B: remote model weights (after you publish them)

Set `URBANPARSE_MODEL_REPO` to the **real public model repository** on the Hugging
Face Hub, or supply `--hf-repo` to the CLI; files download automatically on the
first prediction. This does **not** work until the checkpoints are published.

```bash
python scripts/predict.py --image path/to/street.jpg \
  --model deeplabv3 --hf-repo YOUR_HF_USERNAME/UrbanParse
```

Windows PowerShell: enter the command on a single line instead of using `\`.
Or for local checkpoints, leave out `--hf-repo`:

```bash
python scripts/predict.py --image path/to/street.jpg --model segformer
```

Choices: `unet`, `deeplabv3`, `segformer`.

**Outputs** in `outputs/`: `input.png`, `mask_class_ids.png`, `mask_color.png`,
`overlay.png`, `metadata.json`. The numeric mask (0–18) looks nearly black in
normal image viewers; use the color mask for visual inspection.

### Optional demo

```bash
python -m pip install -e '.[demo]'
python app.py
```

Open the local URL shown by Gradio. The app will look in `checkpoints/` or use
`URBANPARSE_MODEL_REPO` for public HF weights. A permanent hosted demo is **not**
required to use the package.

## Validate on BDD100K (optional)

After downloading a licensed copy of BDD100K segmentation to `data/bdd100k`:

```bash
python -m pip install -e '.[eval]'
python scripts/evaluate.py --data-dir data/bdd100k --model deeplabv3
```

The raw layout should contain `data/images_10k/10k/val/*.jpg` and
`data/seg_maps/labels/val/*_train_id.png`; the script excludes mismatched pairs
(998 validation pairs expected). To reproduce original training experiments,
read `docs/REPRODUCIBILITY.md` and the Colab notebook in `scripts/training`.

## Dataset and model limitations

- **BDD100K**: real-road data, with external licensing terms. Do not re-upload
  the images or masks to GitHub. The repository only contains experiment metrics.
- The trained checkpoints were initialized with third-party pretrained weights;
  verify their license and the dataset's terms before public **weight** release,
  especially for commercial usage. **MIT here is for original project code only.**
- Validation results do not establish generalization on all roads, countries,
  weather conditions or deployment hardware.
- This is an **educational/research demo**, not a safety-verified perception system.
- A .pt checkpoint should be loaded only from trusted sources, even with
  PyTorch `weights_only=True`.

## Publish code and distribute weights

1. Publish **this source folder** on GitHub (no checkpoints, no datasets).
2. Review trained-weight redistribution rights. Publish the three verified
   best checkpoints to a Hugging Face **model** repo under your account.
3. Link the actual HF model repo URL in this README and set a real
   `URBANPARSE_MODEL_REPO` value for end users.
4. Optionally deploy `app.py` after checking cloud plan and costs.

See [GitHub publishing](docs/GITHUB_PUBLISH.md) and
[deployment guide](docs/DEPLOYMENT.md).

## References and acknowledgments

- [BDD100K](https://github.com/bdd100k/bdd100k) — training dataset and labels.
- [SegFormer / MiT-B0](https://huggingface.co/nvidia/mit-b0) — upstream pretrained backbone.
- [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch).
- [Hugging Face Transformers](https://huggingface.co/docs/transformers).

The GitHub project code is MIT-licensed; third-party and trained-model terms
remain separate as described above.
