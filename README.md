# UrbanParse — Road-Scene Semantic Segmentation

*Comparing CNN and Transformer Architectures for Pixel-Level Road Understanding*

[![Python CI](https://github.com/Alirazaqkhalil/UrbanParse/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Alirazaqkhalil/UrbanParse/actions/workflows/ci.yml)

UrbanParse is an educational computer vision project that compares three approaches to assigning a semantic class to each pixel in a road scene. It brings training, evaluation, and checkpoint-based inference into one pipeline so readers can examine how architecture choices affect accuracy, throughput, and model size.

[Benchmarks](#model-performance--accuracy-vs-efficiency) · [Class analysis](#understanding-model-behavior-across-19-classes) · [Quickstart](#installation-and-usage) · [Reproducibility](docs/REPRODUCIBILITY.md)

## Project highlights

- Three trained architectures evaluated on the same 19-class BDD100K validation split.
- Accuracy, throughput, latency, parameter counts, and per-class IoU reported from the recorded experiments.
- Shared image inference through a command-line tool and an interactive local Gradio demo.
- Training and evaluation code, documented experiment settings, and GitHub Actions for installation, syntax checks, and unit tests.

## Visual Results — Semantic Segmentation in Action

### U-Net + ResNet-34

| Road image | Predicted class mask | Prediction overlay |
| :---: | :---: | :---: |
| ![Dashcam road scene with cars stopped at a traffic light](assets/images/unet-input.jpg) | ![U-Net prediction showing road, cars, vegetation, and sky in distinct colors](assets/images/unet-mask.png) | ![U-Net semantic predictions overlaid on the road image](assets/images/unet-overlay.jpg) |

User-supplied UrbanParse CPU inference on a 670 × 377 image. The mask shows predicted classes. The overlay uses 50% opacity. License plates and the dashcam timestamp are obscured in the road image and overlay. No ground-truth labels were used for this example.

[Run local inference](#predict-on-one-image)

## Model Performance — Accuracy vs Efficiency

| Model | Validation mIoU | Parameters | Latency | FPS |
|---|---:|---:|---:|---:|
| U-Net + ResNet-34 | 50.977% | 24.439M | 33.77 ms | 29.61 |
| DeepLabV3 + ResNet-50 | **55.571%** | 39.638M | 88.63 ms | 11.28 |
| SegFormer-B0 | 53.415% | **3.719M** | 41.74 ms | 23.96 |

Validation mIoU is the mean intersection over union across 19 classes on 998 cleaned BDD100K validation images. The speed benchmark used an NVIDIA Tesla T4, a single 720 × 1280 input image, batch size 1, FP16 inference, five warm-up iterations, and thirty timed runs. Latency and FPS apply to this setup. End-to-end application performance depends on hardware, software, preprocessing, and I/O.

| Accuracy | Throughput |
| :---: | :---: |
| ![Validation mIoU for the three models](assets/charts/miou_comparison.svg) | ![Inference frames per second on Tesla T4](assets/charts/fps_comparison.svg) |
| **Parameter count** | **Accuracy versus latency** |
| ![Model parameters in millions](assets/charts/model_parameters.svg) | ![Validation mIoU versus Tesla T4 inference latency](assets/charts/accuracy_latency_tradeoff.svg) |

[Recorded benchmark CSV](results/benchmark_t4.csv) · [Experimental setup](docs/REPRODUCIBILITY.md)

## Understanding Model Behavior Across 19 Classes

DeepLabV3 achieved the highest overall validation mIoU. U-Net delivered the highest recorded throughput. SegFormer-B0 had the smallest parameter count and the highest IoU among the three models for rider, motorcycle, and bicycle.

| Class | U-Net | DeepLabV3 | SegFormer-B0 |
|---|---:|---:|---:|
| Rider | 0.06% | 19.65% | 23.76% |
| Motorcycle | 19.35% | 29.85% | 32.22% |
| Bicycle | 2.23% | 38.24% | 44.08% |
| Train | 0.00% | 0.00% | 0.00% |

![Grouped comparison of IoU for rider, motorcycle, bicycle, and train](assets/charts/rare_class_iou.svg)

Train appeared in seven of the 998 cleaned validation images, and all three models recorded 0% IoU for that class. The small number of examples limits interpretation. The evaluation does not establish why the models failed on train. [All 19 classes and validation support](results/per_class_iou.csv)

## Architecture overview

| Architecture | Design | Role in the comparison |
|---|---|---|
| U-Net + ResNet-34 | CNN encoder–decoder with skip connections that carry spatial detail into the decoder. | Tests a conventional convolutional segmentation baseline. |
| DeepLabV3 + ResNet-50 | CNN backbone with atrous spatial pyramid pooling for multiscale context. | Tests a deeper convolutional model designed to capture context at different scales. |
| SegFormer-B0 | Hierarchical MiT-B0 transformer backbone with a lightweight MLP decoder. | Tests an attention-based model with a compact parameter budget. |

The model architectures are upstream designs. UrbanParse contributes the experiment setup and comparison, dataset preparation, training and evaluation integration, and a shared path from checkpoints to prediction masks and overlays.

## Repository structure

| Path | Contents |
|---|---|
| [`src/urbanparse/`](src/urbanparse/) | Class definitions, model loading, image inference, and metrics. |
| [`scripts/`](scripts/) | Prediction and evaluation entry points. |
| [`scripts/training/`](scripts/training/) | Colab training notebook and Python pipeline. |
| [`tests/`](tests/) | Unit tests for configuration, metrics, and inference utilities. |
| [`docs/`](docs/) | Experiment provenance, model card, and deployment notes. |
| [`results/`](results/) | Measured benchmark and per-class IoU CSV files. |
| [`checkpoints/`](checkpoints/) | Local checkpoint filenames and format guidance. |
| [`assets/charts/`](assets/charts/) | Vector charts derived from the recorded results. |
| [`.github/workflows/`](.github/workflows/) | GitHub Actions workflow for Python CI. |
| [`app.py`](app.py) | Local Gradio interface. |

## Installation and usage

Python 3.11 is the version used by CI. Clone the repository and create a virtual environment.

```bash
git clone https://github.com/Alirazaqkhalil/UrbanParse.git
cd UrbanParse
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, then install the package with demo and test dependencies.

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[demo,dev]"
```

### Predict on one image

Prediction requires a compatible, locally supplied trained UrbanParse checkpoint for the selected model. See the [checkpoint guide](checkpoints/README.md) for filenames and format. Put the file under `checkpoints/` and replace `road.jpg` with your own image path. BDD100K is not required for single-image inference.

```bash
python scripts/predict.py --image road.jpg --model deeplabv3 --checkpoint-dir checkpoints --device cpu --output-dir outputs
```

The CLI writes the input, class-ID mask, color mask, overlay, and metadata to the output directory. Use `unet`, `deeplabv3`, or `segformer` with the corresponding checkpoint.

### Launch the Gradio demo

```bash
python app.py
```

Open [localhost:7860](http://localhost:7860), choose a model with a local checkpoint, and upload a road image. The interface shows the input, mask, and overlay.

### Run automated tests

```bash
python -m compileall -q src scripts app.py tests
python -m pytest -q
```

See [GitHub Actions](https://github.com/Alirazaqkhalil/UrbanParse/actions) for CI results and the [reproducibility guide](docs/REPRODUCIBILITY.md) for the recorded experiment settings.

## Limitations and responsible use

- The reported accuracy is specific to the cleaned BDD100K validation split. Performance in unseen environments, weather, or camera conditions has not been established.
- Rare classes remain challenging, especially train in this evaluation.
- This is an educational research project. It has no safety certification and is unsuitable for automated driving or other safety-critical decisions.
- Trained UrbanParse weights are not publicly distributed. Dataset and upstream pretrained weights have their own terms. See the [model card](docs/MODEL_CARD.md) and [code license](LICENSE).

## Technologies and acknowledgments

UrbanParse uses Python, PyTorch, Torchvision, Segmentation Models PyTorch, the Transformers Python library, Pillow, NumPy, and Gradio. The experiment, evaluation, and reporting tools also use Pandas, Matplotlib, and Google Colab.

Credit to the BDD100K team and to the authors and maintainers of U-Net, ResNet, DeepLabV3, SegFormer, and their upstream implementations. See [experiment provenance](docs/REPRODUCIBILITY.md) for dataset and model details.

