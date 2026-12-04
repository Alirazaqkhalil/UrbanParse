---
tags:
- image-segmentation
- computer-vision
- bdd100k
- pytorch
- semantic-segmentation
---

# UrbanParse — BDD100K Road-Scene Semantic Segmentation

Three independently trained semantic segmentation models from an educational
comparison project: `unet_resnet34_best.pt`, `deeplabv3_resnet50_best.pt`,
`segformer_b0_best.pt`. Each predicts 19 BDD100K train-ID classes (0–18).

## Validation results (998 cleaned masks; 30-epoch training)

| Model | Best epoch | mIoU | Parameters | T4 latency* | T4 FPS* |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net + ResNet-34 | 30 | 50.977% | 24.439M | 33.77 ms | 29.61 |
| DeepLabV3 + ResNet-50 | 27 | 55.571% | 39.638M | 88.63 ms | 11.28 |
| SegFormer-B0 | 28 | 53.415% | 3.719M | 41.74 ms | 23.96 |

*Single 720x1280 image on Tesla T4, batch size 1, FP16 where supported,
5 warmups and 30 benchmark iterations. Results vary by machine/environment.

Original raw dataset: 7,000 train / 1,000 validation image-mask pairs.
Clean dataset: 6,996 train / 998 validation pairs after excluding six mismatches.
Dataset manifest SHA-256 prefix: `86b3a60011d607b9`.

## Intended use

Education and research: road-scene semantic segmentation, cross-model comparison
and offline image inference. Not for real-world autonomous control or safety-
critical decisions. The models perform poorly on some rare categories (all
three scored 0% IoU for `train`). Results may degrade significantly out of
domain or in unusual lighting/weather conditions.

## How to run

1. Clone the companion source repository and install it (`pip install -e .`).
2. Put these three `.pt` files in `checkpoints/`, or set
   `URBANPARSE_MODEL_REPO` to the published Hugging Face model repo.
3. Run: `python scripts/predict.py --image path/to/street.jpg --model deeplabv3`.

## Provenance and licensing

Training source: BDD100K segmentation; original encoder checkpoints used
ImageNet pretrained weights and MiT-B0 from NVIDIA. The original BDD100K dataset
and third-party pretrained weights have separate terms; the accompanying
source repository's MIT code license **does not automatically extend to these
weights or data**. Confirm permission before public redistribution or
commercial use. No dataset images are included in this model repository.
