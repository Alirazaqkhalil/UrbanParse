# Experiment provenance

- Dataset source: BDD100K semantic segmentation, mirror used for the Colab
  experiments: `liqijia/BDD100K-Semantic-Segmentation` (refer to primary BDD100K
  license before using/redistributing).
- 19 train IDs, 255 ignored; 6 corrupt/size-mismatched examples excluded.
- Raw split: 7,000 train and 1,000 validation; clean split: 6,996/998.
- Deterministic manifest fingerprint prefix: `86b3a60011d607b9`.
- Train augmentation: random crop 512x512, random horizontal flip and light
  ColorJitter; ImageNet mean/std normalization. Validation: original 720x1280.
- U-Net encoder: ResNet-34; DeepLabV3 encoder: ResNet-50; SegFormer backbone:
  MiT-B0 (ImageNet classification pretrained).
- 30 epochs per model; AdamW 1e-4, weight decay 1e-4, ignored label 255;
  mixed-precision/gradient scaling; grad clipping norm 1.0.
- Best checkpoints selected by validation mIoU. Class IoU averaged only over
  classes with a nonzero union; 19 classes were present in the validation set.
- Hardware: Tesla T4 GPU on Google Colab; source notebooks under
  `scripts/training/` are preserved from the actual experiment.
- Files in `results/` represent the observed run, not a claim that every
  rerun will yield the exact same results (library/GPU/RNG versions may differ).
- T4 benchmark: 720x1280 input, batch 1, FP16, 5 warmups, 30 inferences;
  not a guarantee of end-to-end video processing performance.

The historical Colab training notebook has Google Drive paths and automatically
installs missing packages. If you adapt the source, inspect config/path settings
before retraining. Inference does not require any BDD100K files.
