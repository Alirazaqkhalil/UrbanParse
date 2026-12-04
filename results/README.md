# Reproduced experiment results

These values were reported by the completed 30-epoch UrbanParse experiments
on 998 cleaned BDD100K validation images. Benchmark used an NVIDIA Tesla T4,
720x1280 RGB input, batch size 1, 5 warmups, 30 iterations, FP16 where
available. FPS is **not** full application throughput.

- `benchmark_t4.csv`: model-level metrics.
- `per_class_iou.csv`: per-class IoUs and true validation support.

These are *observed results*, not model files. Use `scripts/evaluate.py` to
recompute IoU with original weights and licensed BDD100K segmentation masks.
