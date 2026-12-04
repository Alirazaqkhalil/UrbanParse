"""Exact confusion-matrix mIoU: ignore pixels 255; average classes with union > 0."""
from __future__ import annotations
import numpy as np


def confusion_update(confusion: np.ndarray, truth: np.ndarray,
                     predicted: np.ndarray, ignore_index: int = 255):
    n_classes = confusion.shape[0]
    if confusion.shape != (n_classes, n_classes):
        raise ValueError("confusion matrix must be square")
    if truth.shape != predicted.shape:
        raise ValueError("prediction and ground truth must have the same shape")
    valid = (truth != ignore_index) & (truth >= 0) & (truth < n_classes)
    actual = truth[valid].astype(np.int64)
    guess = predicted[valid].astype(np.int64)
    if np.any((guess < 0) | (guess >= n_classes)):
        raise ValueError("Prediction IDs outside expected class range")
    confusion += np.bincount(actual * n_classes + guess,
                             minlength=n_classes ** 2).reshape(n_classes, n_classes)
    return confusion


def iou_from_confusion(confusion: np.ndarray):
    cf = np.asarray(confusion, dtype=np.float64)
    intersection = np.diag(cf)
    union = cf.sum(0) + cf.sum(1) - intersection
    class_iou = np.divide(intersection, union,
                          out=np.zeros_like(intersection), where=union != 0)
    present = union > 0
    miou = float(class_iou[present].mean()) if np.any(present) else float("nan")
    return miou, class_iou
