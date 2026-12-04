"""BDD100K train-ID label map and saved checkpoint names."""
from __future__ import annotations
import numpy as np

CLASS_NAMES = (
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
)
NUM_CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = 255
DATASET_SIGNATURE_PREFIX = "86b3a60011d607b9"
CHECKPOINT_FILENAMES = {
    "unet": "unet_resnet34_best.pt",
    "deeplabv3": "deeplabv3_resnet50_best.pt",
    "segformer": "segformer_b0_best.pt",
}
DISPLAY_NAMES = {
    "unet": "U-Net + ResNet-34",
    "deeplabv3": "DeepLabV3 + ResNet-50",
    "segformer": "SegFormer-B0",
}
PALETTE = np.asarray([
    [128,64,128], [244,35,232], [70,70,70], [102,102,156],
    [190,153,153], [153,153,153], [250,170,30], [220,220,0],
    [107,142,35], [152,251,152], [70,130,180], [220,20,60],
    [255,0,0], [0,0,142], [0,0,70], [0,60,100], [0,80,100],
    [0,0,230], [119,11,32],
], dtype=np.uint8)
assert PALETTE.shape == (NUM_CLASSES, 3)
