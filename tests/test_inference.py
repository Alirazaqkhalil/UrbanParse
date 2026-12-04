import numpy as np
import torch
from PIL import Image
from urbanparse.inference import prepare_image, predict
from urbanparse.config import NUM_CLASSES


def test_preprocessing_padding_stride32():
    im = Image.new('RGB', (670, 377), color=(10, 20, 30))
    processed, tensor, (w, h) = prepare_image(im)
    assert (w, h) == (670, 377)
    assert tensor.shape == (1, 3, 384, 672)
    assert tensor.dtype == torch.float32


def test_segmentation_without_real_weights():
    class ConstantModel(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros((x.shape[0], NUM_CLASSES, *x.shape[2:]))
            out[:, 13, :, :] = 4.0
            return out
    img = Image.new('RGB', (61, 33), color=(200, 200, 200))
    output = predict(img, ConstantModel(), 'unet', torch.device('cpu'))
    assert output.class_ids.shape == (33, 61)
    assert np.all(output.class_ids == 13)
    assert output.counts['car'] == 61 * 33
    assert output.overlay.size == img.size
