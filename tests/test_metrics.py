import numpy as np
from urbanparse.metrics import confusion_update, iou_from_confusion


def test_perfect_prediction_with_ignored_pixel():
    truth = np.array([[0, 1, 255], [0, 1, 2]], dtype=np.int64)
    pred  = np.array([[0, 1, 0],   [0, 1, 2]], dtype=np.int64)
    cf = np.zeros((3, 3), dtype=np.int64)
    confusion_update(cf, truth, pred)
    miou, ious = iou_from_confusion(cf)
    assert miou == 1.0
    np.testing.assert_array_equal(ious, [1.0, 1.0, 1.0])
    assert cf.sum() == 5  # Ignore ID 255


def test_false_prediction_changes_iou():
    truth = np.array([[0, 1], [0, 1]])
    pred = np.array([[0, 1], [1, 1]])
    cf = np.zeros((2, 2), dtype=np.int64)
    confusion_update(cf, truth, pred)
    miou, _ = iou_from_confusion(cf)
    assert abs(miou - ((1/2 + 2/3)/2)) < 1e-8
