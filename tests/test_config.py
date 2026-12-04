from urbanparse.config import CLASS_NAMES, CHECKPOINT_FILENAMES, PALETTE

def test_class_ids_and_model_paths():
    assert len(CLASS_NAMES) == 19
    assert CLASS_NAMES[16] == 'train'
    assert PALETTE.shape == (19, 3)
    assert all(name.endswith('_best.pt') for name in CHECKPOINT_FILENAMES.values())
