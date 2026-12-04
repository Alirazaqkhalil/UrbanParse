# ============================================================================
# P2 URBANPARSE — ONE-CELL, END-TO-END GOOGLE COLAB PIPELINE
# BDD100K download -> integrity audit -> class inspection -> paired datasets
# -> U-Net / DeepLabV3 / SegFormer-B0 -> training, AMP safety, validation,
#    checkpoints, auto-resume, saved-model reports and visual predictions.
# Based on the user's UrbanParse stage scripts; no model retraining by default
# except the selected in-progress model (SegFormer-B0).
# ============================================================================

# ======================= CONFIGURATION =======================
MODEL_TO_RUN = 'segformer_b0'  # 'unet_resnet34', 'deeplabv3_resnet50', 'segformer_b0', or 'none'
TARGET_EPOCHS = 30           # total epochs, NOT additional epochs
ALLOW_FRESH_TRAINING = True  # set False to require existing latest.pt for the selected model
SHOW_DATA_SAMPLE = True
SHOW_PREDICTION = True
ANALYZE_CLASS_DISTRIBUTION = False  # scans every mask if CSVs do not exist
SHOW_SAVED_COMPARISON = True
TRAIN_BATCH_SIZE = 4
VAL_BATCH_SIZE = 1
NUM_WORKERS = 2              # use 0 if Colab workers are unstable
SEED = 42
MODEL_LR = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
MAX_CONSECUTIVE_AMP_OVERFLOWS = 30
DRIVE_ROOT = '/content/drive/MyDrive/UrbanParse'
DATA_ROOT = '/content/UrbanParse/data/bdd100k'
# =============================================================

import sys, subprocess, importlib.util

def ensure_package(package_name, module_name):
    if importlib.util.find_spec(module_name) is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', package_name])

ensure_package('huggingface_hub', 'huggingface_hub')
ensure_package('segmentation-models-pytorch', 'segmentation_models_pytorch')
ensure_package('transformers>=4.45,<5', 'transformers')

import os, json, time, random, hashlib, shutil, gc
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
from tqdm.auto import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
import segmentation_models_pytorch as smp
from transformers import SegformerConfig, SegformerForSemanticSegmentation
from huggingface_hub import snapshot_download
from google.colab import drive

assert MODEL_TO_RUN in {'unet_resnet34', 'deeplabv3_resnet50', 'segformer_b0', 'none'}
assert TARGET_EPOCHS >= 1
assert TRAIN_BATCH_SIZE == 4 and VAL_BATCH_SIZE == 1, 'Baseline loaders use batch 4/1.'
assert torch.cuda.is_available(), 'Colab > Runtime > Change runtime type > T4 GPU'
DEVICE = torch.device('cuda')
print('GPU:', torch.cuda.get_device_name(0))
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

NUM_CLASSES, IGNORE_INDEX = 19, 255
EXPECTED = {'train': 7000, 'val': 1000}
EXPECTED_CLEAN = {'train': 6996, 'val': 998}
EXPECTED_SIGNATURE_PREFIX = '86b3a60011d607b9'
MODEL_IDS = ('unet_resnet34', 'deeplabv3_resnet50', 'segformer_b0')
DATA_DIR = Path(DATA_ROOT)
IMAGE_ROOT = DATA_DIR / 'data/images_10k/10k'
MASK_ROOT = DATA_DIR / 'data/seg_maps/labels'
LABEL_PATH = DATA_DIR / 'id2label.json'
PROJECT_DRIVE = Path(DRIVE_ROOT)
CHECKPOINT_DIR = PROJECT_DRIVE / 'checkpoints'
RESULTS_DIR = PROJECT_DRIVE / 'results'
TMP_DIR = Path('/content/UrbanParse/tmp')
for folder in (DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR, TMP_DIR):
    folder.mkdir(parents=True, exist_ok=True)

PALETTE = np.array([
    [128,64,128], [244,35,232], [70,70,70], [102,102,156],
    [190,153,153], [153,153,153], [250,170,30], [220,220,0],
    [107,142,35], [152,251,152], [70,130,180], [220,20,60],
    [255,0,0], [0,0,142], [0,0,70], [0,60,100], [0,80,100],
    [0,0,230], [119,11,32]
], dtype=np.uint8)

# ======================= 1. DOWNLOAD ========================
def dataset_counts():
    return {
        split: (
            len(list((IMAGE_ROOT / split).rglob('*.jpg'))),
            len(list((MASK_ROOT / split).rglob('*_train_id.png'))),
        )
        for split in EXPECTED
    }

counts = dataset_counts()
if not (LABEL_PATH.is_file() and all(counts[s] == (n, n) for s, n in EXPECTED.items())):
    print('Downloading BDD100K semantic segmentation from Hugging Face...')
    snapshot_download(
        repo_id='liqijia/BDD100K-Semantic-Segmentation',
        repo_type='dataset',
        local_dir=str(DATA_DIR),
        allow_patterns=[
            'data/images_10k/10k/train/*.jpg',
            'data/images_10k/10k/val/*.jpg',
            'data/seg_maps/labels/train/*_train_id.png',
            'data/seg_maps/labels/val/*_train_id.png',
            'id2label.json', 'README.md',
        ],
        max_workers=4,
    )
else:
    print('Found existing local dataset; download skipped.')

counts = dataset_counts()
for split, n in EXPECTED.items():
    assert counts[split] == (n, n), f'Incomplete {split}: {counts[split]}'
with LABEL_PATH.open(encoding='utf-8') as f:
    id2label = {int(k): v for k, v in json.load(f).items()}
assert all(i in id2label for i in range(NUM_CLASSES))
class_names = [id2label[i] for i in range(NUM_CLASSES)]
print('Verified raw dataset counts:', counts)

# =================== 2. DATASET AUDIT ======================
samples_by_split = {}
problems = []
for split, n_expected in EXPECTED.items():
    image_paths = sorted((IMAGE_ROOT / split).rglob('*.jpg'))
    mask_paths = sorted((MASK_ROOT / split).rglob('*_train_id.png'))
    mask_lookup = {p.stem.removesuffix('_train_id'): p for p in mask_paths}
    image_ids = [p.stem for p in image_paths]
    assert len(image_paths) == len(mask_paths) == n_expected
    assert len(mask_lookup) == n_expected and len(set(image_ids)) == n_expected
    assert set(image_ids) == set(mask_lookup), f'Image/mask IDs differ: {split}'
    clean = []
    for image_path in tqdm(image_paths, desc=f'Auditing {split}'):
        mask_path = mask_lookup[image_path.stem]
        try:
            with Image.open(image_path) as im:
                image_size = im.size
                im.verify()
            with Image.open(mask_path) as ma:
                mask_size, mask_mode = ma.size, ma.mode
                ma.verify()
            if image_size == mask_size and mask_mode == 'L':
                clean.append((image_path, mask_path))
            else:
                problems.append((split, image_path.name, str(image_size), str(mask_size), mask_mode))
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            problems.append((split, image_path.name, 'ERROR', 'ERROR', repr(exc)))
    samples_by_split[split] = clean
    print(f'{split}: {len(clean)} clean pairs; {n_expected - len(clean)} excluded')

assert {s: len(samples_by_split[s]) for s in EXPECTED} == EXPECTED_CLEAN, (
    'Dataset audit does not match the original 6996/998 clean subset.'
)
pd.DataFrame(problems, columns=[
    'split', 'image', 'image_size', 'mask_size', 'mode_or_error'
]).to_csv(RESULTS_DIR / 'bdd100k_problematic_pairs.csv', index=False)
for split, samples in samples_by_split.items():
    pd.DataFrame({
        'image': [im.name for im, _ in samples],
        'mask': [ma.name for _, ma in samples],
    }).to_csv(RESULTS_DIR / f'bdd100k_{split}_clean_manifest.csv', index=False)

# Identical manifest signature algorithm to the original checkpoints.
signature_text = '\n'.join(
    f'{split}/{im.name}:{ma.name}'
    for split in ('train', 'val')
    for im, ma in samples_by_split[split]
)
DATASET_SIGNATURE = hashlib.sha256(signature_text.encode()).hexdigest()
print('Dataset signature:', DATASET_SIGNATURE[:16])
assert DATASET_SIGNATURE.startswith(EXPECTED_SIGNATURE_PREFIX), (
    'Dataset fingerprint differs from the saved UrbanParse experiments; do not resume.'
)

# ================= 3. DATA VISUALIZATION ====================
def colorize(mask):
    return PALETTE[np.where(mask == IGNORE_INDEX, 0, mask)] * (mask[..., None] != IGNORE_INDEX)

if SHOW_DATA_SAMPLE:
    sample_img_path, sample_mask_path = samples_by_split['train'][0]
    with Image.open(sample_img_path) as f:
        sample_image = np.asarray(f.convert('RGB'))
    with Image.open(sample_mask_path) as f:
        sample_mask = np.asarray(f)
    assert np.all((sample_mask < NUM_CLASSES) | (sample_mask == IGNORE_INDEX))
    sample_color = colorize(sample_mask)
    sample_overlay = (0.5 * sample_image + 0.5 * sample_color).astype(np.uint8)
    sample_overlay[sample_mask == IGNORE_INDEX] = sample_image[sample_mask == IGNORE_INDEX]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, im, title in zip(axes, (sample_image, sample_color, sample_overlay),
                             ('Original RGB', 'Ground Truth', 'Overlay')):
        ax.imshow(im); ax.set_title(title); ax.axis('off')
    plt.tight_layout(); plt.show(); plt.close(fig)

# ================== 4. CLASS DISTRIBUTION ===================
if ANALYZE_CLASS_DISTRIBUTION:
    for split in ('train', 'val'):
        path = RESULTS_DIR / f'{split}_class_distribution.csv'
        if path.is_file():
            print('Already exists:', path)
            continue
        pixel_counts = np.zeros(256, dtype=np.int64)
        image_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        for _, mask_path in tqdm(samples_by_split[split], desc=f'Classes {split}'):
            with Image.open(mask_path) as f:
                mask = np.asarray(f)
            counts_here = np.bincount(mask.ravel(), minlength=256)
            assert counts_here[NUM_CLASSES:IGNORE_INDEX].sum() == 0
            pixel_counts += counts_here
            image_counts += (counts_here[:NUM_CLASSES] > 0)
        denominator = pixel_counts[:NUM_CLASSES].sum()
        distribution = pd.DataFrame({
            'Class ID': range(NUM_CLASSES),
            'Class Name': class_names,
            'Pixel Percentage': 100 * pixel_counts[:NUM_CLASSES] / denominator,
            'Images Containing Class': image_counts,
            'Image Percentage': 100 * image_counts / len(samples_by_split[split]),
        })
        distribution.to_csv(path, index=False)
        print(distribution.to_string(index=False))

# ======================= 5. DATALOADERS =====================
class BDDSegmentationDataset(Dataset):
    def __init__(self, samples, training=False):
        self.samples = samples
        self.training = training
        self.jitter = transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04
        )
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as f:
            img = f.convert('RGB')
        with Image.open(mask_path) as f:
            mask = f.copy()
        assert img.size == mask.size
        if self.training:
            i, j, h, w = transforms.RandomCrop.get_params(img, (512, 512))
            img = TF.crop(img, i, j, h, w)
            mask = TF.crop(mask, i, j, h, w)
            if random.random() < 0.5:
                img, mask = TF.hflip(img), TF.hflip(mask)
            img = self.jitter(img)
        img = TF.normalize(TF.to_tensor(img),
                           [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        mask = torch.from_numpy(np.array(mask, dtype=np.uint8, copy=True)).long()
        return img, mask

train_dataset = BDDSegmentationDataset(samples_by_split['train'], training=True)
val_dataset = BDDSegmentationDataset(samples_by_split['val'], training=False)
loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=True, generator=loader_generator,
    persistent_workers=(NUM_WORKERS > 0),
)
val_loader = DataLoader(
    val_dataset, batch_size=VAL_BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=True,
    persistent_workers=(NUM_WORKERS > 0),
)
assert len(train_dataset) == 6996 and len(val_dataset) == 998
print('Loaders:', len(train_loader), 'train batches;', len(val_loader), 'validation batches')

# ======================= 6. UTILITIES =======================
def ckpt_path(model_id, kind):
    return CHECKPOINT_DIR / f'{model_id}_{kind}.pt'

def read_checkpoint(path):
    assert path.is_file(), f'Checkpoint is missing: {path}'
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    assert isinstance(ckpt, dict) and 'model' in ckpt
    if ckpt.get('dataset_signature') is not None:
        assert ckpt['dataset_signature'] == DATASET_SIGNATURE, f'Wrong dataset in {path}'
    return ckpt

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def save_checkpoint(path, payload):
    # Local staging -> Google Drive temporary name -> integrity check -> rename.
    local = TMP_DIR / (path.name + '.local.tmp')
    partial = path.with_name(path.name + '.partial')
    try:
        torch.save(payload, local)
        shutil.copyfile(local, partial)
        assert sha256_file(local) == sha256_file(partial), f'Checkpoint copy corrupted: {path}'
        os.replace(partial, path)
    finally:
        local.unlink(missing_ok=True)

def create_model(model_id, pretrained=True, resume_ckpt=None):
    if model_id == 'unet_resnet34':
        model = smp.Unet(
            encoder_name='resnet34', encoder_weights=('imagenet' if pretrained else None),
            in_channels=3, classes=NUM_CLASSES, activation=None,
        )
    elif model_id == 'deeplabv3_resnet50':
        model = smp.DeepLabV3(
            encoder_name='resnet50', encoder_weights=('imagenet' if pretrained else None),
            in_channels=3, classes=NUM_CLASSES, activation=None,
        )
    elif model_id == 'segformer_b0':
        if resume_ckpt is not None:
            assert 'config' in resume_ckpt, 'SegFormer resume checkpoint lacks model config.'
            config = SegformerConfig.from_dict(resume_ckpt['config'])
            model = SegformerForSemanticSegmentation(config)
        else:
            config = SegformerConfig.from_pretrained('nvidia/mit-b0')
            config.id2label = {i: label for i, label in enumerate(class_names)}
            config.label2id = {label: i for i, label in enumerate(class_names)}
            config.semantic_loss_ignore_index = IGNORE_INDEX
            assert config.num_labels == NUM_CLASSES
            model = SegformerForSemanticSegmentation.from_pretrained(
                'nvidia/mit-b0', config=config, ignore_mismatched_sizes=True,
            )
    else:
        raise ValueError(f'Unrecognized model: {model_id}')
    return model.to(DEVICE)

def get_logits(model, model_id, images, size):
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        if model_id == 'segformer_b0':
            logits = model(pixel_values=images).logits
            logits = F.interpolate(
                logits.float(), size=size, mode='bilinear', align_corners=False
            )
        else:
            logits = model(images)
    assert logits.shape[1] == NUM_CLASSES and logits.shape[-2:] == tuple(size), (
        f'Unexpected segmentation output: {tuple(logits.shape)}'
    )
    return logits.float()

def evaluate(model, model_id):
    model.eval()
    confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), device=DEVICE, dtype=torch.int64)
    total_ce, total_valid = 0.0, 0
    with torch.inference_mode():
        for images, masks in tqdm(val_loader, desc=f'Validation {model_id}', leave=False):
            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)
            valid = (masks != IGNORE_INDEX)
            n = int(valid.sum().item())
            if n == 0:
                continue
            logits = get_logits(model, model_id, images, masks.shape[-2:])
            loss_sum = F.cross_entropy(logits, masks, ignore_index=IGNORE_INDEX,
                                       reduction='sum')
            total_ce += float(loss_sum.item())
            total_valid += n
            pred = logits.argmax(dim=1)
            bins = masks[valid] * NUM_CLASSES + pred[valid]
            confusion += torch.bincount(
                bins, minlength=NUM_CLASSES ** 2
            ).reshape(NUM_CLASSES, NUM_CLASSES)
    assert total_valid > 0
    matrix = confusion.cpu().double()
    intersection = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - intersection
    iou = intersection / union.clamp_min(1)
    present = union > 0
    return total_ce / total_valid, float(iou[present].mean()), iou.tolist()

def train_one_epoch(model, model_id, optimizer, scaler, epoch):
    model.train()
    total_ce, total_valid = 0.0, 0
    skipped, consecutive_overflows = 0, 0
    progress = tqdm(train_loader, desc=f'{model_id} Train {epoch}', leave=False)
    for batch_index, (images, masks) in enumerate(progress, start=1):
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        n = int((masks != IGNORE_INDEX).sum().item())
        if n == 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        logits = get_logits(model, model_id, images, masks.shape[-2:])
        loss_sum = F.cross_entropy(
            logits, masks, ignore_index=IGNORE_INDEX, reduction='sum'
        )
        loss = loss_sum / n
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError(f'Non-finite training loss at epoch {epoch}, batch {batch_index}')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # Nonfinite gradients must not abort BEFORE GradScaler can skip the bad step.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=GRAD_CLIP, error_if_nonfinite=False
        )
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        after = scaler.get_scale()
        if after < before:
            skipped += 1
            consecutive_overflows += 1
            if skipped <= 3:
                print(f'AMP overflow epoch={epoch} batch={batch_index} '
                      f'grad_norm={float(grad_norm):.3g} scale={before:g}->{after:g}; '
                      'optimizer update skipped safely.')
            if consecutive_overflows >= MAX_CONSECUTIVE_AMP_OVERFLOWS:
                raise RuntimeError('Repeated AMP overflows: investigate or switch to FP32.')
        else:
            consecutive_overflows = 0
        total_ce += float(loss_sum.detach().item())
        total_valid += n
    assert total_valid > 0
    return total_ce / total_valid, skipped

# =================== 7. TRAIN / RESUME ======================
def train_selected(model_id):
    latest_path = ckpt_path(model_id, 'latest')
    best_path = ckpt_path(model_id, 'best')
    history_path = RESULTS_DIR / f'{model_id}_history.csv'
    class_iou_path = RESULTS_DIR / f'{model_id}_per_class_iou.csv'
    latest_ckpt = read_checkpoint(latest_path) if latest_path.exists() else None
    best_ckpt = read_checkpoint(best_path) if best_path.exists() else None
    if latest_ckpt is None and best_ckpt is not None:
        raise RuntimeError('Best checkpoint exists but latest is missing. Refusing accidental restart.')
    if latest_ckpt is None and not ALLOW_FRESH_TRAINING:
        raise RuntimeError(f'No resume checkpoint for {model_id}; fresh training disabled.')
    if latest_ckpt is not None:
        assert all(k in latest_ckpt for k in ('epoch', 'optimizer', 'scaler', 'history'))
        if model_id == 'segformer_b0':
            assert latest_ckpt.get('model_id', model_id) == model_id
        if model_id == 'deeplabv3_resnet50':
            assert latest_ckpt.get('model_name', model_id) == model_id
        print(f'Existing {model_id} checkpoint: Epoch {latest_ckpt["epoch"]}')
    model = create_model(model_id, pretrained=(latest_ckpt is None), resume_ckpt=latest_ckpt)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MODEL_LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(
        'cuda', init_scale=(128.0 if model_id == 'segformer_b0' else 65536.0),
        growth_interval=2000,
    )
    start_epoch, best_miou, history = 0, -1.0, []
    if latest_ckpt is not None:
        model.load_state_dict(latest_ckpt['model'])
        optimizer.load_state_dict(latest_ckpt['optimizer'])
        scaler.load_state_dict(latest_ckpt['scaler'])
        start_epoch = int(latest_ckpt['epoch'])
        best_miou = float(latest_ckpt.get('best_miou', -1))
        history = list(latest_ckpt['history'])
        if 'loader_rng_state' in latest_ckpt:
            loader_generator.set_state(latest_ckpt['loader_rng_state'])
        if best_ckpt is not None:
            best_miou = max(best_miou, float(best_ckpt['val_miou']))
        else:
            print('WARNING: latest exists without best; recovering best when next epoch completes.')
            best_miou = -1.0
        print(f'Resuming {model_id}: Epoch {start_epoch} -> {TARGET_EPOCHS}')
    else:
        print(f'Starting NEW {model_id} training: Epoch 1/{TARGET_EPOCHS}')
    for epoch in range(start_epoch + 1, TARGET_EPOCHS + 1):
        print(f'\n========== {model_id} EPOCH {epoch}/{TARGET_EPOCHS} ==========')
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        train_loss, skipped = train_one_epoch(model, model_id, optimizer, scaler, epoch)
        val_loss, val_miou, class_ious = evaluate(model, model_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        is_best = val_miou > best_miou
        if is_best:
            best_miou = val_miou
            saved_best = {
                'model': model.state_dict(), 'epoch': epoch,
                'val_miou': val_miou, 'class_ious': class_ious,
                'dataset_signature': DATASET_SIGNATURE, 'num_classes': NUM_CLASSES,
            }
            if model_id == 'segformer_b0':
                saved_best.update(model_id=model_id, config=model.config.to_dict())
            if model_id == 'deeplabv3_resnet50':
                saved_best['model_name'] = model_id
            save_checkpoint(best_path, saved_best)
            pd.DataFrame({
                'Class ID': range(NUM_CLASSES), 'Class Name': class_names,
                'IoU (%)': [100 * x for x in class_ious]
            }).to_csv(class_iou_path, index=False)
        history.append({
            'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
            'val_miou': val_miou, 'best_miou': best_miou,
            'peak_vram_gb': peak_vram, 'elapsed_seconds': elapsed,
            'amp_skipped_steps': skipped,
        })
        saved_latest = {
            'epoch': epoch, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
            'best_miou': best_miou, 'history': history,
            'dataset_signature': DATASET_SIGNATURE,
            'loader_rng_state': loader_generator.get_state(),
        }
        if model_id == 'segformer_b0':
            saved_latest.update(model_id=model_id, config=model.config.to_dict())
        if model_id == 'deeplabv3_resnet50':
            saved_latest['model_name'] = model_id
        save_checkpoint(latest_path, saved_latest)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
        print(f'Val mIoU: {100*val_miou:.2f}% | Best: {100*best_miou:.2f}%')
        print(f'Peak GPU VRAM: {peak_vram:.2f} GB | AMP skipped: {skipped} | {elapsed:.1f}s')
    print(f'\nFinished {model_id}: {max(TARGET_EPOCHS, start_epoch)} complete epoch(s).')
    del model, optimizer, scaler
    gc.collect()
    torch.cuda.empty_cache()

if MODEL_TO_RUN != 'none':
    train_selected(MODEL_TO_RUN)
else:
    print('Training disabled: data preparation and saved-results review only.')

# ==================== 8. SAVED REPORTS ======================
print('\n========== SAVED CHECKPOINT REPORT ==========')
comparison = []
for model_id in MODEL_IDS:
    path = ckpt_path(model_id, 'best')
    if not path.is_file():
        print(f'{model_id}: no best checkpoint found in {CHECKPOINT_DIR}')
        continue
    ckpt = read_checkpoint(path)
    per_class = ckpt.get('class_ious')
    if per_class is not None and len(per_class) == NUM_CLASSES:
        pd.DataFrame({
            'Class ID': range(NUM_CLASSES),
            'Class Name': class_names,
            'IoU (%)': [100 * x for x in per_class]
        }).to_csv(RESULTS_DIR / f'{model_id}_per_class_iou.csv', index=False)
    row = {'model': model_id, 'best_epoch': int(ckpt['epoch']),
           'validation_miou_percent': 100 * float(ckpt['val_miou'])}
    comparison.append(row)
    print(f'{model_id}: Epoch {row["best_epoch"]}, mIoU {row["validation_miou_percent"]:.2f}%')
    history_path = RESULTS_DIR / f'{model_id}_history.csv'
    if history_path.is_file():
        df = pd.read_csv(history_path)
        if {'epoch', 'train_loss', 'val_loss', 'val_miou'}.issubset(df.columns):
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
            axes[0].plot(df['epoch'], df['train_loss'], label='Training')
            axes[0].plot(df['epoch'], df['val_loss'], label='Validation')
            axes[0].legend(); axes[0].set_title(f'{model_id} — Loss')
            axes[1].plot(df['epoch'], 100 * df['val_miou'])
            axes[1].set_title(f'{model_id} — Validation mIoU (%)')
            for ax in axes:
                ax.set_xlabel('Epoch'); ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / f'{model_id}_training_curves.png', dpi=160)
            plt.show(); plt.close(fig)

if comparison:
    pd.DataFrame(comparison).to_csv(RESULTS_DIR / 'models_checkpoint_summary.csv', index=False)
    if SHOW_SAVED_COMPARISON:
        print(pd.DataFrame(comparison).to_string(index=False))

# =================== 9. VISUAL INFERENCE ====================
if SHOW_PREDICTION and comparison:
    chosen_id = MODEL_TO_RUN if MODEL_TO_RUN != 'none' and ckpt_path(MODEL_TO_RUN, 'best').is_file() else comparison[-1]['model']
    best_path = ckpt_path(chosen_id, 'best')
    best_ckpt = read_checkpoint(best_path)
    predict_model = create_model(chosen_id, pretrained=False, resume_ckpt=best_ckpt)
    predict_model.load_state_dict(best_ckpt['model'])
    predict_model.eval()
    img_tensor, gt_tensor = val_dataset[0]
    with torch.inference_mode():
        x = img_tensor.unsqueeze(0).to(DEVICE)
        logits = get_logits(predict_model, chosen_id, x, gt_tensor.shape)
        prediction = logits.argmax(dim=1)[0].cpu().numpy()
    rgb = np.clip(img_tensor.permute(1, 2, 0).numpy() *
                  np.array([0.229, 0.224, 0.225]) +
                  np.array([0.485, 0.456, 0.406]), 0, 1)
    mask = gt_tensor.numpy()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, pic, title in zip(axes, (rgb, colorize(mask), colorize(prediction)),
                              ('Validation RGB', 'Ground Truth', f'{chosen_id} Prediction')):
        ax.imshow(pic); ax.set_title(title); ax.axis('off')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f'{chosen_id}_prediction_example.png', dpi=160)
    plt.show(); plt.close(fig)
    del predict_model, logits
    gc.collect(); torch.cuda.empty_cache()

print('\nUrbanParse unified pipeline complete.')
print('Data:', DATA_DIR)
print('Checkpoints:', CHECKPOINT_DIR)
print('Results:', RESULTS_DIR)
