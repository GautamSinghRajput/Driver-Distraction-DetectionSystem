"""
Dataset loading and splitting.

Expected folder layout:
    data/train/c0/*.jpg
    data/train/c1/*.jpg
    ...
    data/train/c9/*.jpg

Optional: data/driver_imgs_list.csv (comes with the State Farm dataset) with columns
    subject, classname, img
If it exists we split BY DRIVER, so the same person never appears in both train and
test. That gives an honest accuracy. Without it we use a stratified random split.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # the SVM baseline works without PyTorch
    torch, Dataset = None, object
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import config
from .preprocessing import load_image, preprocess_bgr, augment, to_tensor_array

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_samples(data_dir=config.DATA_DIR, driver_csv=config.DRIVER_CSV):
    """Return a list of dicts: {path, label, subject}."""
    data_dir = Path(data_dir)
    subject_map = {}
    if Path(driver_csv).exists():
        df = pd.read_csv(driver_csv)
        subject_map = {(r.classname, r.img): r.subject for r in df.itertuples()}

    samples = []
    for label, code in enumerate(config.CLASS_CODES):
        folder = data_dir / code
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                samples.append({
                    "path": str(p),
                    "label": label,
                    "subject": subject_map.get((code, p.name)),
                })
    if not samples:
        raise RuntimeError(
            f"No images found in {data_dir}. Put the dataset in data/train/c0..c9 "
            f"or run:  python -m src.make_dummy_data"
        )
    return samples


def split_samples(samples, val_ratio=config.VAL_RATIO, test_ratio=config.TEST_RATIO, seed=config.SEED):
    """Split into train / val / test. Uses driver-wise split when subjects are known."""
    idx = np.arange(len(samples))
    labels = np.array([s["label"] for s in samples])
    subjects = [s["subject"] for s in samples]

    if all(s is not None for s in subjects):
        groups = np.array(subjects)
        gss = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
        trainval, test = next(gss.split(idx, labels, groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=val_ratio / (1 - test_ratio), random_state=seed)
        tr, va = next(gss2.split(trainval, labels[trainval], groups[trainval]))
        train, val = trainval[tr], trainval[va]
        mode = "driver-wise"
    else:
        trainval, test = train_test_split(idx, test_size=test_ratio, stratify=labels, random_state=seed)
        train, val = train_test_split(
            trainval, test_size=val_ratio / (1 - test_ratio), stratify=labels[trainval], random_state=seed
        )
        mode = "stratified-random"

    pick = lambda ids: [samples[i] for i in ids]
    return {"mode": mode, "train": pick(train), "val": pick(val), "test": pick(test)}


def save_splits(splits, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f, indent=1)


def load_splits(path):
    with open(path) as f:
        return json.load(f)


class DriverDataset(Dataset):
    def __init__(self, samples, train=False, img_size=config.IMG_SIZE):
        self.samples = samples
        self.train = train
        self.img_size = img_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = preprocess_bgr(load_image(s["path"]), size=self.img_size)
        if self.train:
            img = augment(img)
        x = torch.from_numpy(to_tensor_array(img))
        return x, s["label"]
