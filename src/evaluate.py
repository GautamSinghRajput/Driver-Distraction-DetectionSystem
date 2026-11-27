"""
Evaluate the trained deep model on the held-out TEST split (saved by train.py).

Outputs (in outputs/):
    metrics.json, classification_report.txt, confusion_matrix.png, per_class_f1.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, f1_score)
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .dataset import DriverDataset, load_splits
from .model import load_checkpoint, get_device
from .plots import plot_confusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(config.OUTPUT_DIR / "best_model.pt"))
    ap.add_argument("--splits", default=str(config.OUTPUT_DIR / "splits.json"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    splits = load_splits(args.splits)
    dl = DataLoader(DriverDataset(splits["test"], train=False, img_size=ckpt["img_size"]),
                    batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in tqdm(dl, desc="testing"):
            y_pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
            y_true.extend(y.tolist())

    present = sorted(set(y_true) | set(y_pred))
    names = [f"{config.CLASS_CODES[i]} {config.CLASS_NAMES[config.CLASS_CODES[i]]}" for i in range(config.NUM_CLASSES)]
    short = [c for c in config.CLASS_CODES]

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    # Binary view: "distracted" (any class except c0) vs "safe" (c0)
    bt = [int(t != config.SAFE_CLASS_INDEX) for t in y_true]
    bp = [int(t != config.SAFE_CLASS_INDEX) for t in y_pred]
    bin_f1 = f1_score(bt, bp, zero_division=0)
    bin_acc = accuracy_score(bt, bp)

    metrics = {
        "test_samples": len(y_true),
        "accuracy": acc,
        "macro_precision": p, "macro_recall": r, "macro_f1": f1,
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "binary_distracted_vs_safe_accuracy": bin_acc,
        "binary_distracted_f1": bin_f1,
    }
    report = classification_report(y_true, y_pred, labels=list(range(config.NUM_CLASSES)),
                                   target_names=names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)))

    config.OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    with open(config.OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(config.OUTPUT_DIR / "classification_report.txt", "w") as f:
        f.write(report)
    plot_confusion(cm, short, config.OUTPUT_DIR / "confusion_matrix.png")

    per_f1 = f1_score(y_true, y_pred, labels=list(range(config.NUM_CLASSES)), average=None, zero_division=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(short, per_f1); ax.set_ylim(0, 1); ax.set_title("F1-score per class")
    fig.tight_layout(); fig.savefig(config.OUTPUT_DIR / "per_class_f1.png", dpi=150); plt.close(fig)

    print(report)
    print(json.dumps(metrics, indent=2))
    print(f"Saved results in {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
