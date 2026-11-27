"""
Train the deep-learning classifier.

Examples:
    python -m src.train                                   # defaults (MobileNetV2)
    python -m src.train --model resnet18 --epochs 15
    python -m src.train --model simple_cnn --epochs 10    # no pretrained weights needed
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .dataset import DriverDataset, load_samples, split_samples, save_splits
from .model import build_model, backbone_params, get_device


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False, desc="train" if train else "val  "):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--model", default="mobilenet_v2", choices=["mobilenet_v2", "resnet18", "simple_cnn"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--freeze-epochs", type=int, default=2,
                    help="train only the last layer for this many epochs first (pretrained models)")
    ap.add_argument("--patience", type=int, default=5, help="early-stopping patience (epochs)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-per-class", type=int, default=0, help="limit images per class (quick tests)")
    args = ap.parse_args()

    set_seed(config.SEED)
    config.OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    device = get_device()
    print(f"Device: {device}")

    samples = load_samples(args.data_dir)
    if args.max_per_class:
        kept, counts = [], {}
        for s in samples:
            counts[s["label"]] = counts.get(s["label"], 0) + 1
            if counts[s["label"]] <= args.max_per_class:
                kept.append(s)
        samples = kept
    splits = split_samples(samples)
    save_splits(splits, config.OUTPUT_DIR / "splits.json")
    print(f"Split mode: {splits['mode']} | train {len(splits['train'])} | "
          f"val {len(splits['val'])} | test {len(splits['test'])}")

    mk = lambda key, train, shuffle: DataLoader(
        DriverDataset(splits[key], train=train, img_size=args.img_size),
        batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    train_dl, val_dl = mk("train", True, True), mk("val", False, False)

    model = build_model(args.model, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    pretrained = args.model != "simple_cnn"
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, bad_epochs = 0.0, 0
    ckpt_path = config.OUTPUT_DIR / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        # Stage 1: only the new final layer learns. Stage 2: the whole network learns.
        freeze = pretrained and epoch <= args.freeze_epochs
        for p in backbone_params(model, args.model):
            p.requires_grad = not freeze

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, criterion, device)
        scheduler.step()

        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.0f}s"
              f"{' (backbone frozen)' if freeze else ''}")

        if va_acc > best_acc:
            best_acc, bad_epochs = va_acc, 0
            torch.save({
                "model_state": model.state_dict(),
                "model_name": args.model,
                "img_size": args.img_size,
                "class_codes": config.CLASS_CODES,
                "val_acc": va_acc,
            }, ckpt_path)
            print(f"  saved best model (val acc {va_acc:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping.")
                break

    with open(config.OUTPUT_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history["train_loss"], label="train"); ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["train_acc"], label="train"); ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "training_curves.png", dpi=150)
    print(f"Done. Best val acc {best_acc:.4f}. Model: {ckpt_path}")


if __name__ == "__main__":
    main()
