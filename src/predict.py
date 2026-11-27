"""
Predict on one image or a whole folder.

    python -m src.predict --input path/to/image.jpg
    python -m src.predict --input path/to/folder --save-annotated
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config
from .model import load_checkpoint, get_device
from .preprocessing import load_image, preprocess_bgr, to_tensor_array

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def predict_bgr(model, bgr, device, img_size):
    x = torch.from_numpy(to_tensor_array(preprocess_bgr(bgr, size=img_size))).unsqueeze(0).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def draw_label(bgr, text, distracted):
    color = (0, 0, 255) if distracted else (0, 160, 0)
    out = bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), color, -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--checkpoint", default=str(config.OUTPUT_DIR / "best_model.pt"))
    ap.add_argument("--save-annotated", action="store_true")
    args = ap.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    src = Path(args.input)
    files = [p for p in sorted(src.iterdir()) if p.suffix.lower() in IMG_EXTS] if src.is_dir() else [src]
    out_dir = config.OUTPUT_DIR / "predictions"
    if args.save_annotated:
        out_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        bgr = load_image(f)
        probs = predict_bgr(model, bgr, device, ckpt["img_size"])
        top = np.argsort(probs)[::-1][:3]
        print(f"\n{f.name}")
        for i in top:
            code = config.CLASS_CODES[i]
            print(f"  {code} {config.CLASS_NAMES[code]:<32s} {probs[i] * 100:5.1f}%")
        if args.save_annotated:
            best = top[0]
            text = f"{config.CLASS_NAMES[config.CLASS_CODES[best]]} ({probs[best] * 100:.0f}%)"
            cv2.imwrite(str(out_dir / f.name), draw_label(bgr, text, best != config.SAFE_CLASS_INDEX))


if __name__ == "__main__":
    main()
