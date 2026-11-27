"""
Real-time driver monitoring from a webcam or a video file.

    python -m src.realtime                       # default webcam (index 0)
    python -m src.realtime --source video.mp4
    python -m src.realtime --source video.mp4 --output outputs/result.mp4 --no-display

How it works:
  * every frame -> preprocessing -> network -> class probabilities
  * probabilities are averaged over the last N frames (smoothing, avoids flicker)
  * if the driver is "not safe" for several frames in a row, a red ALERT banner appears
Press  q  to quit.
"""
import argparse
from collections import deque

import cv2
import numpy as np

from . import config
from .model import load_checkpoint, get_device
from .predict import predict_bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 for webcam, or path to a video file")
    ap.add_argument("--checkpoint", default=str(config.OUTPUT_DIR / "best_model.pt"))
    ap.add_argument("--smooth", type=int, default=5, help="frames to average")
    ap.add_argument("--alert-frames", type=int, default=8, help="distracted frames in a row before ALERT")
    ap.add_argument("--threshold", type=float, default=0.5, help="min confidence to trust a distracted label")
    ap.add_argument("--output", default="", help="optional path to save the annotated video")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    writer = None
    if args.output:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    history = deque(maxlen=args.smooth)
    streak = 0
    tick = cv2.getTickCount()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        history.append(predict_bgr(model, frame, device, ckpt["img_size"]))
        probs = np.mean(history, axis=0)
        best = int(probs.argmax())
        distracted = best != config.SAFE_CLASS_INDEX and probs[best] >= args.threshold
        streak = streak + 1 if distracted else 0

        code = config.CLASS_CODES[best]
        label = f"{config.CLASS_NAMES[code]} ({probs[best] * 100:.0f}%)"
        color = (0, 0, 255) if distracted else (0, 160, 0)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), color, -1)
        cv2.putText(frame, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        now = cv2.getTickCount()
        fps = cv2.getTickFrequency() / max(now - tick, 1)
        tick = now
        cv2.putText(frame, f"FPS {fps:.0f}", (8, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        if streak >= args.alert_frames:
            cv2.putText(frame, "ALERT: EYES ON THE ROAD!", (10, frame.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)

        if writer:
            writer.write(frame)
        if not args.no_display:
            cv2.imshow("Driver Distraction Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
