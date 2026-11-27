"""
Creates a SMALL FAKE dataset so you can test that the whole pipeline runs
(training, evaluation, prediction) BEFORE you download the real dataset.

    python -m src.make_dummy_data --per-class 40

The pictures are simple drawings (a "driver" with different hand/object positions).
Accuracy on this data means nothing for your report - use the real dataset for that.
"""
import argparse
import csv

import cv2
import numpy as np

from . import config


def draw_sample(code, rng, subject_shift):
    img = np.full((240, 320, 3), 60 + subject_shift, np.uint8)
    cv2.rectangle(img, (0, 170), (320, 240), (40, 40, 40), -1)                      # seat / door
    cv2.circle(img, (160, 90), 32, (150, 170, 210), -1)                             # head
    cv2.rectangle(img, (125, 125), (195, 215), (90, 90, 140), -1)                   # body
    cv2.circle(img, (160, 215), 40, (20, 20, 20), 3)                                # steering wheel

    # class-specific hand / object positions (rough and cartoonish, on purpose)
    k = int(code[1])
    pos = {
        0: [((110, 200), (210, 200))],
        1: [((110, 200), (215, 160))], 2: [((110, 200), (200, 70))],
        3: [((105, 160), (210, 200))], 4: [((120, 70), (210, 200))],
        5: [((110, 200), (250, 140))], 6: [((110, 200), (190, 100))],
        7: [((60, 120), (260, 120))], 8: [((160, 60), (210, 200))],
        9: [((110, 200), (210, 200))],
    }[k]
    for (lx, ly), (rx, ry) in pos:
        cv2.circle(img, (lx, ly), 14, (120, 150, 220), -1)
        cv2.circle(img, (rx, ry), 14, (120, 150, 220), -1)
    obj_color = [(0, 0, 0), (200, 200, 0), (0, 0, 220), (200, 200, 0), (0, 0, 220),
                 (0, 160, 255), (0, 200, 0), (180, 0, 180), (255, 120, 0), (0, 0, 0)][k]
    if k not in (0, 9, 7):
        cv2.rectangle(img, (pos[0][1][0] - 8, pos[0][1][1] - 12), (pos[0][1][0] + 8, pos[0][1][1] + 12), obj_color, -1)
    if k == 9:
        cv2.circle(img, (260, 90), 24, (170, 140, 120), -1)                         # passenger head

    jitter = rng.integers(-8, 8, 2)
    M = np.float32([[1, 0, jitter[0]], [0, 1, jitter[1]]])
    img = cv2.warpAffine(img, M, (320, 240), borderMode=cv2.BORDER_REFLECT)
    noise = rng.normal(0, 8, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--subjects", type=int, default=8, help="fake driver count (tests driver-wise split)")
    args = ap.parse_args()

    rng = np.random.default_rng(config.SEED)
    rows = []
    for code in config.CLASS_CODES:
        folder = config.DATA_DIR / code
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            subj = f"p{(i % args.subjects) + 1:03d}"
            name = f"img_{i:05d}.jpg"
            cv2.imwrite(str(folder / name), draw_sample(code, rng, (i % args.subjects) * 3))
            rows.append((subj, code, name))

    with open(config.DRIVER_CSV, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["subject", "classname", "img"])
        w.writerows(rows)
    print(f"Created {len(rows)} fake images in {config.DATA_DIR}")


if __name__ == "__main__":
    main()
