"""
Image preprocessing with OpenCV.

Steps (in order):
  1. Resize to a fixed size            -> network needs same-size inputs
  2. Gaussian blur (light denoising)   -> removes sensor noise
  3. CLAHE on the L channel of LAB     -> fixes uneven lighting (day / night / shadows)
     CLAHE = Contrast Limited Adaptive Histogram Equalization
  4. BGR -> RGB                        -> OpenCV loads BGR, PyTorch models expect RGB
  5. Scale to 0-1 and normalise with ImageNet mean / std

NOTE: We never flip images horizontally in augmentation, because flipping would
turn "texting - right hand" into "texting - left hand" and corrupt the labels.
"""
import cv2
import numpy as np

from .config import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD


def load_image(path):
    """Read an image from disk as a BGR uint8 array. Raises if the file is unreadable."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def apply_clahe(bgr, clip_limit=2.0, tile_grid=(8, 8)):
    """Contrast Limited Adaptive Histogram Equalization on the lightness channel."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def preprocess_bgr(bgr, size=IMG_SIZE, denoise=True, equalize=True):
    """Resize + denoise + CLAHE. Returns a BGR uint8 image of shape (size, size, 3)."""
    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    if denoise:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if equalize:
        img = apply_clahe(img)
    return img


def to_tensor_array(bgr):
    """BGR uint8 (H, W, 3) -> normalised float32 array (3, H, W) in RGB order."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Augmentation (used only on the training set)
# --------------------------------------------------------------------------- #
def augment(bgr, rng=None):
    """
    Random small rotation + shift + zoom, brightness/contrast jitter, and light noise.
    No horizontal flip (see note at top of file).
    """
    rng = rng or np.random
    h, w = bgr.shape[:2]

    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.06, 0.06) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    alpha = rng.uniform(0.8, 1.2)   # contrast
    beta = rng.uniform(-20, 20)     # brightness
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    if rng.rand() < 0.3:
        noise = rng.normal(0, 6, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out
