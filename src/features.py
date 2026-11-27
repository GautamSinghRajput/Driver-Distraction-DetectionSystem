"""
Hand-crafted (classical) feature extraction with OpenCV.
Used by the baseline model (src/classical_baseline.py).

Features:
  * HOG  = Histogram of Oriented Gradients  -> shape / edge layout (hands, phone, posture)
  * HSV colour histogram                    -> colour distribution (skin, objects)
  * Edge-density grid (Canny)               -> how much "detail" sits in each region
"""
import cv2
import numpy as np

from .preprocessing import preprocess_bgr

def hog_features(bgr, size=128, cell=16, nbins=9):
    """
    HOG (Histogram of Oriented Gradients) written with OpenCV + NumPy only,
    so it works on every OpenCV version (cv2.HOGDescriptor is missing in some builds).

    Steps: gray image -> Sobel gradients -> magnitude + angle -> 9-bin histogram per
    16x16 cell -> group 2x2 cells into blocks -> L2-normalise each block.
    Output length with the defaults: 7 x 7 blocks x 4 cells x 9 bins = 1764.
    """
    gray = cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180.0                                    # unsigned gradient (0-180 degrees)
    bins = np.minimum((ang / (180.0 / nbins)).astype(np.int32), nbins - 1)

    n = size // cell
    cells = np.zeros((n, n, nbins), dtype=np.float32)
    mag_c = mag.reshape(n, cell, n, cell)
    bin_c = bins.reshape(n, cell, n, cell)
    for b in range(nbins):
        cells[:, :, b] = (mag_c * (bin_c == b)).sum(axis=(1, 3))

    blocks = []
    for r in range(n - 1):
        for c in range(n - 1):
            v = cells[r:r + 2, c:c + 2, :].ravel()
            blocks.append(v / (np.linalg.norm(v) + 1e-6))
    return np.concatenate(blocks).astype(np.float32)


def color_hist_features(bgr, bins=(8, 8, 8)):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def edge_density_features(bgr, grid=(4, 4)):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    h, w = edges.shape
    gh, gw = grid
    feats = []
    for r in range(gh):
        for c in range(gw):
            cell = edges[r * h // gh:(r + 1) * h // gh, c * w // gw:(c + 1) * w // gw]
            feats.append(cell.mean() / 255.0)
    return np.array(feats, dtype=np.float32)


def extract_features(bgr):
    """Full feature vector for one BGR image (preprocessing included)."""
    img = preprocess_bgr(bgr, size=224)
    return np.concatenate([
        hog_features(img),
        color_hist_features(img),
        edge_density_features(img),
    ]).astype(np.float32)
