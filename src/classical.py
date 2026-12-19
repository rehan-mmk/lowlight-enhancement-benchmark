"""Classical (non-learning) low-light enhancement methods built with OpenCV.

All functions take and return BGR uint8 images.
"""
from __future__ import annotations

import cv2
import numpy as np


def identity(img):
    """No enhancement (baseline: the dark input itself)."""
    return img.copy()


def gamma_correction(img, gamma=2.2):
    """Brighten with a power curve: out = in^(1/gamma)."""
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def hist_equalization(img):
    """Global histogram equalisation on the luminance channel."""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def clahe(img, clip_limit=3.0, tile=8):
    """Contrast Limited Adaptive Histogram Equalisation on the L channel of LAB."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    c = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[..., 0] = c.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _percentile_stretch(x, low=1, high=99):
    lo, hi = np.percentile(x, (low, high))
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def multiscale_retinex(img, sigmas=(15, 80, 250)):
    """Multi-scale Retinex: log(image) - log(blurred image), averaged over scales."""
    f = img.astype(np.float32) + 1.0
    out = np.zeros_like(f)
    for s in sigmas:
        blur = cv2.GaussianBlur(f, (0, 0), s)
        out += np.log(f) - np.log(blur)
    out /= len(sigmas)
    res = np.empty_like(out)
    for c in range(3):
        res[..., c] = _percentile_stretch(out[..., c])
    return (res * 255).astype(np.uint8)


def denoise_then_clahe(img, strength=10):
    """Non-local-means denoising followed by CLAHE (tests 'denoise before enhance')."""
    den = cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)
    return clahe(den)


CLASSICAL_METHODS = {
    "Input (dark)": identity,
    "Gamma": gamma_correction,
    "Histogram Eq.": hist_equalization,
    "CLAHE": clahe,
    "Multi-scale Retinex": multiscale_retinex,
    "Denoise + CLAHE": denoise_then_clahe,
}
