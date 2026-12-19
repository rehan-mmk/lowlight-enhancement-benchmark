"""Image quality metrics.

Full-reference (need the normal-light image): PSNR, SSIM.
No-reference: mean brightness, contrast, entropy.
All images are BGR uint8.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(pred, target):
    return float(peak_signal_noise_ratio(target, pred, data_range=255))


def ssim(pred, target):
    return float(structural_similarity(target, pred, channel_axis=2, data_range=255))


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def mean_brightness(img):
    return float(_gray(img).mean())


def contrast(img):
    return float(_gray(img).std())


def entropy(img):
    hist = np.bincount(_gray(img).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
