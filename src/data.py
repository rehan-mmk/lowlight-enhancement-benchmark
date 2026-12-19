"""Loading paired low-light / normal-light images.

Expected folder layout (this is how the LOL dataset is organised):

    some_folder/
        low/    1.png 2.png ...
        high/   1.png 2.png ...   (same file names as in low/)
"""
from __future__ import annotations

from pathlib import Path

import cv2

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def list_pairs(data_dir, max_images=None):
    """Return a list of (low_path, high_path) with matching file names."""
    root = Path(data_dir)
    low_dir, high_dir = root / "low", root / "high"
    if not low_dir.exists() or not high_dir.exists():
        raise FileNotFoundError(
            f"Expected folders '{low_dir}' and '{high_dir}'. See the README for the data layout."
        )
    pairs = []
    for p in sorted(low_dir.iterdir()):
        if p.suffix.lower() in IMG_EXT and (high_dir / p.name).exists():
            pairs.append((p, high_dir / p.name))
    if not pairs:
        raise FileNotFoundError(f"No matching image pairs found in {root}")
    return pairs[:max_images] if max_images else pairs


def list_images(folder, max_images=None):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    return files[:max_images] if max_images else files


def read_image(path, max_side=None):
    """Read an image as BGR uint8, optionally shrinking so the longer side is max_side."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    if max_side:
        h, w = img.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img
