"""Generate a tiny synthetic paired dataset (low/ and high/ folders).

Only used to test that the pipeline runs without downloading a real dataset.
Results on this data are NOT meaningful for research.

    python -m src.synthetic data/synthetic --n 12
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _make_scene(rng, h=160, w=240):
    base = np.zeros((h, w, 3), np.float32)
    # smooth colour gradient background
    for c in range(3):
        a, b = rng.uniform(60, 200, 2)
        base[..., c] = np.linspace(a, b, w)[None, :] if rng.random() < 0.5 else np.linspace(a, b, h)[:, None]
    img = np.clip(base, 0, 255).astype(np.uint8)
    for _ in range(rng.integers(4, 9)):
        color = tuple(int(x) for x in rng.integers(30, 255, 3))
        if rng.random() < 0.5:
            p1 = (int(rng.integers(0, w - 30)), int(rng.integers(0, h - 30)))
            p2 = (p1[0] + int(rng.integers(20, 80)), p1[1] + int(rng.integers(20, 60)))
            cv2.rectangle(img, p1, p2, color, -1)
        else:
            cv2.circle(img, (int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))),
                       int(rng.integers(10, 40)), color, -1)
    texture = rng.normal(0, 4, img.shape)
    return np.clip(img.astype(np.float32) + texture, 0, 255).astype(np.uint8)


def make_dataset(out_dir, n=12, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "low").mkdir(parents=True, exist_ok=True)
    (out / "high").mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        high = _make_scene(rng)
        dark = 255.0 * (high.astype(np.float32) / 255.0) ** rng.uniform(2.0, 3.0) * rng.uniform(0.5, 0.9)
        low = np.clip(dark + rng.normal(0, 3, dark.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(out / "high" / f"{i}.png"), high)
        cv2.imwrite(str(out / "low" / f"{i}.png"), low)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="data/synthetic")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    print("Wrote synthetic pairs to", make_dataset(a.out_dir, a.n))
