import numpy as np
import pytest

from src import metrics
from src.benchmark import run
from src.classical import CLASSICAL_METHODS, clahe, gamma_correction, hist_equalization
from src.data import list_pairs
from src.synthetic import make_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("synth"), n=4, seed=1)


def _dark_image():
    rng = np.random.default_rng(0)
    return (rng.random((60, 80, 3)) * 40).astype(np.uint8)


def test_methods_keep_shape_and_dtype():
    img = _dark_image()
    for name, fn in CLASSICAL_METHODS.items():
        out = fn(img)
        assert out.shape == img.shape and out.dtype == np.uint8, name


def test_brightening_methods_increase_brightness():
    img = _dark_image()
    base = metrics.mean_brightness(img)
    for fn in (gamma_correction, hist_equalization, clahe):
        assert metrics.mean_brightness(fn(img)) > base


def test_metrics_sanity():
    rng = np.random.default_rng(1)
    target = (rng.random((50, 50, 3)) * 255).astype(np.uint8)
    close = np.clip(target.astype(int) + 5, 0, 255).astype(np.uint8)
    far = np.clip(target.astype(int) + 60, 0, 255).astype(np.uint8)
    assert metrics.psnr(close, target) > metrics.psnr(far, target)
    assert 0 <= metrics.ssim(far, target) <= 1
    assert metrics.entropy(np.full((20, 20, 3), 7, np.uint8)) == 0.0


def test_list_pairs(dataset):
    assert len(list_pairs(dataset)) == 4


def test_benchmark_end_to_end(dataset, tmp_path):
    df, summary = run(dataset, tmp_path, max_images=3, n_samples=2)
    assert set(df["method"]) == set(CLASSICAL_METHODS)
    for f in ["per_image.csv", "summary.csv", "summary.md", "quality_comparison.png",
              "quality_vs_speed.png", "psnr_boxplot.png", "qualitative_samples.png"]:
        assert (tmp_path / f).exists(), f
    assert np.isfinite(df[["psnr", "ssim", "time_ms"]].to_numpy()).all()
