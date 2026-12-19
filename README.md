# Low-Light Image Enhancement Benchmark: Classical Methods on LOL

This is a research project I am working on to learn low-light image enhancement and restoration. I benchmarked classical OpenCV methods on paired low-light images from the LOL dataset, looking at image quality, speed and visual failure cases.


## What I wanted to find out

1. How do classical enhancement methods compare in image quality (PSNR, SSIM) and in speed?
2. Do the metrics agree with what the enhanced images look like?
3. Does denoising before enhancement help (quality vs speed)?

## Methods

| Method | Description |
|---|---|
| Input (dark) | baseline, no enhancement |
| Gamma correction | brightens with a power curve (gamma 2.2) |
| Histogram equalisation | spreads intensities over the full range (luminance channel) |
| CLAHE | histogram equalisation on small tiles with a contrast limit |
| Multi-scale Retinex | removes the estimated illumination at several blur scales |
| Denoise + CLAHE | non-local-means denoising, then CLAHE (tests question 3) |

## Metrics

- With a reference image: PSNR, SSIM
- Without a reference: mean brightness, contrast, entropy
- Cost: time per image (ms)

## Results

Benchmark on the LOL test set (eval15): 15 image pairs of 400x600 pixels. The methods use fixed default parameters (gamma 2.2, CLAHE clip limit 3.0 with 8x8 tiles, denoising strength 10). Values are means over the 15 images; times were measured on my CPU.

| Method | PSNR (dB) | SSIM | Brightness | Entropy | Time (ms) |
|---|---|---|---|---|---|
| Histogram Eq. | 14.24 | 0.425 | 130.8 | 4.74 | 2.07 |
| Gamma | 13.23 | 0.590 | 62.8 | 6.13 | 1.08 |
| Multi-scale Retinex | 12.62 | 0.477 | 168.4 | 7.31 | 1081.3 |
| CLAHE | 9.65 | 0.400 | 34.9 | 5.79 | 10.9 |
| Denoise + CLAHE | 9.25 | 0.354 | 31.2 | 5.64 | 1290.7 |
| Input (dark) | 7.77 | 0.191 | 15.2 | 4.76 | - |

The full table with standard deviations is in `results/summary.md`, and per-image values are in `results/per_image.csv`. Times change a little from run to run on my computer (in an earlier run Retinex took about 790 ms and gamma about 0.9 ms), so the speed ratios below are only approximate.

### What I see in the numbers

- On average, all methods improve PSNR and SSIM compared with the dark input. Looking image by image, this is not always true: histogram equalisation improved PSNR on 12 of the 15 images and Retinex on only 10 of 15 (the other methods improved it on all 15). SSIM improved on at least 13 of 15 images for every method.
- Histogram equalisation has the highest mean PSNR and gamma correction has the highest mean SSIM and is the fastest enhancement method, so PSNR and SSIM do not agree on one best method. Histogram equalisation had a higher PSNR than gamma on 9 of 15 images, while gamma had a higher SSIM on 12 of 15 images.
- Multi-scale Retinex gives the highest entropy and strong contrast, but it makes the images very bright (mean brightness 168) and is about 1,000 times slower than gamma correction.
- With default settings, CLAHE brightens these very dark images only a little (mean brightness 34.9).
- In this setting, denoising before CLAHE did not help: its PSNR was lower than plain CLAHE on all 15 images, and it was about 120 times slower. This is one parameter setting only, so I do not conclude that denoising never helps.
- With only 15 test images and a large spread (PSNR standard deviation of 3 to 4 dB), the differences between close methods may not be significant.

### What I see in the images

In the three sample images (bookshelf, kitchen corner, wardrobe):

- **Gamma** gives a natural-looking brightening with colours that stay close to the ground truth, but the results look a bit dull and grey, and some dark areas remain dark.
- **Histogram equalisation** produces very strong contrast and clearly amplifies noise (grainy surfaces in the kitchen and wardrobe images), and the colours look washed out or grey. Bright areas in the wardrobe image become over-exposed. This is the method with the highest PSNR, yet visually it looks the least natural.
- **CLAHE** and **Denoise + CLAHE** barely brighten these very dark images, so most details stay hard to see. The denoised version looks smoother but not any brighter.
- **Multi-scale Retinex** gives the brightest and most colourful results, closest to the ground truth in visibility. However, it adds a pink or white colour cast, washes out light areas, and shows visible noise on the clothes in the wardrobe image.
- The metrics and my visual impression do not fully agree. For example, histogram equalisation has the best PSNR but noisy, unnatural results, while Retinex looks closer to the ground truth in some images but scores lower. This suggests PSNR alone is not enough to judge enhancement quality.

![Quality comparison](results/quality_comparison.png)
![Quality vs speed](results/quality_vs_speed.png)
![PSNR distribution](results/psnr_boxplot.png)
![Qualitative samples](results/qualitative_samples.png)

### Limitations

- Parameters were not tuned. Any tuning should be done on the training pairs (our485), not on the test set.
- Only one dataset and 15 test images.
- Only classical methods are included in this repository.

## How to run

You need Python 3.10 or newer.

**Get the code**

```powershell
git clone https://github.com/rehan-mmk/lowlight-enhancement-benchmark.git
cd lowlight-enhancement-benchmark
```

**1. Set up (Windows PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Mac/Linux: `python3 -m venv .venv` and `source .venv/bin/activate`.

**2. Check that everything works (no dataset needed)**

```powershell
pytest -q
python -m src.synthetic data/synthetic
python -m src.benchmark --data-dir data/synthetic --out results_test
```

This uses generated images only, so the numbers are not meaningful. It just proves the pipeline runs. Delete `results_test` and `data/synthetic` afterwards.

**3. Run on the real data**

The LOL dataset is already included in this repo in the `data/LOL` folder (see the Data section below), so there is nothing to download:

```
data/LOL/our485/low/   data/LOL/our485/high/    (485 training pairs)
data/LOL/eval15/low/   data/LOL/eval15/high/    (15 test pairs)
```

Run:

```powershell
python -m src.benchmark --data-dir data/LOL/eval15 --out results
```

This saves `summary.csv`, `summary.md`, `per_image.csv`, plots (`quality_comparison.png`, `quality_vs_speed.png`, `psnr_boxplot.png`) and `qualitative_samples.png` in `results/`.

## Project structure

```
src/data.py            loading image pairs
src/classical.py       OpenCV methods
src/metrics.py         PSNR, SSIM and simple image statistics
src/methods.py         collects the methods in one dictionary
src/benchmark.py       runs all methods, saves tables and plots
src/synthetic.py       fake data for testing the code
tests/                 unit tests
results/               tables and plots
data/LOL/              LOL dataset (low-light / normal-light image pairs)
```

## Next steps

- Tune the classical parameters on the training pairs and re-test on eval15
- Test on other datasets to study how well the results generalise
- Check the denoising result with other denoising strengths

## Data

This repo includes a copy of the LOL (LOw-Light) dataset in `data/LOL`, so the code runs without any download. I did not create this dataset. It was collected by Chen Wei, Wenjing Wang, Wenhan Yang and Jiaying Liu and published in the paper below. The original source and download links are on the authors' project page: https://daooshee.github.io/BMVC2018website

The authors' page does not state a licence. The data is included here only for research and learning, and all credit belongs to the authors. If you use it, please cite their paper. If the authors ask me to remove it, I will. The MIT licence of this repository covers my code only, not the dataset.

## References

- Wei, Wang, Yang, Liu. Deep Retinex Decomposition for Low-Light Enhancement. BMVC 2018. (LOL dataset)
