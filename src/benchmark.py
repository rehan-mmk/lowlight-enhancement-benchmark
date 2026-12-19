"""Run every enhancement method on a paired dataset and save tables and plots.

    python -m src.benchmark --data-dir data/LOL/eval15 --out results
    python -m src.benchmark --data-dir data/synthetic --out results_synth     (pipeline test only)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import metrics
from .data import list_pairs, read_image
from .methods import get_methods


def evaluate(pairs, methods, max_side=None):
    rows = []
    for low_path, high_path in pairs:
        low = read_image(low_path, max_side)
        high = read_image(high_path, max_side)
        for name, fn in methods.items():
            t0 = time.perf_counter()
            out = fn(low)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            row = {
                "image": low_path.name,
                "method": name,
                "psnr": metrics.psnr(out, high),
                "ssim": metrics.ssim(out, high),
                "brightness": metrics.mean_brightness(out),
                "contrast": metrics.contrast(out),
                "entropy": metrics.entropy(out),
                "time_ms": elapsed_ms,
            }
            rows.append(row)
        print(f"  done {low_path.name}")
    return pd.DataFrame(rows)


def summarise(df):
    cols = ["psnr", "ssim", "brightness", "contrast", "entropy", "time_ms"]
    summary = df.groupby("method")[cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return summary.sort_values("psnr_mean", ascending=False)


def _markdown(summary):
    cols = ["method"] + list(summary.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, row in summary.iterrows():
        lines.append("| " + " | ".join([name] + [f"{v:.3f}" for v in row]) + " |")
    return "\n".join(lines) + "\n"


def make_plots(df, out):
    sns.set_theme(style="whitegrid")
    order = list(df.groupby("method")["psnr"].mean().sort_values(ascending=False).index)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=df, x="method", y="psnr", order=order, errorbar="sd", ax=axes[0])
    axes[0].set_title("PSNR (higher is better)")
    sns.barplot(data=df, x="method", y="ssim", order=order, errorbar="sd", ax=axes[1])
    axes[1].set_title("SSIM (higher is better)")
    for ax in axes:
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35)
        plt.setp(ax.get_xticklabels(), ha="right")
    fig.tight_layout()
    fig.savefig(out / "quality_comparison.png", dpi=150)
    plt.close(fig)

    means = df.groupby("method")[["psnr", "time_ms"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=means, x="time_ms", y="psnr", hue="method", s=120, ax=ax)
    ax.set_xscale("log")
    ax.set_xlabel("time per image (ms, log scale)")
    ax.set_ylabel("mean PSNR (dB)")
    ax.set_title("Quality vs speed")
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "quality_vs_speed.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x="method", y="psnr", order=order, ax=ax)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=35)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.set_title("PSNR distribution over images")
    fig.tight_layout()
    fig.savefig(out / "psnr_boxplot.png", dpi=150)
    plt.close(fig)


def save_samples(pairs, methods, out, n=3, max_side=None):
    """Grid figure: dark input, each method, ground truth (for qualitative analysis)."""
    n = min(n, len(pairs))
    names = list(methods)
    fig, axes = plt.subplots(n, len(names) + 1, figsize=(2.6 * (len(names) + 1), 2.1 * n), squeeze=False)
    for r, (low_path, high_path) in enumerate(pairs[:n]):
        low = read_image(low_path, max_side)
        imgs = [methods[m](low) for m in names] + [read_image(high_path, max_side)]
        titles = names + ["Ground truth"]
        for c, (im, title) in enumerate(zip(imgs, titles)):
            axes[r][c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[r][c].axis("off")
            if r == 0:
                axes[r][c].set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "qualitative_samples.png", dpi=150)
    plt.close(fig)


def run(data_dir, out_dir="results", max_images=None, max_side=None, n_samples=3):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = list_pairs(data_dir, max_images)
    methods = get_methods()
    print(f"{len(pairs)} image pairs, {len(methods)} methods")

    df = evaluate(pairs, methods, max_side)
    df.round(4).to_csv(out / "per_image.csv", index=False)
    summary = summarise(df)
    summary.round(4).to_csv(out / "summary.csv")
    (out / "summary.md").write_text(_markdown(summary))
    make_plots(df, out)
    save_samples(pairs, methods, out, n_samples, max_side)
    print("\n" + summary.round(3).to_string())
    print(f"\nSaved tables and plots to {out}/")
    return df, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder that contains low/ and high/")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--max-side", type=int, default=None, help="shrink images so the longer side is this many pixels")
    ap.add_argument("--samples", type=int, default=3, help="rows in the qualitative figure")
    a = ap.parse_args()
    run(a.data_dir, a.out, a.max_images, a.max_side, a.samples)


if __name__ == "__main__":
    main()
