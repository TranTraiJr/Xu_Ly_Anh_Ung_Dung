"""Build figures for the report from saved results.

    python scripts/make_figures.py --methods input he clahe lime zerodce ours+dn
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.datasets import list_images, read_rgb  # noqa: E402


def comparison_grid(img_root, methods, gt_dir, names, out_path):
    cols = methods + (["GT"] if gt_dir else [])
    fig, axes = plt.subplots(len(names), len(cols), figsize=(2.6 * len(cols), 2.0 * len(names)), squeeze=False)
    for r, n in enumerate(names):
        for c, m in enumerate(cols):
            p = os.path.join(gt_dir, n) if m == "GT" else os.path.join(img_root, m, n)
            ax = axes[r, c]
            ax.imshow(read_rgb(p))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(m, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("saved", out_path)


def training_curves(ckpt_dir, runs, out_path):
    """Loss and validation curves; works with epoch logs (Zero-DCE) and
    iteration logs (Retinex U-Net)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    for run in runs:
        p = os.path.join(ckpt_dir, run, "log.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        x = "iter" if "iter" in df else "epoch"
        axes[0].plot(df[x], df["loss"], label=run)
        axes[1].plot(df[x], df["val_psnr"], label=run)
        if "val_lpips" in df:
            axes[2].plot(df[x], df["val_lpips"], label=run)
        axes[0].set_xlabel(x), axes[1].set_xlabel(x), axes[2].set_xlabel(x)
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation PSNR (dB)")
    axes[2].set_title("Validation LPIPS")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("saved", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--img_root", default="results/images/LOL-test")
    ap.add_argument("--gt_dir", default="data/LOL/eval15/high")
    ap.add_argument("--names", nargs="*", default=None, help="image file names, default first 4")
    ap.add_argument("--runs", nargs="*", default=["zerodce", "ours"])
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--fig_name", default="comparison.png")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    gt_dir = args.gt_dir or None
    src = gt_dir or os.path.join(args.img_root, args.methods[0])
    names = args.names or [os.path.basename(p) for p in list_images(src)[:4]]
    comparison_grid(args.img_root, args.methods, gt_dir, names, os.path.join(args.out, args.fig_name))
    if args.runs:
        training_curves("checkpoints", args.runs, os.path.join(args.out, "training_curves.png"))


if __name__ == "__main__":
    main()
