"""GT-mean PSNR from images saved by evaluate.py --save_images.

    python scripts/gt_mean.py --images results/images/LOL-test --gt data/LOL/eval15/high
    python scripts/gt_mean.py --images results/images/LOLv2_real-test --gt data/LOLv2_real/test/high
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.datasets import list_images, read_rgb  # noqa: E402
from src.metrics import psnr_gt_mean  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with one sub-folder per method")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--methods", nargs="*", default=None)
    args = ap.parse_args()
    methods = args.methods or sorted(os.listdir(args.images))
    for m in methods:
        files = list_images(os.path.join(args.images, m))
        if not files:
            continue
        v = [psnr_gt_mean(read_rgb(f), read_rgb(os.path.join(args.gt, os.path.basename(f)))) for f in files]
        print(f"{m:20s} {np.mean(v):6.2f}  ({len(v)} images)")


if __name__ == "__main__":
    main()
