"""Evaluate enhancement methods on the LOL test set (eval15) or on a folder
of unpaired images.

    python evaluate.py --methods input he clahe lime
    python evaluate.py --methods ours --ckpt checkpoints/ours/best.pth --denoise
    python evaluate.py --methods lime ours --ckpt ... --folder data/DICM
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from src.classical import METHODS
from src.datasets import list_images, lol_pairs, read_rgb, save_rgb
from src.denoise import guided_denoise
from src.metrics import LPIPSMetric, brightness_stats, colorfulness, entropy, levels, psnr, ssim
from src.utils import enhance_np, get_device, load_model


def build_fn(method, args, device):
    if method == "input":
        return lambda x: x
    if method in METHODS:
        return METHODS[method]
    # learned model: method name is just a label, weights from --ckpt
    ckpt = args.ckpt[args.methods_learned.index(method)]
    model = load_model(ckpt, device)
    return lambda x: enhance_np(model, x, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ckpt", nargs="*", default=[], help="one checkpoint per learned method, in order")
    ap.add_argument("--data_root", default="data/LOL")
    ap.add_argument("--split", default="test")
    ap.add_argument("--folder", default=None, help="unpaired images, no-reference metrics only")
    ap.add_argument("--denoise", action="store_true", help="apply illumination-guided NLM after enhancement")
    ap.add_argument("--denoise_uniform", action="store_true", help="plain NLM on whole image (ablation)")
    ap.add_argument("--denoise_strength", type=float, default=10)
    ap.add_argument("--save_images", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_lpips", action="store_true")
    ap.add_argument("--niqe", action="store_true", help="also compute NIQE (no-reference, lower is better)")
    args = ap.parse_args()

    device = get_device()
    known = set(METHODS) | {"input"}
    args.methods_learned = [m for m in args.methods if m not in known]
    assert len(args.methods_learned) == len(args.ckpt), "need one --ckpt per learned method"

    paired = args.folder is None
    if paired:
        items = lol_pairs(args.data_root, args.split)
        base = os.path.basename(os.path.normpath(args.data_root))
        dataset_name = f"{base}-{args.split}"
    else:
        items = [(p, None) for p in list_images(args.folder)]
        dataset_name = os.path.basename(os.path.normpath(args.folder))

    lp = LPIPSMetric(device) if paired and not args.no_lpips else None
    niqe = None
    if args.niqe:
        import pyiqa
        import torch
        niqe_fn = pyiqa.create_metric("niqe", device="cpu")
        niqe = lambda img: niqe_fn(torch.from_numpy(img.transpose(2, 0, 1))[None].float()).item()
    rows = []
    for method in args.methods:
        fn = build_fn(method, args, device)
        label = method + ("+dn" if args.denoise else "") + ("_uni" if args.denoise_uniform else "") + args.tag
        per = []
        for low_p, gt_p in items:
            low = read_rgb(low_p)
            t0 = time.time()
            out = np.clip(fn(low), 0, 1).astype(np.float32)
            if args.denoise:
                out = guided_denoise(out, low, strength=args.denoise_strength, uniform=args.denoise_uniform)
            dt = time.time() - t0
            r = {"time": dt}
            if paired:
                gt = read_rgb(gt_p)
                r["psnr"] = psnr(out, gt)
                r["ssim"] = ssim(out, gt)
                if lp:
                    r["lpips"] = lp(out, gt)
            r["mean_bright"], r["contrast"] = brightness_stats(out)
            r["entropy"] = entropy(out)
            r["colorful"] = colorfulness(out)
            r["p1"], r["p99"] = levels(out)
            if niqe:
                r["niqe"] = niqe(out)
            per.append(r)
            if args.save_images:
                save_rgb(os.path.join(args.out, "images", dataset_name, label, os.path.basename(low_p)), out)
        df = pd.DataFrame(per)
        row = {"dataset": dataset_name, "method": label, **df.mean().round(4).to_dict()}
        rows.append(row)
        print(" | ".join(f"{k}={v}" for k, v in row.items()))

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "metrics.csv")
    new = pd.DataFrame(rows)
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        old = old[~((old["dataset"] == dataset_name) & old["method"].isin(new["method"]))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(csv_path, index=False)
    print(f"saved -> {csv_path}")


if __name__ == "__main__":
    main()
