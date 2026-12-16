"""Visual quality check on a fixed set of hard images.

For every stage of the project we run all methods on the same 18 images and
look at the results, instead of trusting PSNR alone.

    python -m src.qa --stage v2_smoke --ckpt ours_v2=checkpoints/v2_lolv1/best.pth

Outputs in results/qa/<stage>/:
    <set>_sheet.jpg   full images, one row per image, one column per method
    <set>_crops.jpg   100% crops of the darkest region (noise / smearing check)
    stats.csv         per image and method: PSNR, SSIM, LPIPS, colorfulness,
                      mean brightness, black (p1) and white (p99) levels
    summary.csv       mean of stats.csv per set and method
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from src.classical import METHODS as CLASSICAL
from src.datasets import read_rgb
from src.metrics import LPIPSMetric, colorfulness, levels, psnr, ssim
from src.utils import enhance_np, get_device, load_model

QA_SET = {
    "lol": ("data/LOL/eval15", ["493.png", "778.png", "22.png", "748.png", "1.png", "146.png"]),
    "lolv2": ("data/LOLv2_real/test", ["00788.png", "00742.png", "00761.png", "00705.png", "00730.png", "00719.png"]),
    "dicm": ("data/DICM", ["27.jpg", "12.jpg", "03.jpg", "55.jpg", "63.jpg", "46.jpg"]),
}


def qa_items(name):
    root, files = QA_SET[name]
    if name == "dicm":
        return [(os.path.join(root, f), None) for f in files]
    return [(os.path.join(root, "low", f), os.path.join(root, "high", f)) for f in files]


def darkest_crop_box(img, size=160):
    """Top-left corner of the darkest size x size window (where noise shows)."""
    y = cv2.blur(img.mean(axis=2), (size, size))
    h, w = y.shape
    half = size // 2
    inner = y[half:h - half, half:w - half]
    if inner.size == 0:
        return 0, 0
    r, c = np.unravel_index(np.argmin(inner), inner.shape)
    return int(r), int(c)


def _label(tile, text):
    tile = tile.copy()
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(tile, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def _u8(img):
    return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


def make_sheet(rows, cols, tile_w=300):
    """rows: list of dict col_name -> image (float RGB)."""
    lines = []
    for r in rows:
        tiles = []
        for c in cols:
            im = r.get(c)
            if im is None:
                h = int(tile_w * 0.67)
                tiles.append(np.zeros((h, tile_w, 3), np.uint8))
                continue
            h = int(round(im.shape[0] * tile_w / im.shape[1]))
            t = cv2.resize(_u8(im), (tile_w, h), interpolation=cv2.INTER_AREA)
            tiles.append(_label(t, c))
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0] + 4, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                 for t in tiles]
        lines.append(np.concatenate(tiles, 1))
    wmax = max(l.shape[1] for l in lines)
    lines = [cv2.copyMakeBorder(l, 0, 0, 0, wmax - l.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for l in lines]
    return np.concatenate(lines, 0)


def make_crops(rows, cols, boxes, size=160, scale=2):
    lines = []
    for r, (y, x) in zip(rows, boxes):
        tiles = []
        for c in cols:
            im = r.get(c)
            if im is None:
                tiles.append(np.zeros((size * scale, size * scale, 3), np.uint8))
                continue
            crop = _u8(im[y:y + size, x:x + size])
            crop = cv2.resize(crop, (size * scale, size * scale), interpolation=cv2.INTER_NEAREST)
            tiles.append(_label(crop, c))
        tiles = [cv2.copyMakeBorder(t, 0, 4, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        lines.append(np.concatenate(tiles, 1))
    return np.concatenate(lines, 0)


def save_jpg(path, rgb_u8):
    cv2.imwrite(path, cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def build_methods(names, ckpts, device):
    fns = {}
    for n in names:
        if n == "input":
            fns[n] = lambda x: x
        elif n in CLASSICAL:
            fns[n] = CLASSICAL[n]
    for spec in ckpts:
        label, path = spec.split("=", 1)
        model = load_model(path, device)
        fns[label] = (lambda m: (lambda x: enhance_np(m, x, device)))(model)
    return fns


def run(stage, methods, ckpts, sets, out_root="results/qa"):
    device = get_device()
    fns = build_methods(methods, ckpts, device)
    lp = LPIPSMetric(device)
    out_dir = os.path.join(out_root, stage)
    os.makedirs(out_dir, exist_ok=True)
    stats = []
    for s in sets:
        items = qa_items(s)
        rows, boxes = [], []
        for low_p, gt_p in items:
            low = read_rgb(low_p)
            row = {}
            for name, fn in fns.items():
                row[name] = np.clip(fn(low), 0, 1).astype(np.float32)
            gt = read_rgb(gt_p) if gt_p else None
            if gt is not None:
                row["GT"] = gt
            for name, im in row.items():
                r = {"set": s, "image": os.path.basename(low_p), "method": name,
                     "mean": float(im.mean()), "colorful": colorfulness(im)}
                r["p1"], r["p99"] = levels(im)
                if gt is not None and name != "GT":
                    r["psnr"], r["ssim"], r["lpips"] = psnr(im, gt), ssim(im, gt), lp(im, gt)
                stats.append(r)
            rows.append(row)
            boxes.append(darkest_crop_box(low))
        cols = list(fns) + (["GT"] if items[0][1] else [])
        save_jpg(os.path.join(out_dir, f"{s}_sheet.jpg"), make_sheet(rows, cols))
        save_jpg(os.path.join(out_dir, f"{s}_crops.jpg"), make_crops(rows, cols, boxes))
    df = pd.DataFrame(stats)
    df.to_csv(os.path.join(out_dir, "stats.csv"), index=False)
    summ = df.groupby(["set", "method"], sort=False).mean(numeric_only=True).round(3)
    summ.to_csv(os.path.join(out_dir, "summary.csv"))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ)
    print("saved ->", out_dir)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--methods", nargs="*", default=["input", "lime"])
    ap.add_argument("--ckpt", nargs="*", default=[], help="label=path/to/ckpt.pth")
    ap.add_argument("--sets", nargs="*", default=list(QA_SET))
    args = ap.parse_args()
    run(args.stage, args.methods, args.ckpt, args.sets)


if __name__ == "__main__":
    main()
