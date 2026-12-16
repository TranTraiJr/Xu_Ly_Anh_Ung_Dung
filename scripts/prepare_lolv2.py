"""Extract LOL-v2 into the same layout as LOL v1 and check train/test overlap.

    python scripts/prepare_lolv2.py --zip data/raw/lolv2/lol-v2-dataset.zip

Output:
    data/LOLv2_real/{train,test}/{low,high}/xxxxx.png
    data/LOLv2_syn/{train,test}/{low,high}/name.png
    results/data_check.txt  (overlap report)
"""
import argparse
import glob
import os
import shutil
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SPLITS = {
    ("Real_captured", "Train"): ("data/LOLv2_real", "train"),
    ("Real_captured", "Test"): ("data/LOLv2_real", "test"),
    ("Synthetic", "Train"): ("data/LOLv2_syn", "train"),
    ("Synthetic", "Test"): ("data/LOLv2_syn", "test"),
}


def clean_name(name):
    # Real_captured uses low00001.png / normal00001.png, Synthetic uses same name
    for p in ("low", "normal"):
        if name.startswith(p) and name[len(p):len(p) + 1].isdigit():
            return name[len(p):]
    return name


def extract(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if len(parts) != 5 or not parts[-1].lower().endswith(".png"):
                continue
            _, kind, split, sub, name = parts
            if (kind, split) not in SPLITS:
                continue
            root, s = SPLITS[(kind, split)]
            sub = "low" if sub == "Low" else "high"
            dst = os.path.join(root, s, sub, clean_name(name))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                continue
            with z.open(info) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)


def signature(path):
    im = cv2.imread(path)
    return cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def overlap(test_dir, train_dirs, thr=2.0):
    ref = []
    for d in train_dirs:
        ref += [signature(p) for p in glob.glob(os.path.join(d, "*.png"))]
    ref = np.stack(ref)
    hits = []
    for p in sorted(glob.glob(os.path.join(test_dir, "*.png"))):
        d = np.abs(ref - signature(p)[None]).mean(axis=(1, 2, 3)).min()
        if d < thr:
            hits.append(os.path.basename(p))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/raw/lolv2/lol-v2-dataset.zip")
    args = ap.parse_args()

    extract(args.zip)
    for root in ("data/LOLv2_real", "data/LOLv2_syn"):
        for s in ("train", "test"):
            lo = len(glob.glob(f"{root}/{s}/low/*.png"))
            hi = len(glob.glob(f"{root}/{s}/high/*.png"))
            print(f"{root}/{s}: {lo} low, {hi} high")

    lines = []
    checks = [
        ("LOL v1 eval15 vs LOL v1 our485", "data/LOL/eval15/high", ["data/LOL/our485/high"]),
        ("LOL v1 eval15 vs LOLv2 real train", "data/LOL/eval15/high", ["data/LOLv2_real/train/high"]),
        ("LOL v1 eval15 vs LOLv2 syn train", "data/LOL/eval15/high", ["data/LOLv2_syn/train/high"]),
        ("LOLv2 real test vs LOLv2 real train", "data/LOLv2_real/test/high", ["data/LOLv2_real/train/high"]),
        ("LOLv2 real test vs LOLv2 syn train", "data/LOLv2_real/test/high", ["data/LOLv2_syn/train/high"]),
        ("LOLv2 real test vs LOL v1 our485", "data/LOLv2_real/test/high", ["data/LOL/our485/high"]),
    ]
    for title, test_dir, train_dirs in checks:
        hits = overlap(test_dir, train_dirs)
        n = len(glob.glob(os.path.join(test_dir, "*.png")))
        line = f"{title}: {len(hits)}/{n} overlap {hits[:8]}"
        print(line)
        lines.append(line)
    os.makedirs("results", exist_ok=True)
    with open("results/data_check.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
