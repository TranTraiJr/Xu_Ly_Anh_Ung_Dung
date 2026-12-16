"""Build a blind user study: for each test image, the outputs of all methods
are shown in random order as A, B, C, ... The key (which letter is which
method) is saved separately so the form itself does not reveal it.

    python scripts/make_user_study.py --methods lime zerodce ours_v1 ours_v2 \
        --img_root results/images/LOL-test --names 1.png 22.png ... --out results/user_study

Then put results/user_study/q*.jpg into a Google Form ("rank from best to
worst" or "pick the best") and score with scripts/score_user_study.py.
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.datasets import list_images, read_rgb_u8  # noqa: E402


def tile(img, letter, width=420):
    h = int(round(img.shape[0] * width / img.shape[1]))
    t = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    t = cv2.copyMakeBorder(t, 36, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, letter, (width // 2 - 8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--img_root", required=True, help="folder with one subfolder per method")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="results/user_study")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    names = args.names or [os.path.basename(p) for p in list_images(os.path.join(args.img_root, args.methods[0]))]
    names = names[:args.n]
    os.makedirs(args.out, exist_ok=True)
    key = {}
    for qi, n in enumerate(names, 1):
        order = args.methods[:]
        rng.shuffle(order)
        letters = [chr(ord("A") + i) for i in range(len(order))]
        tiles = [tile(read_rgb_u8(os.path.join(args.img_root, m, n)), l) for m, l in zip(order, letters)]
        per_row = 2 if len(tiles) == 4 else 3
        rows = []
        for i in range(0, len(tiles), per_row):
            row = tiles[i:i + per_row]
            hmax = max(t.shape[0] for t in row)
            row = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in row]
            while len(row) < per_row:
                row.append(np.full_like(row[0], 255))
            rows.append(np.concatenate(row, 1))
        sheet = np.concatenate(rows, 0)
        cv2.imwrite(os.path.join(args.out, f"q{qi:02d}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        key[f"q{qi:02d}"] = {"image": n, "letters": dict(zip(letters, order))}
    with open(os.path.join(args.out, "key.json"), "w") as f:
        json.dump(key, f, indent=1)
    print(f"{len(names)} questions -> {args.out} (key.json holds the answer key, do not share it)")


if __name__ == "__main__":
    main()
