import os
import random
from glob import glob

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def save_rgb(path, img):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def list_images(folder):
    files = [f for f in glob(os.path.join(folder, "*")) if f.lower().endswith(IMG_EXTS)]
    return sorted(files)


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def lol_pairs(root, split, val_ratio=0.1, seed=42):
    """Return list of (low_path, high_path).

    LOL v1 layout: root/our485/{low,high}, root/eval15/{low,high}.
    Val set is a fixed random subset of our485.
    """
    if split == "test":
        sub = "eval15" if os.path.isdir(os.path.join(root, "eval15")) else "test"
    else:
        sub = "our485"
    low = list_images(os.path.join(root, sub, "low"))
    high_dir = os.path.join(root, sub, "high")
    pairs = [(p, os.path.join(high_dir, os.path.basename(p))) for p in low]
    if not pairs:
        raise RuntimeError(f"No images found in {root}/{sub}, check data path")

    if split in ("train", "val"):
        rng = random.Random(seed)
        idx = list(range(len(pairs)))
        rng.shuffle(idx)
        n_val = int(round(len(pairs) * val_ratio))
        keep = idx[:n_val] if split == "val" else idx[n_val:]
        pairs = [pairs[i] for i in sorted(keep)]
    return pairs


class LOLDataset(Dataset):
    def __init__(self, root, split="train", crop=256, val_ratio=0.1, seed=42):
        self.pairs = lol_pairs(root, split, val_ratio, seed)
        self.train = split == "train"
        self.crop = crop

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        low_p, high_p = self.pairs[i]
        low, high = read_rgb(low_p), read_rgb(high_p)

        if self.train:
            h, w = low.shape[:2]
            c = min(self.crop, h, w)
            y = random.randint(0, h - c)
            x = random.randint(0, w - c)
            low, high = low[y:y + c, x:x + c], high[y:y + c, x:x + c]
            if random.random() < 0.5:
                low, high = low[:, ::-1], high[:, ::-1]
            if random.random() < 0.5:
                low, high = low[::-1], high[::-1]

        return to_tensor(low), to_tensor(high), os.path.basename(low_p)


class FolderDataset(Dataset):
    """Unpaired images (e.g. DICM, LIME, own photos), no ground truth."""

    def __init__(self, folder):
        self.files = list_images(folder)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = read_rgb(self.files[i])
        return to_tensor(img), os.path.basename(self.files[i])
