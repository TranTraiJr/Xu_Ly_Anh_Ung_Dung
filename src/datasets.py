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


def read_rgb_u8(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_rgb(path, img):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def list_images(folder):
    files = [f for f in glob(os.path.join(folder, "*")) if f.lower().endswith(IMG_EXTS)]
    return sorted(files)


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def _sub_dir(root, split):
    """LOL v1 uses our485/eval15, LOL-v2 uses train/test."""
    if split == "test":
        return "eval15" if os.path.isdir(os.path.join(root, "eval15")) else "test"
    return "our485" if os.path.isdir(os.path.join(root, "our485")) else "train"


def lol_pairs(root, split, val_ratio=0.1, seed=42):
    """Return list of (low_path, high_path) for one dataset root.

    split: train / val / test. Val is a fixed random subset of the train folder.
    """
    sub = _sub_dir(root, split)
    low = list_images(os.path.join(root, sub, "low"))
    high_dir = os.path.join(root, sub, "high")
    pairs = [(p, os.path.join(high_dir, os.path.basename(p))) for p in low]
    if not pairs:
        raise RuntimeError(f"No images found in {root}/{sub}, check data path")
    missing = [h for _, h in pairs if not os.path.exists(h)]
    if missing:
        raise RuntimeError(f"{len(missing)} low images without ground truth, e.g. {missing[0]}")

    if split in ("train", "val"):
        rng = random.Random(seed)
        idx = list(range(len(pairs)))
        rng.shuffle(idx)
        n_val = int(round(len(pairs) * val_ratio))
        keep = idx[:n_val] if split == "val" else idx[n_val:]
        pairs = [pairs[i] for i in sorted(keep)]
    return pairs


def multi_pairs(roots, split, val_ratio=0.1, seed=42):
    pairs = []
    for r in roots:
        pairs += lol_pairs(r, split, val_ratio, seed)
    return pairs


def augment(low, high, crop):
    h, w = low.shape[:2]
    c = min(crop, h, w)
    y = random.randint(0, h - c)
    x = random.randint(0, w - c)
    low, high = low[y:y + c, x:x + c], high[y:y + c, x:x + c]
    if random.random() < 0.5:
        low, high = low[:, ::-1], high[:, ::-1]
    if random.random() < 0.5:
        low, high = low[::-1], high[::-1]
    k = random.randint(0, 3)
    if k:
        low, high = np.rot90(low, k), np.rot90(high, k)
    return low, high


def scale_chroma(img, k):
    """Move every pixel away from (k > 1) or towards (k < 1) its gray value
    while keeping the luminance."""
    y = (img @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
    return np.clip(y + k * (img - y), 0, 1).astype(np.float32)


class PairDataset(Dataset):
    """Paired low/high images from one or more LOL-style roots.

    cache=True keeps uint8 images in RAM (LOL v1 ~0.7 GB, LOL-v2 ~2.5 GB).
    """

    def __init__(self, roots, split="train", crop=256, val_ratio=0.1, seed=42,
                 cache=False, repeat=1, p_identity=0.0, exposure=None, saturation=None):
        if isinstance(roots, str):
            roots = [roots]
        self.pairs = multi_pairs(roots, split, val_ratio, seed)
        self.train = split == "train"
        self.crop = crop
        self.repeat = repeat if self.train else 1
        # p_identity: share of samples where the input is the ground truth
        # itself, teaches the model to leave well exposed images alone.
        # exposure: (lo, hi) random gain on the low image.
        self.p_identity = p_identity if self.train else 0.0
        self.exposure = exposure if self.train else None
        # saturation: (lo, hi) same random chroma gain on low and high, so the
        # model sees scenes more / less colorful than the training set
        self.saturation = saturation if self.train else None
        self.cache = {}
        if cache:
            for i, (lp, hp) in enumerate(self.pairs):
                self.cache[i] = (read_rgb_u8(lp), read_rgb_u8(hp))

    def __len__(self):
        return len(self.pairs) * self.repeat

    def __getitem__(self, i):
        i = i % len(self.pairs)
        low_p, high_p = self.pairs[i]
        if i in self.cache:
            low, high = self.cache[i]
        else:
            low, high = read_rgb_u8(low_p), read_rgb_u8(high_p)
        if self.train:
            low, high = augment(low, high, self.crop)
        low = low.astype(np.float32) / 255.0
        high = high.astype(np.float32) / 255.0
        if self.saturation is not None:
            k = random.uniform(*self.saturation)
            low, high = scale_chroma(low, k), scale_chroma(high, k)
        if self.train and random.random() < self.p_identity:
            low = high.copy()
        elif self.exposure is not None:
            low = np.clip(low * random.uniform(*self.exposure), 0, 1)
        return to_tensor(low), to_tensor(high), os.path.basename(low_p)


class LOLDataset(PairDataset):
    """Kept for the old Zero-DCE configs."""

    def __init__(self, root, split="train", crop=256, val_ratio=0.1, seed=42):
        super().__init__([root], split, crop, val_ratio, seed)
