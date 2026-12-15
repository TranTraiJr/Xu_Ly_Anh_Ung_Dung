import os
import random

import numpy as np
import torch
import yaml


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        # key=value, nested keys with dots: loss.w_l1=0
        key, val = item.split("=", 1)
        val = yaml.safe_load(val)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return cfg


def load_model(ckpt_path, device):
    from src.models.dce_net import DCENet
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = DCENet(n_iter=ckpt.get("n_iter", 8))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def enhance_np(model, img, device):
    x = torch.from_numpy(img.transpose(2, 0, 1))[None].float().to(device)
    out, _ = model(x)
    return out[0].permute(1, 2, 0).cpu().numpy()


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p
