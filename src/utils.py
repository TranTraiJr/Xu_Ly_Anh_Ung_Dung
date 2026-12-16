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


def build_model(cfg):
    arch = cfg.get("arch", "dce")
    if arch == "dce":
        from src.models.dce_net import DCENet
        return DCENet(n_iter=cfg.get("n_iter", 8))
    if arch == "retinex_unet":
        from src.models.retinex_unet import RetinexUNet
        m = cfg.get("model", {})
        return RetinexUNet(nf=m.get("nf", 32), blocks=tuple(m.get("blocks", (2, 2, 2))),
                           mid_blocks=m.get("mid_blocks", 2), use_prior=m.get("use_prior", True))
    raise ValueError(arch)


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg", {"arch": "dce", "n_iter": ckpt.get("n_iter", 8)})
    if "arch" not in cfg:
        cfg = dict(cfg, arch="dce", n_iter=ckpt.get("n_iter", 8))
    model = build_model(cfg)
    model.load_state_dict(ckpt.get("ema", ckpt["model"]))
    return model.to(device).eval()


@torch.no_grad()
def enhance_np(model, img, device):
    x = torch.from_numpy(img.transpose(2, 0, 1))[None].float().to(device)
    out, _ = model(x)
    return out[0].permute(1, 2, 0).cpu().numpy()


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p
